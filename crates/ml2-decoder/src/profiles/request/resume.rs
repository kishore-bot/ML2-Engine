//! Owned prompt state carried from one request to the next. A request holds a
//! unique borrow of its model, so the sequence state is detached here.
//!
//! Only whole prompt batches are reusable. Resuming at such a boundary keeps
//! the batch layout of the remaining prompt identical to a cold run.
use super::{Cache, CpuSettings, RequestContext, Tokenizer, WEIGHT_HEADROOM, available_memory};
use std::sync::Arc;

mod store;

/// State of a completed request. Consumed by `resume`, whether or not it fits.
pub struct SavedPrefix {
    // Identifies the loaded model and therefore its weights and vocabulary.
    tokenizer: Arc<Tokenizer>,
    settings: CpuSettings,
    ggml_repack: bool,
    record: Record,
    states: Vec<Cache>,
    context: usize,
    batch: usize,
}

/// Prompt IDs up to the last recorded boundary. The KV pages can be rewound to
/// any boundary, but the convolution state has to be copied at each one.
#[derive(Default)]
pub(super) struct Record {
    ids: Vec<usize>,
    history: Vec<f32>,
}

impl Record {
    fn bytes(&self) -> usize {
        self.ids.capacity() * size_of::<usize>() + self.history.capacity() * size_of::<f32>()
    }
}

/// Longest whole-batch prefix that still leaves a token to evaluate.
fn boundary(saved: &[usize], ids: &[i32], batch: usize) -> usize {
    let common = saved
        .iter()
        .zip(ids)
        .take_while(|&(&a, &b)| usize::try_from(b) == Ok(a))
        .count();
    common.min(ids.len().saturating_sub(1)) / batch * batch
}

impl SavedPrefix {
    /// Tokens a request with these IDs, context and batch would not evaluate.
    pub fn reusable(&self, ids: &[i32], context: usize, batch: usize) -> usize {
        if context != self.context || batch != self.batch {
            return 0;
        }
        boundary(&self.record.ids, ids, batch)
    }

    pub fn bytes(&self) -> usize {
        self.record.bytes()
            + self
                .states
                .iter()
                .map(|state| match state {
                    Cache::Attention(cache) => cache.allocated(),
                    Cache::Convolution(old, last) => {
                        (old.capacity() + last.capacity()) * size_of::<f32>()
                    }
                })
                .sum::<usize>()
    }
}

impl RequestContext<'_> {
    /// Keep what `into_prefix` needs. Call before the first evaluation.
    /// Compressed KV discards the rows a later request would need.
    pub fn record_prefix(&mut self) {
        if self.position == 0
            && !self
                .states
                .iter()
                .any(|c| matches!(c, Cache::Attention(k) if k.compressed()))
        {
            self.record = Some(Record::default());
            self.recording = true;
        }
    }

    /// Restore an earlier request into this empty one and return the number of
    /// leading `ids` already evaluated. Zero leaves the request cold.
    pub fn resume(&mut self, mut saved: SavedPrefix, ids: &[i32]) -> usize {
        let start = saved.reusable(ids, self.context, self.batch);
        let settings = CpuSettings {
            threads: saved.settings.threads,
            ..self.model.cpu.settings()
        };
        if start == 0
            || self.position != 0
            || self.failed
            || !self.recording
            || !Arc::ptr_eq(&saved.tokenizer, &self.model.tokenizer)
            || settings != saved.settings
            || self.model.reader.ggml_repack != saved.ggml_repack
            || available_memory().is_none_or(|n| n < self.reserve_bytes.max(WEIGHT_HEADROOM))
        {
            return 0;
        }
        let stride: usize = saved
            .states
            .iter()
            .map(|state| match state {
                Cache::Convolution(old, last) => old.len() + last.len(),
                Cache::Attention(_) => 0,
            })
            .sum();
        saved.record.ids.truncate(start);
        saved.record.history.truncate(start / self.batch * stride);
        let mut history = &saved.record.history[saved.record.history.len() - stride..];
        for state in &mut saved.states {
            match state {
                Cache::Attention(cache) => {
                    if cache.rewind(start).is_err() {
                        return 0;
                    }
                }
                Cache::Convolution(old, last) => {
                    for row in [old, last] {
                        let (values, rest) = history.split_at(row.len());
                        row.copy_from_slice(values);
                        history = rest;
                    }
                }
            }
        }
        self.states = saved.states;
        self.record = Some(saved.record);
        self.position = start;
        start
    }

    /// Record a boundary after a full, aligned prompt batch. Anything else,
    /// including the first prediction, ends the reusable part of the sequence.
    pub(super) fn record_batch(&mut self, predict: bool) {
        if !self.recording {
            return;
        }
        let Some(record) = &mut self.record else {
            return;
        };
        let full = self.ids.len() == self.batch && record.ids.len() + self.batch == self.position;
        let floats = self
            .states
            .iter()
            .map(|state| match state {
                Cache::Convolution(old, last) => old.len() + last.len(),
                Cache::Attention(_) => 0,
            })
            .sum();
        if !full
            || record.ids.try_reserve(self.batch).is_err()
            || record.history.try_reserve(floats).is_err()
        {
            self.recording = false;
            return;
        }
        record.ids.extend_from_slice(&self.ids);
        for state in &self.states {
            if let Cache::Convolution(old, last) = state {
                record.history.extend_from_slice(old);
                record.history.extend_from_slice(last);
            }
        }
        self.recording = !predict;
    }

    /// Detach the sequence for a later request. A failed context yields nothing.
    pub fn into_prefix(mut self) -> Option<SavedPrefix> {
        if self.failed {
            return None;
        }
        let record = self.record.take().filter(|r| !r.ids.is_empty())?;
        Some(SavedPrefix {
            tokenizer: Arc::clone(&self.model.tokenizer),
            settings: self.model.cpu.settings(),
            ggml_repack: self.model.reader.ggml_repack,
            record,
            states: std::mem::take(&mut self.states),
            context: self.context,
            batch: self.batch,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::super::Model;
    use super::*;
    use std::path::Path;

    #[test]
    fn boundaries_are_whole_batches_below_the_prompt_length() {
        let saved: Vec<usize> = (0..16).collect();
        let ids: Vec<i32> = (0..24).collect();
        assert_eq!(boundary(&saved, &ids, 8), 16);
        assert_eq!(boundary(&saved, &ids[..17], 8), 16);
        assert_eq!(boundary(&saved, &ids[..16], 8), 8);
        assert_eq!(boundary(&saved, &ids[..8], 8), 0);
        assert_eq!(boundary(&saved, &[0, 1, 2, -1], 2), 2);
        assert_eq!(boundary(&saved, &[9; 24], 8), 0);
    }

    /// Prefill, then one decode step. Returns the reused count and both rows.
    fn run(
        model: &mut Model,
        ids: &[i32],
        saved: Option<SavedPrefix>,
    ) -> (usize, [Vec<u32>; 2], Option<SavedPrefix>) {
        let bits = |row: &[f32]| row.iter().map(|x| x.to_bits()).collect();
        let mut ctx = model.open_request(64, 8, 4, 512 << 20).unwrap();
        ctx.record_prefix();
        let start = saved.map_or(0, |s| ctx.resume(s, ids));
        let mut chunks = ids[start..].chunks(8).peekable();
        while let Some(chunk) = chunks.next() {
            if chunks.peek().is_some() {
                ctx.append_prefix(chunk).unwrap();
            } else {
                ctx.evaluate(chunk).unwrap();
            }
        }
        let first = bits(ctx.logits().unwrap());
        ctx.evaluate(&[40]).unwrap();
        let second = bits(ctx.logits().unwrap());
        (start, [first, second], ctx.into_prefix())
    }

    #[test]
    #[ignore = "needs ML2_SMOL and ML2_LFM, default FP16 KV"]
    fn resumed_logits_match_cold_runs() {
        for name in ["ML2_SMOL", "ML2_LFM"] {
            let path = std::env::var_os(name).unwrap();
            let mut model =
                Model::open_with_weight_budget(Path::new(&path), 1 << 20, 1 << 30).unwrap();
            let base: Vec<i32> = (100..140).collect();
            let mut diverged = base.clone();
            diverged[19] += 1;
            let extended: Vec<i32> = (100..163).collect();
            let other: Vec<i32> = (500..530).collect();
            for (next, reused) in [
                (&base, 32),
                (&extended, 40),
                (&diverged, 16),
                (&base[..24].to_vec(), 16),
                (&base[..7].to_vec(), 0),
                (&other, 0),
            ] {
                let (_, cold, _) = run(&mut model, next, None);
                let (_, _, saved) = run(&mut model, &base, None);
                let (start, warm, again) = run(&mut model, next, saved);
                assert_eq!(start, reused, "{name} {}", next.len());
                assert!(warm == cold, "{name} {}", next.len());
                // A state that was itself resumed must be reusable too.
                if let Some(again) = again {
                    let (start, warm, _) = run(&mut model, next, Some(again));
                    assert_eq!(start, (next.len() - 1) / 8 * 8);
                    assert!(warm == cold, "{name} {}", next.len());
                }
            }
            // A failed evaluation leaves nothing to keep.
            let mut ctx = model.open_request(64, 8, 4, 512 << 20).unwrap();
            ctx.record_prefix();
            ctx.append_prefix(&base[..8]).unwrap();
            ctx.failed = true;
            assert!(ctx.into_prefix().is_none());
        }
    }
}
