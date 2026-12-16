//! Optional FP16 prefix for independent suffix scoring. A unique borrow of
//! the verified model pins its digest, tokenizer, CPU configuration and KV
//! precision. No lookup table or cross-session state exists.
use super::{Cache, Phases, RequestContext, Result, WEIGHT_HEADROOM, available_memory};

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct PrefixIdentity {
    /// Unique caller/user scope. Change it whenever the document owner changes.
    pub owner: u64,
    /// Revision of the exact template used to produce the supplied IDs.
    pub template: u64,
}

#[derive(Clone, Copy, Debug, Default)]
pub struct StateMemory {
    pub kv_bytes: usize,
    pub convolution_bytes: usize,
    pub prefix_bytes: usize,
}

pub struct ExactPrefix<'a> {
    request: Option<RequestContext<'a>>,
    identity: PrefixIdentity,
    ids: Vec<i32>,
    history: Vec<f32>,
}

impl<'a> RequestContext<'a> {
    pub fn state_memory(&self) -> StateMemory {
        let mut usage = StateMemory::default();
        for state in &self.states {
            match state {
                Cache::Attention(cache) => usage.kv_bytes += cache.allocated(),
                Cache::Convolution(old, last) => {
                    usage.convolution_bytes += (old.capacity() + last.capacity()) * size_of::<f32>()
                }
            }
        }
        usage
    }

    /// Admit one prefix starting at position zero. The extra allocation covers
    /// IDs and LFM convolution rollback only. KV pages are kept in place.
    /// The final prediction batch is always evaluated by score().
    pub fn prepare_prefix(
        mut self,
        identity: PrefixIdentity,
        ids: &[i32],
        max_extra: usize,
    ) -> Result<ExactPrefix<'a>> {
        if self.position != 0
            || self.failed
            || ids.is_empty()
            || ids.len() >= self.context
            || !ids.len().is_multiple_of(self.batch)
            || self.model.has_accelerator()
            || self
                .states
                .iter()
                .any(|c| matches!(c,Cache::Attention(k) if k.compressed()))
        {
            return Err(
                "exact prefix requires empty CPU FP16 state and complete prefix batches".into(),
            );
        }
        let conv = self.state_memory().convolution_bytes;
        let extra = conv
            .checked_add(size_of_val(ids))
            .ok_or("prefix size overflow")?;
        let workspace = self.model.request_workspace(self.context, self.batch)?;
        let floor = self
            .reserve_bytes
            .max(WEIGHT_HEADROOM)
            .saturating_add(workspace);
        if extra > max_extra
            || available_memory().is_none_or(|n| n < floor.saturating_add(extra as u64))
        {
            return Err("insufficient memory for prefix rollback".into());
        }
        let mut history = Vec::new();
        history
            .try_reserve_exact(conv / size_of::<f32>())
            .map_err(|e| e.to_string())?;
        let mut tokens = Vec::new();
        tokens
            .try_reserve_exact(ids.len())
            .map_err(|e| e.to_string())?;
        tokens.extend_from_slice(ids);
        for chunk in ids.chunks(self.batch) {
            self.append_prefix(chunk)?;
        }
        for state in &self.states {
            if let Cache::Convolution(old, last) = state {
                history.extend_from_slice(old);
                history.extend_from_slice(last);
            }
        }
        Ok(ExactPrefix {
            request: Some(self),
            identity,
            ids: tokens,
            history,
        })
    }
}

impl ExactPrefix<'_> {
    /// Release every sequence allocation on trim, mismatch or failed replay.
    pub fn trim(&mut self) {
        self.request = None;
        self.ids = Vec::new();
        self.history = Vec::new();
    }

    pub fn take_profile(&mut self) -> Option<Phases> {
        self.request.as_mut()?.take_profile()
    }

    pub fn state_memory(&self) -> StateMemory {
        let Some(ctx) = &self.request else {
            return StateMemory::default();
        };
        StateMemory {
            prefix_bytes: self.ids.capacity() * size_of::<i32>()
                + self.history.capacity() * size_of::<f32>(),
            ..ctx.state_memory()
        }
    }

    /// Pass the full sequence each time. Rewind every layer to the exact saved
    /// position, then append only the suffix. On a miss open a fresh request.
    pub fn score(&mut self, identity: PrefixIdentity, ids: &[i32]) -> Result<&[f32]> {
        let mut ctx = self.request.take().ok_or("prefix invalidated")?;
        let start = self.ids.len();
        if identity != self.identity
            || !ids.starts_with(&self.ids)
            || ids.len() <= start
            || ids.len() > ctx.context
        {
            self.trim();
            return Err("prefix identity, positions or tokens changed".into());
        }
        if available_memory().is_none_or(|n| n < ctx.reserve_bytes.max(WEIGHT_HEADROOM)) {
            ctx.release_reclaimable_weights();
            self.trim();
            return Err("prefix released under memory pressure".into());
        }
        let replay = (|| -> Result<()> {
            let mut saved = self.history.as_slice();
            for state in &mut ctx.states {
                match state {
                    Cache::Attention(cache) => cache.rewind(start)?,
                    Cache::Convolution(old, last) => {
                        for row in [old, last] {
                            let (values, rest) = saved.split_at(row.len());
                            row.copy_from_slice(values);
                            saved = rest;
                        }
                    }
                }
            }
            ctx.position = start;
            let mut chunks = ids[start..].chunks(ctx.batch).peekable();
            while let Some(chunk) = chunks.next() {
                if chunks.peek().is_some() {
                    ctx.append_prefix(chunk)?;
                } else {
                    ctx.evaluate(chunk)?;
                }
            }
            ctx.logits()?;
            Ok(())
        })();
        if let Err(e) = replay {
            self.trim();
            return Err(e);
        }
        Ok(&self.request.insert(ctx).scores)
    }
}
