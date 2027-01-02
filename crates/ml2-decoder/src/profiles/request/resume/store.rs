//! The state of a prompt prefix in a file, so a later process can skip it.
//!
//! One file holds one token sequence. Its convolution state is kept at every
//! page boundary, so a sequence with convolution layers has a multiple of
//! the page size in tokens; otherwise any length works. Layout, all integers
//! little endian:
//!
//! ```text
//! 0    header, 96 bytes
//!        magic "ML2PFX\0\x02", identity SHA-256 [32], grain u64, tokens u64,
//!        convolution floats u64, body length u64, body checksum u64, 0 u64,
//!        header checksum u64
//! 96   token ids u32, convolution state f32 of every page boundary, then
//!      the FP16 rows of each attention layer in order
//! ```
//!
//! `grain` is the token step a file can be rewound to: the page size with
//! convolution state, 1 without.
//!
//! The identity covers the model digest, this crate's version and every
//! setting that can move a score. The shapes come from the loaded model, never
//! from the file. Any difference, a wrong length, a bad checksum or a
//! nonfinite value means "not stored", and the caller evaluates the prompt.
//!
//! The file contains the tokens of the text it was made from. It is readable
//! by its owner only.
use super::super::super::{attention, repack_cache::Sum};
use super::super::{Cache, Model, WEIGHT_HEADROOM, available_memory};
use super::{Record, SavedPrefix, grain};
use sha2::{Digest, Sha256};
use std::{
    fs::{self, File, OpenOptions},
    io::{self, BufReader, BufWriter, Read, Seek, SeekFrom, Write},
    path::Path,
    sync::Arc,
};

const MAGIC: [u8; 8] = *b"ML2PFX\0\x02";
const HEADER: usize = 96;
/// Values converted at a time.
const CHUNK: usize = 4096;

fn header(identity: &[u8; 32], [grain, tokens, floats, length, sum]: [u64; 5]) -> [u8; HEADER] {
    let mut out = [0; HEADER];
    out[..8].copy_from_slice(&MAGIC);
    out[8..40].copy_from_slice(identity);
    for (i, v) in [grain, tokens, floats, length, sum].into_iter().enumerate() {
        out[40 + 8 * i..][..8].copy_from_slice(&v.to_le_bytes());
    }
    let mut check = Sum::new();
    check.feed(&out[..HEADER - 8]);
    out[HEADER - 8..].copy_from_slice(&check.finish().to_le_bytes());
    out
}

struct Out<W> {
    file: W,
    sum: Sum,
    length: u64,
}

impl<W: Write> Out<W> {
    fn put<const N: usize, T: Copy>(
        &mut self,
        values: &[T],
        bytes: impl Fn(T) -> [u8; N],
    ) -> io::Result<()> {
        let mut buf = vec![[0u8; N]; CHUNK.min(values.len())];
        for part in values.chunks(CHUNK) {
            for (b, &v) in buf.iter_mut().zip(part) {
                *b = bytes(v);
            }
            let raw = buf[..part.len()].as_flattened();
            self.sum.feed(raw);
            self.length += raw.len() as u64;
            self.file.write_all(raw)?;
        }
        Ok(())
    }
}

struct In<R> {
    file: R,
    sum: Sum,
}

impl<R: Read> In<R> {
    fn take<const N: usize, T>(
        &mut self,
        out: &mut [T],
        value: impl Fn([u8; N]) -> T,
    ) -> io::Result<()> {
        let mut buf = vec![[0u8; N]; CHUNK.min(out.len())];
        for part in out.chunks_mut(CHUNK) {
            let raw = buf[..part.len()].as_flattened_mut();
            self.file.read_exact(raw)?;
            self.sum.feed(raw);
            for (v, &b) in part.iter_mut().zip(&buf) {
                *v = value(b);
            }
        }
        Ok(())
    }
}

fn stride(states: &[Cache]) -> usize {
    states
        .iter()
        .map(|state| match state {
            Cache::Convolution(old, last) => old.len() + last.len(),
            Cache::Attention(_) => 0,
        })
        .sum()
}

impl Model {
    fn prefix_identity(&self) -> [u8; 32] {
        self.identity_with(attention::arithmetic())
    }

    fn identity_with(&self, attention: [bool; 2]) -> [u8; 32] {
        let settings = super::CpuSettings {
            threads: 0,
            ..self.cpu.settings()
        };
        let tiled = std::env::var("ML2_ATTN_TILED").unwrap_or_default();
        // Change the last word whenever kernel arithmetic changes.
        Sha256::digest(format!(
            "{}|{}|{settings:?}|{}|{}|{tiled}|{attention:?}|q8-q4-block-sum",
            self.digest,
            env!("CARGO_PKG_VERSION"),
            self.reader.ggml_repack,
            ml_tensor::quant::arm_reference(),
        ))
        .into()
    }

    /// Read back what `SavedPrefix::store` wrote for exactly these tokens,
    /// the page-aligned prefix of a prompt. `None` when the file does not hold
    /// them for this model, its settings and `batch`, or memory is short.
    pub fn load_prefix(
        &self,
        path: &Path,
        ids: &[i32],
        context: usize,
        batch: usize,
    ) -> Option<SavedPrefix> {
        if batch == 0 || ids.is_empty() || ids.len() >= context {
            return None;
        }
        let mut states = self.fresh_state(context, batch).ok()?;
        let grain = grain(&states);
        if !ids.len().is_multiple_of(grain) {
            return None;
        }
        let floats = ids.len() / grain * stride(&states);
        let mut length = 4 * (ids.len() + floats) as u64;
        for state in &states {
            if let Cache::Attention(cache) = state {
                if cache.compressed() {
                    return None;
                }
                length += 4 * (ids.len() * cache.width()) as u64;
            }
        }
        let file = File::open(path).ok()?;
        if file.metadata().ok()?.len() != HEADER as u64 + length
            || available_memory().is_none_or(|free| free < WEIGHT_HEADROOM.saturating_add(length))
        {
            return None;
        }
        let mut file = BufReader::with_capacity(1 << 18, file);
        let mut head = [0; HEADER];
        file.read_exact(&mut head).ok()?;
        let sum = u64::from_le_bytes(head[72..80].try_into().ok()?);
        let shape = [grain as u64, ids.len() as u64, floats as u64, length, sum];
        if head != header(&self.prefix_identity(), shape) {
            return None;
        }
        let mut body = In {
            file,
            sum: Sum::new(),
        };
        let mut stored = vec![0u32; ids.len()];
        body.take(&mut stored, u32::from_le_bytes).ok()?;
        if !stored
            .iter()
            .zip(ids)
            .all(|(&a, &b)| u32::try_from(b) == Ok(a))
        {
            return None;
        }
        let mut history = vec![0f32; floats];
        body.take(&mut history, f32::from_le_bytes).ok()?;
        if !history.iter().all(|v| v.is_finite()) {
            return None;
        }
        for state in &mut states {
            if let Cache::Attention(cache) = state {
                cache
                    .restore(ids.len(), |rows| {
                        body.take(rows, u16::from_le_bytes)
                            .map_err(|e| e.to_string())
                    })
                    .ok()?;
            }
        }
        if body.sum.finish() != sum {
            return None;
        }
        Some(SavedPrefix {
            tokenizer: Arc::clone(&self.tokenizer),
            settings: self.cpu.settings(),
            ggml_repack: self.reader.ggml_repack,
            record: Record {
                ids: stored.into_iter().map(|id| id as usize).collect(),
                history,
            },
            states,
            context,
        })
    }
}

impl SavedPrefix {
    /// Write the first `limit` tokens, rounded down to the grain, to `path`,
    /// replacing a file there in one step. The state must come from a request
    /// of `model`.
    pub fn store(&self, model: &Model, path: &Path, limit: usize) -> Result<(), String> {
        if !Arc::ptr_eq(&self.tokenizer, &model.tokenizer)
            || self.settings != model.cpu.settings()
            || self.ggml_repack != model.reader.ggml_repack
        {
            return Err("prompt state belongs to another model or setting".into());
        }
        let tmp = path.with_extension(format!("tmp{}", std::process::id()));
        let written = self
            .write(&tmp, &model.prefix_identity(), limit)
            .and_then(|()| fs::rename(&tmp, path));
        written.map_err(|e| {
            let _ = fs::remove_file(&tmp);
            format!("prompt state not stored: {e}")
        })
    }

    fn write(&self, path: &Path, identity: &[u8; 32], limit: usize) -> io::Result<()> {
        let mut options = OpenOptions::new();
        options.write(true).create(true).truncate(true);
        #[cfg(unix)]
        std::os::unix::fs::OpenOptionsExt::mode(&mut options, 0o600);
        let mut file = BufWriter::with_capacity(1 << 18, options.open(path)?);
        file.write_all(&[0; HEADER])?;
        let mut body = Out {
            file,
            sum: Sum::new(),
            length: 0,
        };
        // Only the page-aligned part is stored, where a snapshot exists.
        let grain = grain(&self.states);
        let tokens = self.record.ids.len().min(limit) / grain * grain;
        let history = &self.record.history[..tokens / grain * stride(&self.states)];
        body.put(&self.record.ids[..tokens], |id| (id as u32).to_le_bytes())?;
        body.put(history, f32::to_le_bytes)?;
        for state in &self.states {
            if let Cache::Attention(cache) = state {
                cache
                    .rows(tokens, |rows| body.put(rows, u16::to_le_bytes))
                    .ok_or(io::ErrorKind::InvalidData)??;
            }
        }
        let shape = [
            grain as u64,
            tokens as u64,
            history.len() as u64,
            body.length,
            body.sum.finish(),
        ];
        let mut file = body.file.into_inner().map_err(|e| e.into_error())?;
        file.seek(SeekFrom::Start(0))?;
        file.write_all(&header(identity, shape))?;
        file.flush()
    }
}

#[cfg(test)]
mod tests {
    use super::super::super::super::synthetic::{Spec, open};
    use super::super::PAGE;
    use super::*;
    use std::path::PathBuf;

    const BATCH: usize = 8;

    struct Temp(PathBuf);
    impl Drop for Temp {
        fn drop(&mut self) {
            let _ = fs::remove_file(&self.0);
        }
    }

    fn ids(n: usize) -> Vec<i32> {
        (0..n).map(|i| (i * 7 % 200 + 3) as i32).collect()
    }

    /// Evaluate `ids` after `saved`. Returns the reused count, the final
    /// scores and the state.
    fn run(
        model: &mut Model,
        ids: &[i32],
        saved: Option<SavedPrefix>,
    ) -> (usize, Vec<u32>, Option<SavedPrefix>) {
        let mut ctx = model.open_request(64, BATCH, 2, 0).unwrap();
        ctx.record_prefix();
        let start = saved.map_or(0, |s| ctx.resume(s, ids));
        let mut chunks = ids[start..].chunks(BATCH).peekable();
        while let Some(chunk) = chunks.next() {
            if chunks.peek().is_some() {
                ctx.append_prefix(chunk).unwrap();
            } else {
                ctx.evaluate(chunk).unwrap();
            }
        }
        let scores = ctx.logits().unwrap().iter().map(|v| v.to_bits()).collect();
        (start, scores, ctx.into_prefix())
    }

    #[test]
    fn each_attention_arithmetic_has_its_own_files() {
        let model = open(&Spec::llama()).unwrap();
        let all = [[false, false], [false, true], [true, false], [true, true]];
        for (i, a) in all.iter().enumerate() {
            for b in &all[i + 1..] {
                assert_ne!(model.identity_with(*a), model.identity_with(*b));
            }
        }
        let used = model.identity_with(attention::arithmetic());
        assert_eq!(model.prefix_identity(), used);
    }

    #[test]
    fn a_new_process_continues_from_the_file_bit_for_bit() {
        for (name, spec) in [
            ("llama", Spec::llama()),
            ("lfm2", Spec::lfm2()),
            ("qwen3", Spec::qwen3()),
        ] {
            let file = Temp(
                std::env::temp_dir().join(format!("ml2-prefix-{}-{name}.bin", std::process::id())),
            );
            let path = &file.0;
            // Two pages, and a prompt whose last page is partial.
            let shared = ids(4 * BATCH);
            let prompt = ids(4 * BATCH + 5);
            // Without convolution any token is reusable; with it, a page.
            let grain = if name == "lfm2" { PAGE } else { 1 };
            let mut first = open(&spec).unwrap();
            let want = run(&mut first, &prompt, None).1;
            let state = run(&mut first, &shared, None).2.unwrap();
            state.store(&first, path, usize::MAX).unwrap();

            let mut model = open(&spec).unwrap();
            let load = |model: &Model, ids: &[i32]| model.load_prefix(path, ids, 64, BATCH);
            let saved = load(&model, &shared).unwrap();
            let (start, scores, _) = run(&mut model, &prompt, Some(saved));
            assert_eq!((start, &scores), (shared.len(), &want), "{name}");
            // A prompt that leaves the shared text early uses what it can.
            let mut other = prompt.clone();
            other[2 * BATCH + 1] += 1;
            let cold = run(&mut model, &other, None).1;
            let saved = load(&model, &shared).unwrap();
            let (start, scores, _) = run(&mut model, &other, Some(saved));
            assert_eq!(
                (start, scores),
                ((2 * BATCH + 1) / grain * grain, cold),
                "{name}"
            );

            // Other tokens, lengths and models are misses. The file does not
            // depend on the batch, which only sizes the request.
            assert!(load(&model, &shared[..2 * BATCH]).is_none());
            assert!(load(&model, &other[..4 * BATCH]).is_none());
            assert!(load(&model, &prompt).is_none());
            assert!(model.load_prefix(path, &shared, 64, 4).is_some());
            assert!(
                model
                    .load_prefix(path, &shared, shared.len(), BATCH)
                    .is_none()
            );
            assert!(state.store(&model, path, usize::MAX).is_err());
            let wrong = if name == "llama" {
                Spec::qwen3()
            } else {
                Spec::llama()
            };
            assert!(load(&open(&wrong).unwrap(), &shared).is_none());

            // No damaged file is accepted.
            let good = fs::read(path).unwrap();
            for at in (0..HEADER).chain((HEADER..good.len()).step_by(97)) {
                let mut bad = good.clone();
                bad[at] ^= 0x10;
                fs::write(path, &bad).unwrap();
                assert!(load(&model, &shared).is_none(), "{name} byte {at}");
            }
            for cut in [0, 10, HEADER, good.len() - 1] {
                fs::write(path, &good[..cut]).unwrap();
                assert!(load(&model, &shared).is_none());
            }
            // Storing again replaces it.
            state.store(&first, path, usize::MAX).unwrap();
            assert_eq!(fs::read(path).unwrap(), good);
        }
    }
}
