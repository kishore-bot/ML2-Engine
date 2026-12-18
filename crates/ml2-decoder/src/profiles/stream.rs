//! A bounded two-tile reader. Only the worker owns the file cursor.
use super::{
    phases::{Timer, kind_index, since},
    pool::Pool,
};
use ml_tensor::{
    gguf::{Kind, Span},
    quant,
};
use sha2::{Digest, Sha256};
use std::{
    io::{Read, Seek, SeekFrom},
    sync::{
        atomic::AtomicBool,
        mpsc::{Receiver, SyncSender, sync_channel},
    },
};

pub(super) const PAGE: usize = 64 << 10;
pub(super) fn digest(bytes: &[u8]) -> [u8; 32] {
    Sha256::digest(bytes).into()
}

struct Integrity {
    size: usize,
    pages: Vec<[u8; 32]>,
}

impl Integrity {
    // Read complete boundary pages even for a single embedding. Verify exactly
    // the bytes that will be consumed, never a second read from a mutable file.
    fn read(
        &self,
        file: &mut (impl Read + Seek),
        at: usize,
        buf: &mut [u8],
        scratch: &mut [u8],
    ) -> Result<(), String> {
        let end = at.checked_add(buf.len()).ok_or("invalid read offset")?;
        if end > self.size {
            return Err("read past verified checkpoint".into());
        }
        let first = at / PAGE * PAGE;
        file.seek(SeekFrom::Start(first as u64))
            .map_err(|e| e.to_string())?;
        for start in (first..end).step_by(PAGE) {
            let size = PAGE.min(self.size - start);
            let lo = at.saturating_sub(start);
            let hi = size.min(end - start);
            let dst = &mut buf[start.max(at) - at..start + hi - at];
            let block = if dst.len() == size {
                &mut *dst
            } else {
                &mut scratch[..size]
            };
            file.read_exact(block).map_err(|e| e.to_string())?;
            if digest(block) != self.pages[start / PAGE] {
                return Err("checkpoint weights changed, reopen model".into());
            }
            if dst.len() != size {
                dst.copy_from_slice(&scratch[lo..hi]);
            }
        }
        Ok(())
    }
}

enum Job {
    Tile(usize, usize, Vec<u8>),
    Append(usize, Vec<u8>),
}
// Weight bytes times tokens from which waking the workers pays.
const PARALLEL_BYTES: usize = 1 << 19;
pub(super) struct Reader {
    qkv_jobs: bool,
    pub(super) ggml_repack: bool,
    pub(super) resident: Vec<u8>,
    pub(super) partial: super::residency::Residency,
    pub(super) panels: super::repack::Panels,
    /// `ML2_ARM_REPACK=1` with a kernel that can run it.
    q4_repack: bool,
    /// `ML2_REPACK_ONCE=1` on top of that: decode reads the repacked copies.
    q4_once: bool,
    /// `ML2_REPACK_MIN_TOKENS`: prompt tokens a request needs before it builds
    /// repacked copies. 0 builds for every request.
    pub(super) repack_min: usize,
    /// Whether this request may build repacked copies. Existing ones are
    /// always usable.
    pub(super) repack_open: bool,
    /// Prompt tokens evaluated so far by the current request.
    pub(super) prefilled: usize,
    /// File ranges `[start, end)` whose original bytes were released from
    /// `resident` because a repacked copy replaces them. Sorted, disjoint.
    holes: Vec<(usize, usize)>,
    jobs: SyncSender<Job>,
    done: Receiver<(Vec<u8>, Result<(), String>)>,
    free: Vec<Vec<u8>>,
    tile: usize,
    pub(super) timer: Timer,
    /// While set, `argmax` appends every score to it.
    pub(super) capture: Option<Vec<f32>>,
    // Reused across greedy steps and released when the request ends.
    head_scratch: Vec<f32>,
    pub reads: usize,
    pub bytes: usize,
    pub prefetched: usize,
}
impl Reader {
    pub(super) fn discard_resident(&mut self) {
        self.panels.clear();
        self.partial.clear();
        self.resident = Vec::new();
        self.holes.clear();
    }
    pub(super) fn resident_rows(&self, s: Span) -> Result<&[u8], String> {
        span_bytes(&self.resident, &self.holes, s).ok_or_else(|| "short matrix".into())
    }
    /// Whether the matrix may use a repacked copy: this request qualifies, or
    /// the copy is already resident.
    fn panel_ok(&self, s: Span) -> bool {
        self.repack_open || self.panels.contains(s.start)
    }
    /// Count prompt tokens of the current request. True when this call opens
    /// repacking, so the caller may release the originals now.
    pub(super) fn admit_prefill(&mut self, tokens: usize, counted: bool) -> bool {
        if self.repack_open || !counted {
            return false;
        }
        self.prefilled += tokens;
        if self.prefilled < self.repack_min {
            return false;
        }
        self.repack_open = true;
        self.panels.enabled() && !self.resident.is_empty()
    }
    /// Panels that stand in for released bytes must stay. If the budget
    /// dropped one, the retained buffer cannot serve it, so it goes too and
    /// the next request streams or reloads the original file.
    pub(super) fn sync_release(&mut self) {
        if self
            .holes
            .iter()
            .any(|&(start, _)| !self.panels.contains(start))
        {
            self.discard_resident();
        }
    }
    /// Build the repacked copy of each listed Q4_K or Q6_K matrix that the budget
    /// admits, then remove those matrices' original bytes from `resident`.
    /// Only whole, untouched buffers qualify. Returns the bytes released.
    pub(super) fn release_q4k(&mut self, spans: &[Span]) -> Result<usize, String> {
        if !self.q4_once || !self.holes.is_empty() || self.resident.is_empty() {
            return Ok(0);
        }
        let mut ranges = Vec::new();
        for &s in spans {
            if !matches!(s.kind, Kind::Q4K | Kind::Q6K) {
                continue;
            }
            let Some(data) = span_bytes(&self.resident, &[], s) else {
                continue;
            };
            let built = if s.kind == Kind::Q4K {
                self.panels.get_q4k(s, data).is_some()
            } else {
                self.panels.get_q6k(s, data).is_some()
            };
            if built {
                ranges.push((s.start, s.start + data.len()));
            }
        }
        ranges.sort_unstable();
        ranges.dedup();
        if ranges.windows(2).any(|w| w[0].1 > w[1].0) {
            return Err("overlapping projection spans".into());
        }
        // Compact in place: keep every byte outside the released ranges.
        let total = self.resident.len();
        let (mut read, mut write) = (0, 0);
        for &(start, end) in &ranges {
            self.resident.copy_within(read..start, write);
            write += start - read;
            read = end;
        }
        self.resident.copy_within(read..total, write);
        write += total - read;
        let released = total - write;
        self.resident.truncate(write);
        self.resident.shrink_to_fit();
        self.holes = ranges;
        Ok(released)
    }
    #[cfg(test)]
    fn new(mut file: impl Read + Seek + Send + 'static, tile: usize) -> Result<Self, String> {
        let mut data = Vec::new();
        file.read_to_end(&mut data).map_err(|e| e.to_string())?;
        let pages = data.chunks(PAGE).map(digest).collect();
        Self::verified(file, tile, data.len(), pages)
    }

    pub(super) fn verified(
        mut file: impl Read + Seek + Send + 'static,
        tile: usize,
        size: usize,
        pages: Vec<[u8; 32]>,
    ) -> Result<Self, String> {
        if pages.len() != size.div_ceil(PAGE) {
            return Err("incomplete checkpoint integrity table".into());
        }
        let integrity = Integrity { size, pages };
        if !(65536..=8 << 20).contains(&tile) {
            return Err("tile must be 64 KiB to 8 MiB".into());
        }
        let (jobs, work) = sync_channel::<Job>(2);
        let (send, done) = sync_channel(2);
        std::thread::Builder::new()
            .name("weight-reader".into())
            .spawn(move || {
                let mut scratch = vec![0; PAGE];
                while let Ok(job) = work.recv() {
                    let (at, n, offset, mut buf) = match job {
                        Job::Tile(at, n, buf) => (at, n, 0, buf),
                        Job::Append(n, buf) => (buf.len(), n, buf.len(), buf),
                    };
                    buf.resize(offset + n, 0);
                    let result = integrity.read(&mut file, at, &mut buf[offset..], &mut scratch);
                    if send.send((buf, result)).is_err() {
                        break;
                    }
                }
            })
            .map_err(|e| e.to_string())?;
        Ok(Self {
            qkv_jobs: std::env::var_os("ML2_QKV_JOBS").is_some_and(|v| v == "1"),
            ggml_repack: false,
            resident: Vec::new(),
            partial: Default::default(),
            panels: Default::default(),
            q4_repack: quant::q4_repack_enabled(),
            q4_once: quant::q4_repack_once_enabled(),
            repack_min: super::repack::min_tokens_from_env(),
            repack_open: super::repack::min_tokens_from_env() == 0,
            prefilled: 0,
            holes: Vec::new(),
            jobs,
            done,
            free: vec![Vec::with_capacity(tile), Vec::with_capacity(tile)],
            tile,
            timer: Timer::default(),
            capture: None,
            head_scratch: Vec::new(),
            reads: 0,
            bytes: 0,
            prefetched: 0,
        })
    }
    /// Submit aligned chunks to the cursor owner, always draining the reply
    /// before observing cancellation. No partial copy can become resident.
    pub fn retain_cancellable(&mut self, len: usize, cancel: &AtomicBool) -> Result<bool, String> {
        // Never with a completion from an interrupted request still pending.
        super::check_cancel(cancel)?;
        self.partial.clear();
        let mut buf = Vec::new();
        if self.free.len() != 2 || len == 0 || buf.try_reserve_exact(len).is_err() {
            return Ok(false);
        }
        while buf.len() < len {
            let count = (len - buf.len()).min(1 << 20);
            self.jobs
                .send(Job::Append(count, buf))
                .map_err(|_| "weight reader closed")?;
            let (next, result) = self.done.recv().map_err(|_| "weight reader closed")?;
            result?;
            super::check_cancel(cancel)?;
            buf = next;
        }
        self.bytes += buf.len();
        self.reads += 1;
        self.resident = buf;
        // A fresh buffer holds every original byte again.
        self.holes.clear();
        Ok(true)
    }
    pub fn unfilled_tile_bytes(&self) -> usize {
        // The page table and initialized portions of both tiles already
        // contribute to the process footprint seen by the memory sampler.
        self.free
            .iter()
            .map(|buf| self.tile.saturating_sub(buf.len()))
            .sum()
    }

    pub fn begin_request(&mut self) -> Result<(), String> {
        // Never consume a completion from an interrupted earlier request.
        if self.free.len() != 2 {
            return Err("weight reader interrupted, reopen model".into());
        }
        self.bytes = 0;
        self.reads = 0;
        self.prefetched = 0;
        self.repack_open = self.repack_min == 0;
        self.prefilled = 0;
        Ok(())
    }
    pub fn rows(
        &mut self,
        s: Span,
        start: usize,
        n: usize,
        mut consume: impl FnMut(usize, &[f32]),
    ) -> Result<(), String> {
        let mut row = vec![0.; s.cols];
        self.raw(s, start, n, |i, block| {
            quant::decode(s.kind, block, &mut row)?;
            consume(i, &row);
            Ok(())
        })
    }
    pub fn project(
        &mut self,
        s: Span,
        x: &[f32],
        mut consume: impl FnMut(usize, f32),
    ) -> Result<(), String> {
        if x.len() != s.cols {
            return Err("projection width mismatch".into());
        }
        if self.q4_once && self.panels.enabled() && s.kind == Kind::Q4K && self.panel_ok(s) {
            let source = span_bytes(&self.resident, &self.holes, s).unwrap_or_default();
            if let Some(matrix) = self.panels.get_q4k(s, source) {
                let token = quant::Q4kTokens::single(&quant::PackedK::new(x)?)?;
                return matrix
                    .dot_one(&token, 0, s.rows, consume)
                    .map_err(String::from);
            }
        }
        if self.q4_once && self.panels.enabled() && s.kind == Kind::Q6K && self.panel_ok(s) {
            let source = span_bytes(&self.resident, &self.holes, s).unwrap_or_default();
            if let Some(matrix) = self.panels.get_q6k(s, source) {
                let token = quant::Q6kTokens::single(&quant::PackedK::new(x)?)?;
                return matrix
                    .dot_one(&token, 0, s.rows, consume)
                    .map_err(String::from);
            }
        }
        let started = self.timer.start();
        let waited = self.timer.phases.read_wait;
        macro_rules! run {
            ($packed:ty) => {{
                let packed = <$packed>::new(x)?;
                let pack = since(started);
                self.tiles(s, 0, s.rows, |first, rows| {
                    packed
                        .dot_rows(s.kind, rows, s.stride, |i, y| consume(first + i, y))
                        .map_err(String::from)
                })?;
                pack
            }};
        }
        let pack = if matches!(
            s.kind,
            Kind::Q4K | Kind::Q5K | Kind::Q6K | Kind::IQ4XS | Kind::Q2K | Kind::Q3K
        ) {
            run!(quant::PackedK)
        } else {
            run!(quant::Packed32)
        };
        if started.is_some() {
            self.record(s, since(started), pack, waited, 1);
        }
        Ok(())
    }
    pub(super) fn clear_head_scratch(&mut self) {
        self.head_scratch = Vec::new();
    }

    /// The highest scoring row, the lowest index among equals. Every score is
    /// folded into `hash` in row order when it is given.
    pub fn argmax(
        &mut self,
        pool: &mut Pool,
        s: Span,
        x: &Vec<f32>,
        mut hash: Option<&mut u64>,
    ) -> Result<(f32, usize), String> {
        let mut best = (f32::NEG_INFINITY, 0);
        let mut capture = self.capture.take();
        let mut consider = |i: usize, score: f32| {
            if let Some(hash) = hash.as_deref_mut() {
                *hash = (*hash ^ u64::from(score.to_bits())).wrapping_mul(0x100_0000_01b3);
            }
            if score.is_nan() || score > best.0 {
                best = (score, i);
            }
        };
        if pool.config.split_decode && pool.threads() > 1 {
            // Write into the request's empty capture buffer directly. Greedy
            // calls instead reuse the scratch row, with one ordered scan for
            // deterministic ties and profiling hashes in either case.
            let direct = capture.as_ref().is_some_and(Vec::is_empty);
            let mut scores = if direct {
                capture.take().unwrap()
            } else {
                std::mem::take(&mut self.head_scratch)
            };
            scores.resize(s.rows, 0.);
            let result = self.project_batch(
                pool,
                s,
                std::slice::from_ref(x),
                std::slice::from_mut(&mut scores),
                |_, v| v,
            );
            if result.is_ok() {
                for (i, &score) in scores.iter().enumerate() {
                    consider(i, score);
                }
                if let Some(dest) = &mut capture {
                    dest.extend_from_slice(&scores);
                }
            } else {
                scores.clear();
            }
            if direct {
                capture = Some(scores);
            } else {
                self.head_scratch = scores;
            }
            self.capture = capture;
            result?;
        } else {
            let result = self.project(s, x, |i, score| {
                if let Some(dest) = &mut capture {
                    dest.push(score);
                }
                consider(i, score);
            });
            self.capture = capture;
            result?;
        }
        Ok(best)
    }
    /// `argmax` for several rows with one pass over the weights. Each dot keeps
    /// the single-row accumulation order, and the scan breaks ties the same way.
    pub fn argmax_rows(
        &mut self,
        pool: &mut Pool,
        s: Span,
        xs: &[Vec<f32>],
    ) -> Result<Vec<(f32, usize)>, String> {
        let mut scores = vec![vec![0.; s.rows]; xs.len()];
        self.project_batch(pool, s, xs, &mut scores, |_, v| v)?;
        Ok(scores
            .iter()
            .map(|row| {
                let mut best = (f32::NEG_INFINITY, 0);
                for (i, &score) in row.iter().enumerate() {
                    if score.is_nan() || score > best.0 {
                        best = (score, i);
                    }
                }
                best
            })
            .collect())
    }
    fn record(
        &mut self,
        s: Span,
        total: std::time::Duration,
        pack: std::time::Duration,
        waited_before: std::time::Duration,
        threads: usize,
    ) {
        let p = &mut self.timer.phases;
        let wait = p.read_wait - waited_before;
        p.projection_bytes += (s.rows * s.stride) as u64;
        p.projection += total;
        p.projection_wait += wait;
        p.pack += pack;
        p.kernel[kind_index(s.kind)] += total.saturating_sub(pack + wait);
        Timer::threads(&mut p.projection_calls, threads);
    }
    // Input rows are prompt positions. Consume each file row once for the
    // whole microbatch. Each dot retains the single-token accumulation order.
    // Threads split the weight rows and tokens run innermost, so a weight row
    // stays in cache while every token uses it.
    pub fn project_batch(
        &mut self,
        pool: &mut Pool,
        s: Span,
        inputs: &[Vec<f32>],
        out: &mut [Vec<f32>],
        update: impl Fn(f32, f32) -> f32 + Sync,
    ) -> Result<(), String> {
        if out.len() != inputs.len()
            || out.iter().any(|y| y.len() != s.rows)
            || inputs.is_empty()
            || inputs.iter().any(|x| x.len() != s.cols)
        {
            return Err("projection batch shape mismatch".into());
        }
        // Released matrices are only readable through their repacked copy.
        macro_rules! resident_one {
            ($kind:expr, $get:ident, $matrix:ty, $tokens:expr) => {
                if let [x] = inputs
                    && self.q4_once
                    && s.kind == $kind
                    && self.panels.enabled()
                    && self.panel_ok(s)
                {
                    let start = self.timer.start();
                    let source = span_bytes(&self.resident, &self.holes, s).unwrap_or_default();
                    if let Some(matrix) = self.panels.$get(s, source) {
                        let repack = since(start);
                        let token = $tokens(&quant::PackedK::new(x)?)?;
                        let parallel = pool.config.split_decode
                            && pool.threads() > 1
                            && s.stride * s.rows >= PARALLEL_BYTES;
                        let threads = if parallel { pool.threads() } else { 1 };
                        let chunk = if parallel {
                            s.rows
                                .div_ceil(threads * 8)
                                .next_multiple_of(<$matrix>::ROWS)
                        } else {
                            s.rows
                        };
                        pool.for_chunks(parallel, &mut out[0], chunk, |i, ys| {
                            matrix
                                .dot_one(&token, i * chunk, ys.len(), |j, value| {
                                    ys[j] = update(ys[j], value);
                                })
                                .map_err(String::from)
                        })?;
                        if start.is_some() {
                            self.timer.phases.repack += repack;
                            self.timer.phases.panel_calls += 1;
                            let waited = self.timer.phases.read_wait;
                            self.record(
                                s,
                                since(start),
                                std::time::Duration::ZERO,
                                waited,
                                threads,
                            );
                        }
                        return Ok(());
                    }
                }
            };
        }
        resident_one!(Kind::Q4K, get_q4k, quant::Q4kMatrix, |p| {
            quant::Q4kTokens::single(p)
        });
        resident_one!(
            Kind::Q6K,
            get_q6k,
            quant::Q6kMatrix,
            quant::Q6kTokens::single
        );
        if let [x] = inputs
            && s.kind == Kind::Q5_0
            && self.panels.enabled()
        {
            let start = self.timer.start();
            let source = span_bytes(&self.resident, &self.holes, s).unwrap_or_default();
            if let Some(matrix) = self.panels.get(s, source) {
                let repack = since(start);
                let activation = quant::Packed32::new(x)?;
                let pack = since(start).saturating_sub(repack);
                let parallel = pool.config.split_decode
                    && pool.threads() > 1
                    && s.stride * s.rows >= PARALLEL_BYTES;
                let threads = if parallel { pool.threads() } else { 1 };
                let chunk = if parallel {
                    s.rows.div_ceil(threads * 8).next_multiple_of(4)
                } else {
                    s.rows
                };
                pool.for_chunks(parallel, &mut out[0], chunk, |i, ys| {
                    matrix
                        .dot_rows(&activation, i * chunk, ys.len(), |j, value| {
                            ys[j] = update(ys[j], value);
                        })
                        .map_err(String::from)
                })?;
                if start.is_some() {
                    self.timer.phases.repack += repack;
                    self.timer.phases.panel_calls += 1;
                    self.record(
                        s,
                        since(start),
                        pack + repack,
                        self.timer.phases.read_wait,
                        threads,
                    );
                    self.timer.phases.pack -= repack;
                }
                return Ok(());
            }
        }
        if let [x] = inputs
            && (!pool.config.split_decode || pool.threads() == 1 && !pool.config.multi_token_kernel)
        {
            return self.project(s, x, |i, v| out[0][i] = update(out[0][i], v));
        }
        self.project_cpu(pool, [s], inputs, [out], update)
    }

    /// Q, K and V can share one Q8 activation per token. Only share within
    /// this call, so there is no stale cache or extra resident memory.
    pub(super) fn project_qkv(
        &mut self,
        pool: &mut Pool,
        spans: [Span; 3],
        inputs: &[Vec<f32>],
        mut outputs: [&mut [Vec<f32>]; 3],
    ) -> Result<(), String> {
        if inputs.is_empty()
            || inputs.iter().any(|x| x.len() != spans[0].cols)
            || spans.iter().any(|s| s.cols != spans[0].cols)
            || outputs.iter().any(|rows| rows.len() != inputs.len())
        {
            return Err("QKV projection shape mismatch".into());
        }
        for (s, rows) in spans.iter().zip(outputs.iter_mut()) {
            for y in rows.iter_mut() {
                y.resize(s.rows, 0.);
            }
        }
        // Repacked Q5_0 panels have their own decode path.
        // Released Q4_K matrices are only readable through their panels, so
        // a single token takes the per-span path, which checks them first.
        let special = inputs.len() == 1
            && self.panels.enabled()
            && spans.iter().any(|s| {
                s.kind == Kind::Q5_0 || (self.q4_once && matches!(s.kind, Kind::Q4K | Kind::Q6K))
            });
        let uses_k_blocks = |s: Span| match s.kind {
            Kind::Q4_0 | Kind::Q4_1 | Kind::Q5_1 | Kind::IQ4NL | Kind::Q5_0 | Kind::Q8_0 => {
                Some(false)
            }
            Kind::Q4K | Kind::Q5K | Kind::Q6K | Kind::IQ4XS | Kind::Q2K | Kind::Q3K => Some(true),
            _ => None,
        };
        let compatible = uses_k_blocks(spans[0]).is_some_and(|k_blocks| {
            spans.iter().all(|&s| {
                uses_k_blocks(s) == Some(k_blocks)
                    && (!k_blocks || !self.ggml_repack || s.kind == spans[0].kind)
            })
        });
        if special || !compatible || crate::ablation::disabled("qkv") {
            for (s, out) in spans.into_iter().zip(outputs) {
                self.project_batch(pool, s, inputs, out, |_, value| value)?;
            }
            return Ok(());
        }
        if self.qkv_jobs
            && let [x] = inputs
            && pool.config.split_decode
            && pool.threads() > 1
            && !self.resident.is_empty()
            && !self.ggml_repack
            && !self.panels.enabled()
            && spans
                .iter()
                .all(|s| s.rows.saturating_mul(s.stride) >= PARALLEL_BYTES)
        {
            self.project_qkv_job(
                pool,
                spans,
                x,
                outputs,
                uses_k_blocks(spans[0]) == Some(true),
            )?;
        } else {
            self.project_cpu(pool, spans, inputs, outputs, |_, value| value)?;
        }
        if self.timer.enabled {
            self.timer.phases.shared_qkv_calls += 1;
        }
        Ok(())
    }

    // Publish all three sets of disjoint output stripes in one job. Keep
    // the exact per-matrix chunk boundaries used by split decode below.
    fn project_qkv_job(
        &mut self,
        pool: &mut Pool,
        spans: [Span; 3],
        x: &[f32],
        outputs: [&mut [Vec<f32>]; 3],
        k_blocks: bool,
    ) -> Result<(), String> {
        let started = self.timer.start();
        let threads = pool.threads();
        let mut weights = [&[][..]; 3];
        for (slot, s) in weights.iter_mut().zip(spans) {
            if s.stride == 0 || s.stride > self.tile || s.rows == 0 {
                return Err("invalid tile range".into());
            }
            *slot = self.resident_rows(s)?;
        }
        let chunks = spans.map(|s| projection_chunk(s.rows, threads, false, false));
        let outputs = outputs.map(|out| out[0].as_mut_slice());
        macro_rules! multiply {
            ($packed:ty) => {{
                let pack_start = self.timer.start();
                let activation = <$packed>::new(x)?;
                let pack = since(pack_start);
                pool.for_three(outputs, chunks, |m, i, y| {
                    let s = spans[m];
                    let start = i * chunks[m] * s.stride;
                    let rows = &weights[m][start..start + y.len() * s.stride];
                    activation.dot_rows(s.kind, rows, s.stride, |j, value| y[j] = value)?;
                    Ok(())
                })?;
                pack
            }};
        }
        let pack = if k_blocks {
            multiply!(quant::PackedK)
        } else {
            multiply!(quant::Packed32)
        };
        if started.is_some() {
            let total = since(started);
            let p = &mut self.timer.phases;
            p.fused_qkv_calls += 1;
            p.pack += pack;
            p.projection += total;
            for s in spans {
                p.projection_bytes += (s.rows * s.stride) as u64;
                Timer::threads(&mut p.projection_calls, threads);
            }
            // Shared wall time cannot be attributed to individual formats.
            if spans.iter().all(|s| s.kind == spans[0].kind) {
                p.kernel[kind_index(spans[0].kind)] += total.saturating_sub(pack);
            } else {
                p.mixed_qkv_kernel += total.saturating_sub(pack);
            }
        }
        Ok(())
    }

    // The caller validates shapes and a common activation layout. Keep all
    // three projections separate for the reader, scheduling and counters.
    fn project_cpu<const N: usize>(
        &mut self,
        pool: &mut Pool,
        spans: [Span; N],
        inputs: &[Vec<f32>],
        outputs: [&mut [Vec<f32>]; N],
        update: impl Fn(f32, f32) -> f32 + Sync,
    ) -> Result<(), String> {
        let started = self.timer.start();
        let together = pool.config.multi_token_kernel;
        let layout = together && inputs.len() > 1 && arm_layout();
        let panel_budget = pool.panel_budget.or_else(|| layout.then_some(16 << 10));
        let allow_split = inputs.len() > 1 || pool.config.split_decode;
        let kind = spans[0].kind;
        macro_rules! multiply {
            ($packed:ty, $row_bytes:expr) => {{
                // Only batched inputs require a heap array of packed rows.
                let single;
                let batch;
                let packed = if let [x] = inputs {
                    single = <$packed>::new(x)?;
                    std::slice::from_ref(&single)
                } else {
                    batch = inputs
                        .iter()
                        .enumerate()
                        .map(|(i, x)| {
                            if self.ggml_repack
                                && ((kind == Kind::Q4K && i < inputs.len() / 4 * 4)
                                    || (kind == Kind::Q6K && inputs.len() >= 8))
                            {
                                <$packed>::new_gemm(x)
                            } else {
                                <$packed>::new(x)
                            }
                        })
                        .collect::<Result<Vec<_>, _>>()?;
                    batch.as_slice()
                };
                const TOKENS: usize = 4;
                let batched = together && packed.len() > 1;
                let activations = if batched && panel_budget.is_some() {
                    activation_reserve(($row_bytes)(&packed[0]), packed.len().min(TOKENS), layout)
                } else {
                    0
                };
                let mut pack = since(started);
                // Built on first use and shared by every repacked span.
                let mut interleaved = None;
                let mut interleaved6 = None;
                for (s, out) in spans.into_iter().zip(outputs) {
                    let started = self.timer.start();
                    let q4 = self.q4_repack
                        && batched
                        && s.kind == Kind::Q4K
                        && packed.len() >= TOKENS
                        && self.panel_ok(s);
                    if q4
                        && !self.ggml_repack
                        && let Some(tokens) = KTokens::k_tokens(packed)
                        && let Some(matrix) = self.panels.get_q4k(
                            s,
                            span_bytes(&self.resident, &self.holes, s).unwrap_or_default(),
                        )
                    {
                        let repack = since(started);
                        let mut interleave = std::time::Duration::ZERO;
                        if interleaved.is_none() {
                            let start = self.timer.start();
                            interleaved = Some(
                                tokens
                                    .chunks(TOKENS)
                                    .map(quant::Q4kTokens::new)
                                    .collect::<Result<Vec<_>, _>>()?,
                            );
                            interleave = since(start);
                        }
                        let groups = interleaved.as_deref().unwrap_or_default();
                        let parallel = allow_split
                            && pool.threads() > 1
                            && (s.rows * s.stride).saturating_mul(packed.len()) >= PARALLEL_BYTES;
                        let threads = if parallel { pool.threads() } else { 1 };
                        let chunk = if parallel {
                            projection_chunk(s.rows, threads, false, layout)
                                .next_multiple_of(quant::Q4kMatrix::ROWS)
                                .min(s.rows)
                        } else {
                            s.rows
                        };
                        projection_views(pool, parallel, out, 0..s.rows, chunk, |i, ys| {
                            let rows = ys[0].len();
                            matrix.dot_rows(groups, i * chunk, rows, |r, group, scores| {
                                let dest = ys[group * TOKENS..].iter_mut();
                                for (&value, y) in scores.iter().zip(dest) {
                                    y[r] = update(y[r], value);
                                }
                            })?;
                            Ok(())
                        })?;
                        if started.is_some() {
                            self.timer.phases.repack += repack;
                            self.timer.phases.panel_calls += 1;
                            let total = since(started) + pack;
                            let waited = self.timer.phases.read_wait;
                            let packing = pack + interleave + repack;
                            self.record(s, total, packing, waited, threads);
                            self.timer.phases.pack -= repack;
                            pack = std::time::Duration::ZERO;
                        }
                        continue;
                    }
                    // Q6_K matrices take the same route with their own copies.
                    let q6 = self.q4_repack
                        && batched
                        && s.kind == Kind::Q6K
                        && packed.len() >= TOKENS
                        && self.panel_ok(s);
                    if q6
                        && !self.ggml_repack
                        && let Some(tokens) = KTokens::k_tokens(packed)
                        && let Some(matrix) = self.panels.get_q6k(
                            s,
                            span_bytes(&self.resident, &self.holes, s).unwrap_or_default(),
                        )
                    {
                        let repack = since(started);
                        let mut interleave = std::time::Duration::ZERO;
                        if interleaved6.is_none() {
                            let start = self.timer.start();
                            interleaved6 = Some(
                                tokens
                                    .chunks(TOKENS)
                                    .map(quant::Q6kTokens::new)
                                    .collect::<Result<Vec<_>, _>>()?,
                            );
                            interleave = since(start);
                        }
                        let groups = interleaved6.as_deref().unwrap_or_default();
                        let parallel = allow_split
                            && pool.threads() > 1
                            && (s.rows * s.stride).saturating_mul(packed.len()) >= PARALLEL_BYTES;
                        let threads = if parallel { pool.threads() } else { 1 };
                        let chunk = if parallel {
                            projection_chunk(s.rows, threads, false, layout)
                                .next_multiple_of(quant::Q6kMatrix::ROWS)
                                .min(s.rows)
                        } else {
                            s.rows
                        };
                        projection_views(pool, parallel, out, 0..s.rows, chunk, |i, ys| {
                            let rows = ys[0].len();
                            matrix.dot_rows(groups, i * chunk, rows, |r, group, scores| {
                                let dest = ys[group * TOKENS..].iter_mut();
                                for (&value, y) in scores.iter().zip(dest) {
                                    y[r] = update(y[r], value);
                                }
                            })?;
                            Ok(())
                        })?;
                        if started.is_some() {
                            self.timer.phases.repack += repack;
                            self.timer.phases.panel_calls += 1;
                            let total = since(started) + pack;
                            let waited = self.timer.phases.read_wait;
                            let packing = pack + interleave + repack;
                            self.record(s, total, packing, waited, threads);
                            self.timer.phases.pack -= repack;
                            pack = std::time::Duration::ZERO;
                        }
                        continue;
                    }
                    // Choose once per matrix, outside the per-worker hot loop.
                    let q5_pair = batched
                        && packed.len() >= TOKENS
                        && s.kind == Kind::Q5_0
                        && quant::q5_pair_enabled();
                    let pair_rows = q5_pair
                        || (batched
                            && panel_budget.is_some()
                            && matches!(s.kind, Kind::Q4K | Kind::Q6K)
                            && quant::ArmTiles::current().gemm);
                    let panel_rows = if batched {
                        let rows = weight_panel_rows(panel_budget, s.stride, activations);
                        if q4 {
                            // The stack repack takes whole groups of four rows.
                            rows.next_multiple_of(4)
                        } else if q5_pair {
                            rows.max(2) & !1
                        } else {
                            rows
                        }
                    } else {
                        1
                    };
                    let waited = self.timer.phases.read_wait;
                    let mut threads = 1;
                    self.tiles(s, 0, s.rows, |first, buf| {
                        let count = buf.len() / s.stride;
                        let parallel = allow_split
                            && pool.threads() > 1
                            && buf.len().saturating_mul(packed.len()) >= PARALLEL_BYTES;
                        let chunk = if parallel {
                            threads = threads.max(pool.threads());
                            // Several chunks per thread let fast cores take more.
                            let rows = projection_chunk(count, pool.threads(), pair_rows, layout);
                            if q4 {
                                rows.next_multiple_of(4).min(count)
                            } else {
                                rows
                            }
                        } else {
                            count
                        };
                        // Decode has just one destination. Split its rows directly,
                        // avoiding the transpose, column iterators and task table.
                        if let [x] = packed {
                            return pool.for_chunks(
                                parallel,
                                &mut out[0][first..first + count],
                                chunk,
                                |i, ys| {
                                    let start = i * chunk * s.stride;
                                    let rows = &buf[start..start + ys.len() * s.stride];
                                    x.dot_rows(s.kind, rows, s.stride, |j, value| {
                                        ys[j] = update(ys[j], value);
                                    })?;
                                    Ok(())
                                },
                            );
                        }
                        projection_views(
                            pool,
                            parallel,
                            out,
                            first..first + count,
                            chunk,
                            |i, ys| {
                                let start = i * chunk * s.stride;
                                let rows = &buf[start..start + ys[0].len() * s.stride];
                                if together {
                                    // Keep one four-token activation group hot for a
                                    // small row panel. Reuse a fixed stack score buffer
                                    // even for large batches, including partial panels.
                                    for (panel, weights) in
                                        rows.chunks(s.stride * panel_rows).enumerate()
                                    {
                                        for (xs, dest) in
                                            packed.chunks(TOKENS).zip(ys.chunks_mut(TOKENS))
                                        {
                                            <$packed>::dot_tile(
                                                xs,
                                                s.kind,
                                                weights,
                                                s.stride,
                                                |r, scores| {
                                                    let row = panel * panel_rows + r;
                                                    for (&value, y) in
                                                        scores.iter().zip(dest.iter_mut())
                                                    {
                                                        y[row] = update(y[row], value);
                                                    }
                                                },
                                            )?;
                                        }
                                    }
                                } else {
                                    for (r, block) in rows.chunks_exact(s.stride).enumerate() {
                                        for (x, y) in packed.iter().zip(ys.iter_mut()) {
                                            y[r] = update(y[r], x.dot(s.kind, block)?);
                                        }
                                    }
                                }
                                Ok(())
                            },
                        )
                    })?;
                    if started.is_some() {
                        self.record(s, since(started) + pack, pack, waited, threads);
                        // The pack belongs to the group, charge it only once.
                        pack = std::time::Duration::ZERO;
                    }
                }
            }};
        }
        match kind {
            Kind::Q4K | Kind::Q5K | Kind::Q6K | Kind::IQ4XS | Kind::Q2K | Kind::Q3K => {
                multiply!(quant::PackedK, quant::PackedK::storage_bytes)
            }
            // One FP16 scale and 32 int8 values per Q8_0 activation block.
            _ => multiply!(quant::Packed32, |_: &quant::Packed32| spans[0].cols / 32
                * 34),
        }
        Ok(())
    }
    fn raw(
        &mut self,
        s: Span,
        start: usize,
        n: usize,
        mut consume: impl FnMut(usize, &[u8]) -> Result<(), String>,
    ) -> Result<(), String> {
        self.tiles(s, start, n, |first, buf| {
            for (i, block) in buf.chunks_exact(s.stride).enumerate() {
                consume(first + i, block)?
            }
            Ok(())
        })
    }
    fn tiles(
        &mut self,
        s: Span,
        start: usize,
        n: usize,
        mut consume: impl FnMut(usize, &[u8]) -> Result<(), String>,
    ) -> Result<(), String> {
        if start > s.rows || n > s.rows - start || s.stride == 0 || s.stride > self.tile || n == 0 {
            return Err("invalid tile range".into());
        }
        if !self.resident.is_empty() {
            if let Some(rows) = span_bytes(&self.resident, &self.holes, s) {
                return consume(0, &rows[start * s.stride..(start + n) * s.stride]);
            }
            // A released matrix reads from the file below, verified as usual.
            if !released(&self.holes, s) {
                return Err("short resident weights".into());
            }
        }
        let per_tile = self.tile / s.stride;
        let mut filling = None;
        if self.partial.ceiling != 0 {
            if let Some(data) = self.partial.lookup(s) {
                let rows = &data[start * s.stride..(start + n) * s.stride];
                // Preserve the streamed tile boundaries on cache hits.
                for (i, buf) in rows.chunks(per_tile * s.stride).enumerate() {
                    consume(i * per_tile, buf)?;
                }
                return Ok(());
            }
            if start == 0 && n == s.rows {
                filling = self.partial.start(s);
            }
        }

        let mut scheduled = 0;
        let mut used = 0;
        while used < n {
            while scheduled < n && !self.free.is_empty() {
                let count = per_tile.min(n - scheduled);
                let buf = self.free.pop().unwrap();
                self.jobs
                    .send(Job::Tile(
                        s.start + (start + scheduled) * s.stride,
                        count * s.stride,
                        buf,
                    ))
                    .map_err(|_| "weight reader closed")?;
                self.reads += 1;
                self.bytes += count * s.stride;
                self.prefetched += usize::from(scheduled > used);
                scheduled += count;
            }
            let started = self.timer.start();
            let (buf, read) = self.done.recv().map_err(|_| "weight reader closed")?;
            self.timer.phases.read_wait += since(started);
            let result = read.and_then(|_| {
                consume(used, &buf)?;
                if let Some(data) = &mut filling {
                    data.extend_from_slice(&buf);
                }
                used += buf.len() / s.stride;
                Ok(())
            });
            self.free.push(buf);
            if let Err(error) = result {
                // The second tile may already be in flight. Discard its result
                // before the next request and recover both allocations.
                if self.free.len() == 1 {
                    let (pending, _) = self.done.recv().map_err(|_| "weight reader closed")?;
                    self.free.push(pending);
                }
                return Err(error);
            }
        }
        // Publish a complete snapshot only after all verified tiles and
        // their consumers succeeded. A failed read drops the provisional copy.
        if let Some(data) = filling {
            self.partial.commit(s, data);
        }
        Ok(())
    }
}

// Only K activations have a repacked Q4_K kernel.
trait KTokens: Sized {
    fn k_tokens(packed: &[Self]) -> Option<&[quant::PackedK]>;
}
impl KTokens for quant::PackedK {
    fn k_tokens(packed: &[Self]) -> Option<&[Self]> {
        Some(packed)
    }
}
impl KTokens for quant::Packed32 {
    fn k_tokens(_: &[Self]) -> Option<&[quant::PackedK]> {
        None
    }
}

// Opt in separately from the CPU kernel selection for A/B runs.
/// Bytes of `s` in the retained buffer, or None when they are not there.
/// Without released matrices the file offset is the buffer offset.
fn span_bytes<'a>(resident: &'a [u8], holes: &[(usize, usize)], s: Span) -> Option<&'a [u8]> {
    let len = s.rows.checked_mul(s.stride)?;
    let end = s.start.checked_add(len)?;
    let mut removed = 0;
    for &(start, stop) in holes {
        if stop <= s.start {
            removed += stop - start;
        } else if start < end {
            return None;
        }
    }
    let at = s.start - removed;
    resident.get(at..at + len)
}

/// Whether a released matrix lies inside `s`. Its bytes come from the file.
fn released(holes: &[(usize, usize)], s: Span) -> bool {
    let end = s.start.saturating_add(s.rows.saturating_mul(s.stride));
    holes
        .iter()
        .any(|&(start, stop)| start < end && s.start < stop)
}

fn arm_layout() -> bool {
    static ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    cfg!(all(target_arch = "aarch64", target_endian = "little"))
        && *ENABLED.get_or_init(|| std::env::var_os("ML2_ARM_LAYOUT").is_some_and(|v| v == "1"))
}

// Estimate a 64-byte cache line on the target SoC. Activations live in
// separate allocations. Round each one up, allow one line for misalignment
// and two for a possibly unaligned panel of up to 16 output floats.
const LINE: usize = 64;
fn activation_reserve(bytes: usize, tokens: usize, layout: bool) -> usize {
    let bytes = if layout {
        let rounded = bytes.saturating_add(LINE - 1) & !(LINE - 1);
        rounded.saturating_add(3 * LINE)
    } else {
        bytes
    };
    bytes.saturating_mul(tokens)
}

fn projection_chunk(count: usize, threads: usize, pair: bool, layout: bool) -> usize {
    let rows = count.div_ceil(threads * 8);
    if layout {
        // Round output stripes to a whole number of lines if enough jobs
        // remain for heterogeneous cores. Vec bases may still be unaligned.
        const FLOATS: usize = LINE / size_of::<f32>();
        let stripe = (rows + FLOATS / 2).max(FLOATS) / FLOATS * FLOATS;
        if count.div_ceil(stripe) >= threads * 3 {
            return stripe;
        }
    }
    // An odd worker chunk would force a scalar tail on every paired task.
    if pair {
        rows.next_multiple_of(2).min(count)
    } else {
        rows
    }
}

// Keep ordinary batches small on the worker stack. Larger batches remain
// bounded by the request limit. Neither path allocates a task table.
fn projection_views(
    pool: &mut Pool,
    parallel: bool,
    out: &mut [Vec<f32>],
    rows: std::ops::Range<usize>,
    chunk: usize,
    work: impl Fn(usize, &mut [&mut [f32]]) -> Result<(), String> + Sync,
) -> Result<(), String> {
    if out.len() <= 32 {
        pool.for_columns::<32>(parallel, out, rows, chunk, work)
    } else {
        pool.for_columns::<{ super::MAX_BATCH }>(parallel, out, rows, chunk, work)
    }
}

// Even panels keep the paired ARM kernel on its fast path. If a pair
// cannot fit, allow the two rows to spill into the next cache level.
// Disabled sizing keeps the original fixed, weights-only policy.
fn weight_panel_rows(budget: Option<usize>, stride: usize, activations: usize) -> usize {
    let stride = stride.max(1);
    match budget {
        None => (16384 / stride).clamp(1, 16),
        Some(bytes) => (bytes.saturating_sub(activations) / stride).clamp(2, 16) & !1,
    }
}

#[test]
fn weight_panels_follow_cache_budget() {
    assert_eq!(weight_panel_rows(None, 3072, 0), 5);
    assert_eq!(weight_panel_rows(Some(16384), 3072, 1024), 4);
    assert_eq!(weight_panel_rows(Some(16384), 3072, 6144), 2);
    assert_eq!(weight_panel_rows(Some(24576), 6720, usize::MAX), 2);
    assert_eq!(weight_panel_rows(Some(49152), 1152, 10496), 16);
    assert_eq!(weight_panel_rows(Some(24576), 1152, 10496), 12);
}

#[cfg(test)]
mod tests {
    use super::{
        super::{CpuSettings, pool::Parallelism},
        *,
    };

    #[test]
    fn layout_reserves_lines_and_preserves_small_matrix_parallelism() {
        assert_eq!(activation_reserve(65, 4, false), 260);
        assert_eq!(activation_reserve(65, 4, true), 4 * (128 + 192));
        assert_eq!(activation_reserve(usize::MAX, 4, true), usize::MAX);
        assert_eq!(projection_chunk(1025, 4, true, false), 34);
        assert_eq!(projection_chunk(1025, 4, true, true), 32);
        assert_eq!(projection_chunk(137, 4, true, true), 6);
        assert_eq!(projection_chunk(1, 4, true, true), 1);
    }

    #[test]
    fn compact_views_keep_token_order_and_do_not_touch_surrounding_rows() {
        let mut pool = Pool::new(Parallelism {
            threads: 3,
            ..Parallelism::from(CpuSettings::default())
        });
        for tokens in [3, 32, 33, super::super::MAX_BATCH] {
            for chunk in [16, 39] {
                let mut out = vec![vec![0f32; 44]; tokens];
                projection_views(
                    &mut pool,
                    chunk == 16,
                    &mut out,
                    3..42,
                    chunk,
                    |task, views| {
                        for (token, y) in views.iter_mut().enumerate() {
                            for (i, v) in y.iter_mut().enumerate() {
                                *v += (100 * token + task * chunk + i + 1) as f32;
                            }
                        }
                        Ok(())
                    },
                )
                .unwrap();
                for (token, y) in out.iter().enumerate() {
                    assert_eq!(&y[..3], &[0.; 3]);
                    assert_eq!(&y[42..], &[0.; 2]);
                    for (i, v) in y[3..42].iter().enumerate() {
                        assert_eq!(*v, (100 * token + i + 1) as f32);
                    }
                }
            }
        }
    }

    #[test]
    fn repack_min_tokens_builds_copies_only_for_long_prompts_and_keeps_bits() {
        let (rows, blocks) = (21, 3);
        let cols = 256 * blocks;
        let stride = blocks * 144;
        let mut spans = [Span {
            start: 0,
            rows,
            cols,
            stride,
            kind: Kind::Q4K,
        }; 2];
        let mut data = Vec::new();
        for span in &mut spans {
            span.start = data.len();
            for i in 0..rows * blocks {
                let mut block: Vec<u8> = (0..144)
                    .map(|j| (((i * 144 + j) as u32).wrapping_mul(2654435761) >> 24) as u8)
                    .collect();
                block[..4].copy_from_slice(&[(i % 251) as u8, 0x2c, i as u8, 0x21]);
                data.extend(block);
            }
        }
        let q4 = quant::Q4kMatrix::required(rows, stride).unwrap();
        let q4_source = rows * stride;
        let inputs: Vec<Vec<f32>> = (0..8)
            .map(|t| {
                (0..cols)
                    .map(|i| ((i * 31 + t * 17) % 97) as f32 / 13. - 3.)
                    .collect()
            })
            .collect();
        let mut pool = Pool::new(Parallelism {
            threads: 2,
            multi_token_kernel: true,
            split_decode: true,
            ..Parallelism::from(CpuSettings::default())
        });
        let run = |r: &mut Reader, pool: &mut Pool| -> Vec<u32> {
            let mut out = vec![vec![0.; rows]; inputs.len()];
            let mut up = vec![vec![0.; rows]; 1];
            r.project_batch(pool, spans[0], &inputs, &mut out, |_, v| v)
                .unwrap();
            r.project_batch(pool, spans[1], &inputs[..1], &mut up, |_, v| v)
                .unwrap();
            out.iter()
                .chain(&up)
                .flatten()
                .map(|v| v.to_bits())
                .collect()
        };
        let fresh = |once: bool, min: usize| {
            let mut r = Reader::new(std::io::Cursor::new(data.clone()), PAGE).unwrap();
            assert!(
                r.retain_cancellable(data.len(), &AtomicBool::new(false))
                    .unwrap()
            );
            r.q4_repack = true;
            r.q4_once = once;
            r.repack_min = min;
            r.panels.configure(4 * q4);
            r.panels.begin(Some(u64::MAX), 0);
            r.begin_request().unwrap();
            r
        };
        let want = run(&mut fresh(false, 0), &mut pool);
        for once in [false, true] {
            let mut r = fresh(once, 48);
            let full = r.resident.len();
            // Prefill builds the first matrix; ONCE decode also builds the second.
            let copies = if once { 2 * q4 } else { q4 };
            // Short prompt: no copies, originals stay, same bits.
            assert!(!r.admit_prefill(7, true));
            assert_eq!(run(&mut r, &mut pool), want);
            assert_eq!(r.panels.bytes(), 0);
            assert_eq!(r.resident.len(), full);
            // Generated tokens do not count toward the threshold.
            assert!(!r.admit_prefill(1, false));
            assert_eq!(r.prefilled, 7);
            // Reaching the threshold opens it; only then may originals go.
            assert!(r.admit_prefill(41, true));
            if once {
                r.release_q4k(&spans).unwrap();
                assert_eq!(r.resident.len(), full - 2 * q4_source);
            }
            assert_eq!(run(&mut r, &mut pool), want);
            assert_eq!(r.panels.bytes(), copies);
            // Next request is short: copies stand, are reused, not rebuilt.
            r.begin_request().unwrap();
            assert!(!r.repack_open);
            assert!(!r.admit_prefill(3, true));
            assert_eq!(run(&mut r, &mut pool), want);
            assert_eq!(r.panels.bytes(), copies);
            assert_eq!(r.holes.len(), if once { 2 } else { 0 });
        }
        // Threshold 0 behaves as before: open from the start.
        let r = fresh(false, 0);
        assert!(r.repack_open);
    }

    #[test]
    fn resident_q4_repack_matches_the_current_path_and_respects_the_budget() {
        // Odd row counts past PARALLEL_BYTES and below it, then a Q6_K span.
        for (rows, blocks) in [(13, 1), (21, 3), (521, 7)] {
            let cols = 256 * blocks;
            let mut spans = [Kind::Q4K, Kind::Q4K, Kind::Q6K].map(|kind| Span {
                start: 0,
                rows,
                cols,
                stride: blocks * if kind == Kind::Q4K { 144 } else { 210 },
                kind,
            });
            let mut data = Vec::new();
            for span in &mut spans {
                span.start = data.len();
                let width = span.stride / blocks;
                for i in 0..rows * blocks {
                    let mut block: Vec<u8> = (0..width)
                        .map(|j| (((i * width + j) as u32).wrapping_mul(2654435761) >> 24) as u8)
                        .collect();
                    if span.kind == Kind::Q4K {
                        block[..4].copy_from_slice(&[(i % 251) as u8, 0x2c, i as u8, 0x21]);
                    } else {
                        block[208..].copy_from_slice(&[0, 0x21]);
                    }
                    data.extend(block);
                }
            }
            let q4 = quant::Q4kMatrix::required(rows, spans[0].stride).unwrap();
            for tokens in [3, 4, 5, 9, 33] {
                let inputs: Vec<Vec<f32>> = (0..tokens)
                    .map(|t| {
                        (0..cols)
                            .map(|i| ((i * 31 + t * 17) % 97) as f32 / 13. - 3.)
                            .collect()
                    })
                    .collect();
                let mut want = None;
                // Off, both Q4_K matrices cached, room for one, room for none.
                for (repack, budget, cached) in [
                    (false, 0, 0),
                    (true, 2 * q4, 2 * q4),
                    (true, 2 * q4 - 1, q4),
                    (true, 1, 0),
                ] {
                    let mut r = Reader::new(std::io::Cursor::new(data.clone()), PAGE).unwrap();
                    assert!(
                        r.retain_cancellable(data.len(), &AtomicBool::new(false))
                            .unwrap()
                    );
                    r.panels.configure(budget);
                    r.panels.begin(Some(u64::MAX), 0);
                    r.q4_repack = repack;
                    let mut pool = Pool::new(Parallelism {
                        threads: 3,
                        multi_token_kernel: true,
                        split_decode: true,
                        ..Parallelism::from(CpuSettings::default())
                    });
                    let mut out: [Vec<Vec<f32>>; 3] =
                        std::array::from_fn(|_| vec![Vec::new(); tokens]);
                    let [a, b, c] = &mut out;
                    r.project_qkv(&mut pool, spans, &inputs, [a, b, c]).unwrap();
                    let mut up = vec![vec![0.5; rows]; tokens];
                    r.project_batch(&mut pool, spans[1], &inputs, &mut up, |x, y| x * 3. + y)
                        .unwrap();
                    let bits: Vec<u32> = out
                        .iter()
                        .flatten()
                        .chain(&up)
                        .flatten()
                        .map(|v| v.to_bits())
                        .collect();
                    assert_eq!(*want.get_or_insert_with(|| bits.clone()), bits);
                    let cached = if tokens >= 4 { cached } else { 0 };
                    assert_eq!(r.panels.bytes(), cached);
                }
            }
        }
    }

    #[test]
    fn released_q4k_keeps_bits_and_drops_only_the_original_bytes() {
        let (blocks, rows) = (3, 21);
        let cols = 256 * blocks;
        let mut spans = [Kind::Q4K, Kind::Q6K, Kind::Q4K].map(|kind| Span {
            start: 0,
            rows,
            cols,
            stride: blocks * if kind == Kind::Q4K { 144 } else { 210 },
            kind,
        });
        let mut data = Vec::new();
        for span in &mut spans {
            span.start = data.len();
            let width = span.stride / blocks;
            for i in 0..rows * blocks {
                let mut block: Vec<u8> = (0..width)
                    .map(|j| (((i * width + j) as u32).wrapping_mul(2654435761) >> 24) as u8)
                    .collect();
                if span.kind == Kind::Q4K {
                    block[..4].copy_from_slice(&[(i % 251) as u8, 0x2c, i as u8, 0x21]);
                } else {
                    block[208..].copy_from_slice(&[0, 0x21]);
                }
                data.extend(block);
            }
        }
        let q4 = quant::Q4kMatrix::required(rows, spans[0].stride).unwrap();
        let q4_source = rows * spans[0].stride;
        let mut pool = Pool::new(Parallelism {
            threads: 3,
            multi_token_kernel: true,
            split_decode: true,
            ..Parallelism::from(CpuSettings::default())
        });
        let run = |r: &mut Reader, pool: &mut Pool, tokens: usize| -> Vec<u32> {
            let inputs: Vec<Vec<f32>> = (0..tokens)
                .map(|t| {
                    (0..cols)
                        .map(|i| ((i * 31 + t * 17) % 97) as f32 / 13. - 3.)
                        .collect()
                })
                .collect();
            let mut out: [Vec<Vec<f32>>; 3] = std::array::from_fn(|_| vec![Vec::new(); tokens]);
            let [a, b, c] = &mut out;
            r.project_qkv(pool, spans, &inputs, [a, b, c]).unwrap();
            let mut up = vec![vec![0.5; rows]; tokens];
            r.project_batch(pool, spans[2], &inputs, &mut up, |x, y| x * 3. + y)
                .unwrap();
            let mut single = vec![0.; rows];
            r.project(spans[0], &inputs[0], |i, v| single[i] = v)
                .unwrap();
            out.iter()
                .flatten()
                .chain(&up)
                .flatten()
                .copied()
                .chain(single)
                .map(f32::to_bits)
                .collect()
        };
        let fresh = |once: bool, budget: usize| {
            let mut r = Reader::new(std::io::Cursor::new(data.clone()), PAGE).unwrap();
            assert!(
                r.retain_cancellable(data.len(), &AtomicBool::new(false))
                    .unwrap()
            );
            r.q4_repack = once;
            r.q4_once = once;
            r.panels.configure(budget);
            r.panels.begin(Some(u64::MAX), 0);
            r
        };
        for tokens in [1, 5] {
            let want = run(&mut fresh(false, 0), &mut pool, tokens);
            // Budget for both Q4_K copies, then for one of them.
            for (budget, released) in [(2 * q4, 2 * q4_source), (q4, q4_source)] {
                let mut r = fresh(true, budget);
                let spans_before = r.resident.len();
                let freed = r.release_q4k(&spans).unwrap();
                assert_eq!(freed, released);
                assert_eq!(r.resident.len(), spans_before - freed);
                assert_eq!(r.panels.bytes(), released / q4_source * q4);
                assert_eq!(run(&mut r, &mut pool, tokens), want);
                // Releasing again is a no-op while the copies stand.
                assert_eq!(r.release_q4k(&spans).unwrap(), 0);
            }
        }
        // Losing the budget takes the retained buffer with the copies.
        let mut r = fresh(true, 2 * q4);
        r.release_q4k(&spans).unwrap();
        r.panels.configure(0);
        r.sync_release();
        assert!(r.resident.is_empty());
        assert!(r.holes.is_empty());
    }

    #[test]
    fn resident_q6_repack_keeps_bits_under_budget_and_release() {
        let (blocks, rows) = (3, 21);
        let cols = 256 * blocks;
        let mut spans = [Kind::Q6K; 3].map(|kind| Span {
            start: 0,
            rows,
            cols,
            stride: blocks * if kind == Kind::Q4K { 144 } else { 210 },
            kind,
        });
        let mut data = Vec::new();
        for span in &mut spans {
            span.start = data.len();
            let width = span.stride / blocks;
            for i in 0..rows * blocks {
                let mut block: Vec<u8> = (0..width)
                    .map(|j| (((i * width + j) as u32).wrapping_mul(2654435761) >> 24) as u8)
                    .collect();
                if span.kind == Kind::Q4K {
                    block[..4].copy_from_slice(&[(i % 251) as u8, 0x2c, i as u8, 0x21]);
                } else {
                    block[208..].copy_from_slice(&[(i % 251) as u8, 0x21]);
                }
                data.extend(block);
            }
        }
        let q6 = quant::Q6kMatrix::required(rows, spans[0].stride).unwrap();
        let q6_source = rows * spans[0].stride;
        let mut pool = Pool::new(Parallelism {
            threads: 3,
            multi_token_kernel: true,
            split_decode: true,
            ..Parallelism::from(CpuSettings::default())
        });
        let run = |r: &mut Reader, pool: &mut Pool, tokens: usize| -> Vec<u32> {
            let inputs: Vec<Vec<f32>> = (0..tokens)
                .map(|t| {
                    (0..cols)
                        .map(|i| ((i * 31 + t * 17) % 97) as f32 / 13. - 3.)
                        .collect()
                })
                .collect();
            let mut out: [Vec<Vec<f32>>; 3] = std::array::from_fn(|_| vec![Vec::new(); tokens]);
            let [a, b, c] = &mut out;
            r.project_qkv(pool, spans, &inputs, [a, b, c]).unwrap();
            let mut up = vec![vec![0.5; rows]; tokens];
            r.project_batch(pool, spans[2], &inputs, &mut up, |x, y| x * 3. + y)
                .unwrap();
            let mut single = vec![0.; rows];
            r.project(spans[0], &inputs[0], |i, v| single[i] = v)
                .unwrap();
            out.iter()
                .flatten()
                .chain(&up)
                .flatten()
                .copied()
                .chain(single)
                .map(f32::to_bits)
                .collect()
        };
        let fresh = |once: bool, budget: usize| {
            let mut r = Reader::new(std::io::Cursor::new(data.clone()), PAGE).unwrap();
            assert!(
                r.retain_cancellable(data.len(), &AtomicBool::new(false))
                    .unwrap()
            );
            r.q4_repack = once;
            r.q4_once = once;
            r.panels.configure(budget);
            r.panels.begin(Some(u64::MAX), 0);
            r
        };
        for tokens in [1, 3, 4, 5, 9] {
            let want = run(&mut fresh(false, 0), &mut pool, tokens);
            // Batches of four or more build copies as they go. The copies
            // never exceed the budget and never change a bit.
            for (budget, cached) in [(3 * q6, 3 * q6), (2 * q6 + 1, 2 * q6), (q6 - 1, 0)] {
                let mut r = fresh(false, budget);
                r.q4_repack = true;
                assert_eq!(run(&mut r, &mut pool, tokens), want);
                assert!(r.panels.bytes() <= budget);
                if tokens >= 4 {
                    assert_eq!(r.panels.bytes(), cached);
                }
            }
            // With ML2_REPACK_ONCE the originals of whatever fit are released.
            for (budget, released) in [(3 * q6, 3 * q6_source), (q6, q6_source), (1, 0)] {
                let mut r = fresh(true, budget);
                let before = r.resident.len();
                let freed = r.release_q4k(&spans).unwrap();
                assert_eq!(freed, released);
                assert_eq!(r.resident.len(), before - freed);
                assert!(r.panels.bytes() <= budget);
                assert_eq!(run(&mut r, &mut pool, tokens), want);
            }
        }
    }

    #[test]
    fn partial_residency_retains_verified_matrices_and_evicts_on_pressure() {
        let span = Span {
            start: 9,
            rows: 3072,
            cols: 32,
            stride: 34,
            kind: Kind::Q8_0,
        };
        let len = span.rows * span.stride;
        let data: Vec<u8> = (0..span.start + len * 2).map(|i| i as u8).collect();
        let mut r = Reader::new(std::io::Cursor::new(data.clone()), PAGE).unwrap();
        assert!(r.partial.configure(Some("4097")).is_err());
        r.partial.configure(Some("1")).unwrap();
        let floor = crate::resources::WEIGHT_HEADROOM;
        r.partial.admit(floor + 150000, 0, 0);
        // Partial reads must never fill full projection slots.
        r.raw(span, 1, 1, |_, _| Ok(())).unwrap();
        assert_eq!(r.partial.bytes(), 0);
        assert!(
            r.tiles(span, 0, span.rows, |i, _| if i == 0 {
                Ok(())
            } else {
                Err("stop".into())
            })
            .is_err()
        );
        assert!(r.partial.lookup(span).is_none());
        r.begin_request().unwrap();
        let mut first = Vec::new();
        r.tiles(span, 0, span.rows, |i, b| {
            first.push((i, b.len()));
            Ok(())
        })
        .unwrap();
        assert_eq!(r.bytes, len);
        assert!(r.partial.bytes() >= len && r.partial.bytes() <= 150000);
        let second = Span {
            start: span.start + len,
            ..span
        };
        r.tiles(second, 0, second.rows, |_, _| Ok(())).unwrap();
        assert!(r.partial.lookup(second).is_none());
        r.begin_request().unwrap();
        let mut hits = Vec::new();
        r.tiles(span, 0, span.rows, |i, b| {
            hits.push((i, b.len()));
            let at = span.start + i * span.stride;
            assert_eq!(b, &data[at..at + b.len()]);
            Ok(())
        })
        .unwrap();
        assert_eq!(first, hits);
        r.raw(span, 50, 1, |_, b| {
            let at = span.start + 50 * span.stride;
            assert_eq!(b, &data[at..at + 34]);
            Ok(())
        })
        .unwrap();
        assert_eq!(r.bytes, 0);
        r.partial.pressure(None);
        assert_eq!(r.partial.bytes(), 0);
        r.tiles(span, 0, span.rows, |_, _| Ok(())).unwrap();
        assert_eq!(r.bytes, len);
        assert_eq!(r.partial.bytes(), 0);
        r.partial.admit(floor + 150000, 0, 0);
        r.tiles(span, 0, span.rows, |_, _| Ok(())).unwrap();
        assert!(r.partial.bytes() > 0);
        r.discard_resident();
        assert_eq!(r.partial.bytes(), 0);
    }
    #[test]
    fn corrupted_late_tile_is_never_published() {
        let mut data = vec![0u8; 3 * PAGE];
        let pages = data.chunks(PAGE).map(digest).collect();
        let len = data.len();
        data[2 * PAGE] = 1;
        let mut r = Reader::verified(std::io::Cursor::new(data), PAGE, len, pages).unwrap();
        r.partial.configure(Some("1")).unwrap();
        r.partial.admit(1 << 30, 0, 0);
        let span = Span {
            start: 0,
            rows: 5000,
            cols: 32,
            stride: 34,
            kind: Kind::Q8_0,
        };
        assert!(r.tiles(span, 0, span.rows, |_, _| Ok(())).is_err());
        assert!(r.partial.lookup(span).is_none());
        r.begin_request().unwrap();
    }

    #[test]
    fn changed_boundary_page_cannot_enter_stream_or_resident_cache() {
        let mut data = vec![0u8; PAGE + 32];
        let pages = data.chunks(PAGE).map(digest).collect();
        let size = data.len();
        data[PAGE] = 1;
        let mut reader = Reader::verified(std::io::Cursor::new(data), PAGE, size, pages).unwrap();
        let span = Span {
            start: PAGE - 4,
            rows: 1,
            cols: 2,
            stride: 8,
            kind: Kind::F32,
        };
        assert!(
            reader
                .raw(span, 0, 1, |_, _| panic!("changed bytes"))
                .is_err()
        );
        assert!(
            reader
                .retain_cancellable(size, &AtomicBool::new(false))
                .unwrap_err()
                .contains("changed")
        );
        assert!(reader.resident.is_empty());
    }

    #[test]
    fn resident_slices_and_streaming_agree() {
        let data: Vec<u8> = (0..48).collect();
        let mut reader = Reader::new(std::io::Cursor::new(data.clone()), 65536).unwrap();
        let s = Span {
            start: 4,
            rows: 10,
            cols: 1,
            stride: 4,
            kind: Kind::F32,
        };
        reader.resident = data;
        let mut a = Vec::new();
        reader
            .raw(s, 2, 5, |_, b| {
                a.extend_from_slice(b);
                Ok(())
            })
            .unwrap();
        assert_eq!(reader.reads, 0);
        assert!(
            reader
                .raw(
                    Span {
                        start: usize::MAX,
                        ..s
                    },
                    0,
                    1,
                    |_, _| Ok(())
                )
                .is_err()
        );
        reader.resident = Vec::new();
        let mut b = Vec::new();
        reader
            .raw(s, 2, 5, |_, v| {
                b.extend_from_slice(v);
                Ok(())
            })
            .unwrap();
        assert_eq!(a, b);
        assert_eq!(reader.bytes, 20);
    }
    #[test]
    fn reload_cancellation_drains_worker_before_retry() {
        use std::sync::{Arc, atomic::Ordering};
        struct Source {
            cursor: std::io::Cursor<Vec<u8>>,
            flag: Option<Arc<AtomicBool>>,
        }
        impl Read for Source {
            fn read(&mut self, buf: &mut [u8]) -> std::io::Result<usize> {
                if let Some(flag) = self.flag.take() {
                    // Cancel exactly once, on the first read by the worker.
                    flag.store(true, Ordering::Relaxed);
                }
                self.cursor.read(buf)
            }
        }
        impl Seek for Source {
            fn seek(&mut self, pos: SeekFrom) -> std::io::Result<u64> {
                self.cursor.seek(pos)
            }
        }
        let flag = Arc::new(AtomicBool::new(false));
        let data = vec![37; (2 << 20) + 9];
        let pages = data.chunks(PAGE).map(digest).collect();
        let source = Source {
            cursor: std::io::Cursor::new(data.clone()),
            flag: Some(flag.clone()),
        };
        let mut reader = Reader::verified(source, PAGE, data.len(), pages).unwrap();
        reader.begin_request().unwrap();
        assert_eq!(
            reader.retain_cancellable(data.len(), &flag).unwrap_err(),
            "cancelled"
        );
        assert!(reader.resident.is_empty());
        flag.store(false, Ordering::Relaxed);
        reader.begin_request().unwrap();
        assert!(reader.retain_cancellable(data.len(), &flag).unwrap());
        assert_eq!(reader.resident, data);
        assert_eq!(reader.bytes, data.len());
    }

    #[test]
    fn released_weights_can_be_read_back() {
        let data: Vec<u8> = (0..255).cycle().take(200_000).collect();
        let mut reader = Reader::new(std::io::Cursor::new(data.clone()), 65536).unwrap();
        let cancel = AtomicBool::new(false);
        for _ in 0..2 {
            reader.begin_request().unwrap();
            assert!(reader.retain_cancellable(data.len(), &cancel).unwrap());
            assert_eq!(reader.resident, data);
            assert_eq!((reader.bytes, reader.reads), (data.len(), 1));
            reader.begin_request().unwrap();
            assert_eq!((reader.bytes, reader.reads), (0, 0));
            reader.discard_resident();
        }
        // A short file keeps the streaming path usable.
        assert!(reader.retain_cancellable(data.len() + 1, &cancel).is_err());
        assert!(reader.resident.is_empty());
        reader.begin_request().unwrap();
        assert!(reader.retain_cancellable(data.len(), &cancel).unwrap());
    }
    #[test]
    fn parallel_tiles_match_scalar_and_use_each_weight_once() {
        let s = Span {
            start: 0,
            rows: 1100,
            cols: 64,
            stride: 68,
            kind: Kind::Q8_0,
        };
        let data: Vec<u8> = (0..2200)
            .flat_map(|i| [0, 60].into_iter().chain([((i % 19) + 1) as u8; 32]))
            .collect();
        let mut r = Reader::new(std::io::Cursor::new(data), 65536).unwrap();
        let x: Vec<_> = (1..=19).map(|n| vec![n as f32 / 16.; 64]).collect();
        for threads in [1, 2, 3, 4, 7] {
            let mut pool = Pool::new(Parallelism {
                threads,
                ..Parallelism::from(CpuSettings::default())
            });
            for tokens in [2, 3, 19] {
                // Resident and tiled weights take the same row split.
                r.begin_request().unwrap();
                let mut y = vec![vec![1.; s.rows]; tokens];
                r.project_batch(&mut pool, s, &x[..tokens], &mut y, |a, b| a + b)
                    .unwrap();
                assert_eq!(r.bytes, s.rows * s.stride);
                for (v, row) in x.iter().zip(y) {
                    r.project(s, v, |i, val| {
                        assert_eq!(row[i].to_bits(), (1. + val).to_bits())
                    })
                    .unwrap();
                }
            }
        }
    }
    // Enough rows that one token alone repays waking the workers.
    fn split_span(kind: Kind) -> (Span, Vec<u8>) {
        let (cols, stride) = match kind {
            Kind::Q8_0 => (256, 8 * 34),
            Kind::Q5_0 => (256, 8 * 22),
            Kind::Q4K => (256, 144),
            _ => (256, 210),
        };
        let s = Span {
            start: 0,
            rows: 12000,
            cols,
            stride,
            kind,
        };
        // Arbitrary bytes, with every half-float scale forced finite.
        let mut data: Vec<u8> = (0..s.rows * stride)
            .map(|i| (i as u32).wrapping_mul(2654435761).to_le_bytes()[3])
            .collect();
        for row in data.chunks_exact_mut(stride) {
            match kind {
                Kind::Q8_0 => {
                    for b in row.as_chunks_mut::<34>().0 {
                        b[..2].copy_from_slice(&[0, 0x3c]);
                    }
                }
                Kind::Q5_0 => {
                    for b in row.as_chunks_mut::<22>().0 {
                        b[..2].copy_from_slice(&[0, 0x3c]);
                    }
                }
                Kind::Q4K => row[..4].copy_from_slice(&[0, 0x3c, 0, 0x34]),
                _ => row[208..].copy_from_slice(&[0, 0x3c]),
            }
        }
        (s, data)
    }
    #[test]
    fn resident_qkv_preserves_split_rows_and_saves_two_jobs() {
        use Kind::{Q4K, Q5_0, Q6K, Q8_0};
        let inputs = [(0..256).map(|i| (i % 17) as f32 / 8. - 1.).collect()];
        for kinds in [[Q4K; 3], [Q4K, Q4K, Q6K], [Q5_0, Q5_0, Q8_0]] {
            let mut data = Vec::new();
            let spans = kinds.map(|kind| {
                let (mut s, source) = split_span(kind);
                s.start = data.len();
                s.rows = if data.is_empty() { 4103 } else { 3671 };
                data.extend_from_slice(&source[..s.rows * s.stride]);
                s
            });
            let mut reader = Reader::new(std::io::Cursor::new(data.clone()), PAGE).unwrap();
            reader.resident = data;
            reader.timer.enabled = true;
            let mut pool = Pool::new(Parallelism {
                threads: 4,
                split_decode: true,
                ..Default::default()
            });
            pool.timing = Some(Default::default());
            let [separate, fused] = [false, true].map(|enabled| {
                reader.qkv_jobs = enabled;
                reader.timer.phases = Default::default();
                let mut output = spans.map(|_| [Vec::new()]);
                let [q, k, v] = &mut output;
                let (result, mut dispatch) = ml_tensor::dispatch::profile(|| {
                    reader.project_qkv(&mut pool, spans, &inputs, [q, k, v])
                });
                result.unwrap();
                dispatch.merge(&pool.take_dispatch());
                let workers = pool.take_worker_times();
                assert_eq!(workers.jobs, if enabled { 1 } else { 3 });
                let p = reader.timer.phases;
                assert_eq!(p.shared_qkv_calls, 1);
                assert_eq!(p.fused_qkv_calls, usize::from(enabled));
                assert_eq!(p.projection_calls[pool.threads().min(4)], 3);
                assert_eq!(p.projection_bytes, reader.resident.len() as u64);
                let kernels = p.kernel.iter().sum::<std::time::Duration>();
                assert_eq!(p.projection, p.pack + kernels + p.mixed_qkv_kernel);
                if enabled && kinds[0] != kinds[2] {
                    assert!(kernels.is_zero());
                } else {
                    assert!(p.mixed_qkv_kernel.is_zero());
                }
                let mut entries = dispatch.entries().copied().collect::<Vec<_>>();
                entries.sort_by_key(|e| (e.format, e.rows, e.path));
                assert_eq!(
                    entries.iter().map(|e| e.weight_bytes).sum::<u64>(),
                    p.projection_bytes
                );
                let bits =
                    output.map(|[row]| row.into_iter().map(f32::to_bits).collect::<Vec<_>>());
                (bits, workers.chunks, entries)
            });
            assert_eq!(separate, fused);
            // Even large resident projections must respect serial decode.
            pool.config.split_decode = false;
            reader.timer.phases = Default::default();
            let [mut q, mut k, mut v] = spans.map(|_| [Vec::new()]);
            reader
                .project_qkv(&mut pool, spans, &inputs, [&mut q, &mut k, &mut v])
                .unwrap();
            assert_eq!(reader.timer.phases.fused_qkv_calls, 0);
            assert_eq!(pool.take_worker_times().jobs, 0);
        }
    }

    #[test]
    fn shared_qkv_matches_independent_projections_and_counts_work_once() {
        use Kind::{Q4K, Q5_0, Q6K, Q8_0};
        let x: Vec<Vec<f32>> = (0..8)
            .map(|t| {
                (0..256)
                    .map(|i| ((i + 7 * t) % 31) as f32 / 9. - 1.5)
                    .collect()
            })
            .collect();
        for (kinds, repack, shared) in [
            ([Q5_0, Q5_0, Q8_0], true, true),
            ([Q4K; 3], true, true),
            ([Q4K, Q6K, Q4K], false, true),
            ([Q4K, Q6K, Q4K], true, false),
            ([Q4K, Q5_0, Q8_0], false, false),
        ] {
            let mut data = Vec::new();
            let spans = kinds.map(|kind| {
                let rows = if data.is_empty() { 3651 } else { 71 };
                let (block, stride) = match kind {
                    Q4K => (144, 144),
                    Q6K => (210, 210),
                    Q5_0 => (22, 176),
                    _ => (34, 272),
                };
                let start = data.len();
                data.extend((0..rows * stride).map(|i| ((i + start) % 43) as u8));
                for b in data[start..].chunks_exact_mut(block) {
                    let offset = if kind == Q6K { 208 } else { 0 };
                    b[offset..offset + 2].copy_from_slice(&[0, 0x38]);
                }
                Span {
                    kind,
                    rows,
                    start,
                    cols: 256,
                    stride,
                }
            });
            let mut reader = Reader::new(std::io::Cursor::new(data.clone()), PAGE).unwrap();
            reader.ggml_repack = repack;
            reader.qkv_jobs = true;
            reader.timer.enabled = true;
            for (split_decode, multi_token_kernel) in [(false, false), (true, true)] {
                let mut pool = Pool::new(Parallelism {
                    threads: 2,
                    split_decode,
                    multi_token_kernel,
                    ..Default::default()
                });
                for tokens in [1, 5, 8] {
                    let inputs = &x[..tokens];
                    let mut expected = spans.map(|s| vec![vec![0.; s.rows]; tokens]);
                    for (s, rows) in spans.into_iter().zip(&mut expected) {
                        reader
                            .project_batch(&mut pool, s, inputs, rows, |_, v| v)
                            .unwrap();
                    }
                    for resident in [false, true] {
                        reader.resident = if resident { data.clone() } else { Vec::new() };
                        reader.begin_request().unwrap();
                        reader.timer.phases = Default::default();
                        let mut actual = spans.map(|_| vec![Vec::new(); tokens]);
                        let [q, k, v] = &mut actual;
                        reader
                            .project_qkv(&mut pool, spans, inputs, [q, k, v])
                            .unwrap();
                        let p = reader.timer.phases;
                        assert_eq!(p.projection_calls.iter().sum::<usize>(), 3);
                        assert_eq!(p.shared_qkv_calls, usize::from(shared));
                        assert_eq!(p.fused_qkv_calls, 0);
                        assert_eq!(p.projection_bytes, data.len() as u64);
                        assert_eq!(reader.bytes, if resident { 0 } else { data.len() });
                        if tokens == 1 && resident {
                            assert_eq!(p.projection_calls[2] > 0, split_decode);
                        }
                        for (got, want) in actual.iter().flatten().zip(expected.iter().flatten()) {
                            assert_eq!(got.len(), want.len());
                            assert!(
                                got.iter()
                                    .zip(want)
                                    .all(|(x, y)| x.to_bits() == y.to_bits())
                            );
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn split_head_reuses_greedy_scores_and_writes_capture_directly() {
        let (span, data) = split_span(Kind::Q4K);
        let mut reader = Reader::new(std::io::Cursor::new(data), 1 << 20).unwrap();
        let x = vec![0.5; span.cols];
        let mut pool = Pool::new(Parallelism {
            threads: 3,
            split_decode: true,
            multi_token_kernel: true,
            ..Parallelism::default()
        });
        let expected = reader.argmax(&mut pool, span, &x, None).unwrap();
        let row = reader.head_scratch.as_ptr();
        assert_eq!(reader.head_scratch.len(), span.rows);
        assert_eq!(reader.argmax(&mut pool, span, &x, None).unwrap(), expected);
        assert_eq!(reader.head_scratch.as_ptr(), row);
        let capture = Vec::with_capacity(span.rows);
        let ptr = capture.as_ptr();
        reader.capture = Some(capture);
        assert_eq!(reader.argmax(&mut pool, span, &x, None).unwrap(), expected);
        let captured = reader.capture.take().unwrap();
        assert_eq!(captured.as_ptr(), ptr);
        assert_eq!(captured, reader.head_scratch);
        reader.clear_head_scratch();
        assert_eq!(reader.head_scratch.capacity(), 0);
    }
    #[test]
    fn single_token_row_split_matches_serial_bits() {
        for kind in [Kind::Q8_0, Kind::Q4K, Kind::Q6K] {
            let (s, mut data) = split_span(kind);
            let x: Vec<Vec<f32>> = vec![(0..s.cols).map(|i| (i % 29) as f32 / 7. - 2.).collect()];
            let mut reader = Reader::new(std::io::Cursor::new(data.clone()), 1 << 20).unwrap();
            let mut expected = vec![0.; s.rows];
            reader.project(s, &x[0], |i, v| expected[i] = v).unwrap();
            // Two identical best rows, far enough apart to land on different
            // workers. The lower index must win.
            let best = (0..s.rows)
                .max_by(|&a, &b| expected[a].total_cmp(&expected[b]))
                .unwrap();
            let row = data[best * s.stride..][..s.stride].to_vec();
            for at in [1234, 11000] {
                data[at * s.stride..][..s.stride].copy_from_slice(&row);
                expected[at] = expected[best];
            }
            let first = best.min(1234);
            for resident in [false, true] {
                let mut reader = Reader::new(std::io::Cursor::new(data.clone()), 1 << 20).unwrap();
                if resident {
                    reader.resident = data.clone();
                }
                reader.timer.enabled = true;
                let mut serial_hash = 0;
                for (threads, split_decode) in [
                    (1, false),
                    (1, true),
                    (2, true),
                    (3, true),
                    (4, true),
                    (7, true),
                ] {
                    let mut pool = Pool::new(Parallelism {
                        threads,
                        split_decode,
                        ..Parallelism::from(CpuSettings::default())
                    });
                    reader.begin_request().unwrap();
                    reader.timer.phases = Default::default();
                    let mut y = vec![vec![1.; s.rows]];
                    reader
                        .project_batch(&mut pool, s, &x, &mut y, |a, b| a + b)
                        .unwrap();
                    for (got, want) in y[0].iter().zip(&expected) {
                        assert_eq!(got.to_bits(), (1. + want).to_bits());
                    }
                    let mut hash = 1;
                    let (score, index) =
                        reader.argmax(&mut pool, s, &x[0], Some(&mut hash)).unwrap();
                    assert_eq!((score.to_bits(), index), (expected[best].to_bits(), first));
                    if threads == 1 {
                        serial_hash = hash;
                    }
                    assert_eq!(hash, serial_hash);
                    // The split really ran, and only when asked for.
                    let parallel: usize = reader.timer.phases.projection_calls[2..].iter().sum();
                    assert_eq!(parallel > 0, split_decode && threads > 1);
                }
            }
        }
    }
    #[test]
    fn multi_token_projection_matches_per_token_bits() {
        for kind in [Kind::Q8_0, Kind::Q5_0, Kind::Q4K, Kind::Q6K] {
            let (s, data) = split_span(kind);
            let x: Vec<Vec<f32>> = (0..7)
                .map(|t| {
                    (0..s.cols)
                        .map(|i| ((i + 3 * t) % 31) as f32 / 9. - 1.5)
                        .collect()
                })
                .collect();
            let mut reader = Reader::new(std::io::Cursor::new(data), 1 << 20).unwrap();
            let mut reference = None;
            for (threads, multi_token_kernel) in [(1, false), (1, true), (4, true)] {
                let mut pool = Pool::new(Parallelism {
                    threads,
                    multi_token_kernel,
                    ..Parallelism::from(CpuSettings::default())
                });
                for tokens in [2, 4, 5, 7] {
                    let mut y = vec![vec![1.; s.rows]; tokens];
                    reader.begin_request().unwrap();
                    reader
                        .project_batch(&mut pool, s, &x[..tokens], &mut y, |a, b| a + b)
                        .unwrap();
                    let bits: Vec<Vec<u32>> = y
                        .iter()
                        .map(|row| row.iter().map(|v| v.to_bits()).collect())
                        .collect();
                    let full = reference.get_or_insert_with(|| {
                        x.iter()
                            .map(|v| {
                                let mut row = vec![0u32; s.rows];
                                reader
                                    .project(s, v, |i, val| row[i] = (1. + val).to_bits())
                                    .unwrap();
                                row
                            })
                            .collect::<Vec<_>>()
                    });
                    assert_eq!(bits[..], full[..tokens]);
                }
            }
        }
    }
    #[test]
    fn worker_errors_and_panics_leave_the_reader_usable() {
        let s = Span {
            start: 0,
            rows: 2200,
            cols: 64,
            stride: 68,
            kind: Kind::Q8_0,
        };
        let mut data = vec![0u8; s.rows * s.stride];
        // An infinite block scale in one late row fails its dot.
        data[2000 * s.stride..][..2].copy_from_slice(&0x7c00u16.to_le_bytes());
        let mut reader = Reader::new(std::io::Cursor::new(data), 65536).unwrap();
        // Enough tokens for each tile to go to the workers.
        let x = vec![vec![1.; s.cols]; 16];
        let mut pool = Pool::new(Parallelism {
            threads: 4,
            ..Parallelism::from(CpuSettings::default())
        });
        let mut y = vec![vec![0.; s.rows]; x.len()];
        assert!(
            reader
                .project_batch(&mut pool, s, &x, &mut y, |a, b| a + b)
                .is_err()
        );
        reader.begin_request().unwrap();
        let good = Span { rows: 1900, ..s };
        let mut y = vec![vec![0.; good.rows]; x.len()];
        assert!(
            reader
                .project_batch(&mut pool, good, &x, &mut y, |_, _| panic!("intentional"))
                .is_err()
        );
        reader.begin_request().unwrap();
        reader
            .project_batch(&mut pool, good, &x, &mut y, |a, b| a + b)
            .unwrap();
    }
    #[test]
    fn failed_consumer_and_short_read_leave_no_pending_tiles() {
        // A test binary can be relinked while a long suite runs.
        // Keep the source immutable and exercise the actual prefetch worker.
        let end = 2 * 65536;
        let file = std::io::Cursor::new(vec![0x47u8; end]);
        let mut reader = Reader::new(file, 65536).unwrap();
        let s = Span {
            start: 0,
            rows: 2,
            cols: 16384,
            stride: 65536,
            kind: Kind::F32,
        };
        assert!(reader.raw(s, 0, 2, |_, _| Err("stop".into())).is_err());
        reader.begin_request().unwrap();
        assert!(
            reader
                .raw(Span { start: end, ..s }, 0, 2, |_, _| Ok(()))
                .is_err()
        );
        reader.begin_request().unwrap();
        assert_eq!((reader.bytes, reader.reads, reader.prefetched), (0, 0, 0));
        let mut calls = 0;
        reader
            .raw(
                Span {
                    stride: 4,
                    cols: 1,
                    ..s
                },
                0,
                1,
                |_, block| {
                    calls += 1;
                    assert_eq!(block, &[0x47; 4]);
                    Ok(())
                },
            )
            .unwrap();
        assert_eq!((calls, reader.bytes, reader.reads), (1, 4, 1));
    }
}
