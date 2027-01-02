//! A bounded two-tile reader. Only the worker owns the file cursor.
use super::{
    choice::Choice,
    phases::{Timer, kind_index, since},
    pool::Pool,
    saved::Saved,
};
use ml_tensor::{
    gguf::{Kind, Span},
    quant::{self, fill::Serial},
};
use sha2::{Digest, Sha256};
use std::{
    cell::RefCell,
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
    pages: std::sync::Arc<Vec<[u8; 32]>>,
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
// Activation values from which quantizing them on several threads pays.
const PARALLEL_VALUES: usize = 1 << 15;
// Vocabulary from which a first pass over the output matrix pays, the part of
// its rows one over which may need exact scores, and the memory it leaves free
// beyond what the request needs.
const SCREEN_ROWS: usize = 4096;
const SCREEN_PART: usize = 16;
/// Rows left by the first pass from which the tighter limit is worth its data.
const SCREEN_MANY: usize = 1024;
const SCREEN_KEEP: u64 = 256 << 20;
/// `count` values made on the pool's threads, in order.
fn collect_parallel<T: Send>(
    pool: &mut Pool,
    parallel: bool,
    count: usize,
    make: impl Fn(usize) -> Result<T, &'static str> + Sync,
) -> Result<Vec<T>, String> {
    let mut made: Vec<Option<T>> = std::iter::repeat_with(|| None).take(count).collect();
    pool.for_each(parallel, &mut made, |i, slot| {
        *slot = Some(make(i)?);
        Ok(())
    })?;
    Ok(made.into_iter().flatten().collect())
}
// Threads from which decode reads the repacked copy by choice. Five fast cores
// on SM7675 finish a word 5% sooner with it at lowered clocks, and no later at
// full ones. Four fast cores on SM7635 share less memory speed, not measured.
const SINGLE_THREADS: usize = 5;
/// The repacked form of a matrix: the retained buffer itself, or a copy that
/// is built now if there is none. A macro, so it borrows only these fields.
macro_rules! repacked {
    ($reader:ident, $span:expr, $get:ident, $view:ident, $fill:expr) => {
        if $reader.placed {
            placed_bytes(&$reader.resident, &$reader.holes, $span)
                .and_then(|data| quant::$view::placed(data, $span.stride))
        } else {
            let source = span_bytes(&$reader.resident, &$reader.holes, $span).unwrap_or_default();
            let copy = $reader.panels.$get($span, source, $fill);
            copy.map(|m| m.view())
        }
    };
}
/// A Q8_0 or Q4_0 matrix that `Reader::place` repacked. It never has a separate
/// copy.
macro_rules! placed_32 {
    ($reader:ident, $span:expr) => {
        ($reader.placed && matches!($span.kind, Kind::Q8_0 | Kind::Q4_0))
            .then(|| placed_bytes(&$reader.resident, &$reader.holes, $span))
            .flatten()
            .and_then(|data| quant::Ref32::placed($span.kind, data, $span.stride))
    };
}
/// A matrix that `Reader::place` repacked, for one token.
pub(super) enum Placed<'a> {
    Q4(quant::Q4kRef<'a>),
    Q6(quant::Q6kRef<'a>),
    /// Q8_0 or Q4_0.
    Small(quant::Ref32<'a>),
}

/// One activation in the forms that a set of `Placed` matrices reads.
pub(super) struct PlacedToken {
    /// What `q4` and `q6` are made from.
    k: Option<quant::PackedK>,
    q4: Option<quant::Q4kTokens>,
    q6: Option<quant::Q6kTokens>,
    q8: Option<quant::Q8Tokens>,
}

impl PlacedToken {
    pub(super) fn q8(&self) -> Option<&quant::Q8Tokens> {
        self.q8.as_ref()
    }

    pub(super) fn k(&self) -> Option<&quant::PackedK> {
        self.k.as_ref()
    }

    pub(super) fn new(x: &[f32], matrices: &[Placed<'_>]) -> Result<Self, &'static str> {
        let any = |f: fn(&Placed<'_>) -> bool| matrices.iter().any(f);
        let q4 = any(|m| matches!(m, Placed::Q4(_)));
        let q6 = any(|m| matches!(m, Placed::Q6(_)));
        let q8 = any(|m| matches!(m, Placed::Small(_)));
        let k = (q4 || q6).then(|| quant::PackedK::new(x)).transpose()?;
        let of = |wanted: bool| k.as_ref().filter(|_| wanted);
        Ok(Self {
            q4: of(q4).map(quant::Q4kTokens::single).transpose()?,
            q6: of(q6).map(quant::Q6kTokens::single).transpose()?,
            q8: q8
                .then(|| quant::Q8Tokens::single(&quant::Packed32::new(x)?))
                .transpose()?,
            k,
        })
    }
}

impl Placed<'_> {
    /// Row groups of every repacked format. Chunks are whole groups.
    const ROWS: usize = quant::Ref32::ROWS;

    pub(super) fn chunk(rows: usize, threads: usize) -> usize {
        rows.div_ceil(threads * super::pool::PARTS)
            .next_multiple_of(Self::ROWS)
    }

    pub(super) fn dot_one(
        &self,
        x: &PlacedToken,
        first: usize,
        count: usize,
        consume: impl FnMut(usize, f32),
    ) -> Result<(), &'static str> {
        const MISSING: &str = "missing repacked activation";
        match self {
            Self::Q4(m) => m.dot_one(x.q4.as_ref().ok_or(MISSING)?, first, count, consume),
            Self::Q6(m) => m.dot_one(x.q6.as_ref().ok_or(MISSING)?, first, count, consume),
            Self::Small(m) => m.dot_one(x.q8.as_ref().ok_or(MISSING)?, first, count, consume),
        }
    }
}

const _: () =
    assert!(quant::Q4kMatrix::ROWS == Placed::ROWS && quant::Q6kMatrix::ROWS == Placed::ROWS);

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
    /// The same without a setting, for a model whose two copies do not fit.
    single: bool,
    /// `ML2_REPACK_MIN_TOKENS`: prompt tokens a request needs before it builds
    /// repacked copies. 0 builds for every request.
    pub(super) repack_min: usize,
    /// Whether this request may build repacked copies. Existing ones are
    /// always usable.
    pub(super) repack_open: bool,
    /// Prompt tokens the next request will evaluate, when the caller knows.
    pub(super) expected: Option<usize>,
    /// Prompt tokens evaluated so far by the current request.
    pub(super) prefilled: usize,
    /// File ranges `[start, end)` whose original bytes were released from
    /// `resident` because a repacked form replaces them. Disjoint.
    holes: Vec<(usize, usize)>,
    /// The matrices in `holes` were repacked where they lie, so `resident`
    /// holds them in that form and no copy exists.
    placed: bool,
    /// Reads `resident`, so it goes before the buffer does.
    pub(super) gpu: RefCell<Option<super::gpu::Gpu>>,
    /// Shares of the GPU in the layers and in `screen`. They outlive `gpu`.
    pub(super) share: Choice,
    pub(super) head_share: Choice,
    /// Threads that a token of a reply does without, see `Model::narrow`.
    pub(super) less: Choice,
    /// Threads of a reply before `less`. The shares are timed per count, and one
    /// that is only on trial must not start them over.
    width: usize,
    saved: Option<Saved>,
    #[cfg(unix)]
    file: Option<std::fs::File>,
    #[cfg(unix)]
    digests: Option<std::sync::Arc<Vec<[u8; 32]>>>,
    #[cfg(unix)]
    verified_size: usize,
    jobs: SyncSender<Job>,
    done: Receiver<(Vec<u8>, Result<(), String>)>,
    free: Vec<Vec<u8>>,
    tile: usize,
    pub(super) timer: Timer,
    /// While set, `argmax` appends every score to it.
    pub(super) capture: Option<Vec<f32>>,
    // Reused across greedy steps and released when the request ends.
    head_scratch: Vec<f32>,
    /// File offset and first pass of the output matrix, see `screened`.
    screen: Option<(usize, quant::HeadScreen)>,
    /// Shares the work of `screen`, which it reads.
    screen_gpu: Option<super::gpu::HeadGpu>,
    /// Greedy predictions of this request that could have used `screen`.
    heads: usize,
    pub reads: usize,
    pub bytes: usize,
    pub prefetched: usize,
}
impl Reader {
    pub(super) fn is_placed(&self) -> bool {
        self.placed
    }
    pub(super) fn placed_bytes(&self) -> usize {
        if self.placed {
            self.holes.iter().map(|&(a, b)| b - a).sum()
        } else {
            0
        }
    }
    /// Drop secondary caches while keeping resident layer weights in RAM.
    /// If non-placed panels are the sole copy of released matrices, they
    /// must stay so `resident` remains usable.
    pub(super) fn trim_light(&mut self) {
        self.drop_screen();
        self.partial.clear();
        if self.placed || self.holes.is_empty() {
            self.panels.clear();
        }
    }
    pub(super) fn discard_resident(&mut self) {
        *self.gpu.get_mut() = None;
        self.panels.clear();
        self.partial.clear();
        self.resident = Vec::new();
        self.holes.clear();
        self.placed = false;
        self.single = false;
        self.drop_screen();
    }
    /// A pass over one token begins.
    pub(super) fn start_token(&mut self, threads: usize) {
        self.width = threads;
        if let Some(gpu) = self.gpu.get_mut() {
            gpu.start(self.share.next(threads));
            if gpu.risky()
                && let Some(saved) = &mut self.saved
                && saved.guard(0)
            {
                gpu.probe();
            }
        }
    }

    /// The layers of a pass are over, complete or not.
    pub(super) fn end_token(&mut self) {
        let gpu = self.gpu.get_mut();
        let Some(running) = gpu.as_mut().filter(|gpu| gpu.runs()) else {
            return;
        };
        match running.end() {
            _ if !running.usable() => self.share.turn_off(),
            // The number of threads is on trial.
            Some(_) if self.less.trying() => {}
            Some(time) => self.share.record(time),
            None => self.share.pause(),
        }
        if let Some(saved) = &mut self.saved {
            saved.settle(running.usable(), running.wrong());
        }
        // The other part would only find out later, and its first good pass would
        // take back the file that keeps the GPU off.
        if !running.usable() && (running.wrong() || !running.tested()) {
            self.head_share.turn_off();
        }
        if self.share.is_off() {
            // Gives the pages and the GPU context back.
            *gpu = None;
            if self.head_share.is_off() {
                self.screen_gpu = None;
            }
        }
        if let Some(saved) = &mut self.saved {
            saved.update(&self.share, &self.head_share, &self.less);
        }
    }

    /// Whether a share of the GPU is on trial.
    pub(super) fn trying(&self) -> bool {
        self.share.trying() || self.head_share.trying()
    }

    /// A token with its prediction took this long.
    pub(super) fn end_step(&mut self, time: std::time::Duration) {
        if self.trying() {
            return;
        }
        self.less.record(time);
        if let Some(saved) = &mut self.saved {
            saved.update(&self.share, &self.head_share, &self.less);
        }
    }

    /// Whether decode reads the repacked copies and originals are released.
    fn once(&self) -> bool {
        self.q4_once || self.single || self.placed
    }
    /// Bytes still held for the whole model beside the repacked copies.
    pub(super) fn resident_bytes(&self) -> usize {
        if self.placed {
            return self.resident.capacity();
        }
        let released: usize = self.holes.iter().map(|&(a, b)| b - a).sum();
        self.resident.capacity().saturating_sub(released)
    }
    /// The whole matrix, when the full or the partial copy holds it.
    pub(super) fn held_rows(&self, s: Span) -> Option<&[u8]> {
        if self.resident.is_empty() {
            self.partial.lookup(s)
        } else {
            span_bytes(&self.resident, &self.holes, s)
        }
    }
    /// The matrices, if `place` repacked every one of them.
    pub(super) fn placed_all<const N: usize>(&self, spans: [Span; N]) -> Option<[Placed<'_>; N]> {
        let found = spans.map(|s| {
            let data = self
                .placed
                .then(|| placed_bytes(&self.resident, &self.holes, s))??;
            match s.kind {
                Kind::Q4K => quant::Q4kRef::placed(data, s.stride).map(Placed::Q4),
                Kind::Q6K => quant::Q6kRef::placed(data, s.stride).map(Placed::Q6),
                Kind::Q8_0 | Kind::Q4_0 => {
                    quant::Ref32::placed(s.kind, data, s.stride).map(Placed::Small)
                }
                _ => None,
            }
        });
        if found.iter().any(Option::is_none) {
            return None;
        }
        Some(found.map(Option::unwrap))
    }
    /// Without any setting, repack for long prompts where the CPU gains.
    pub(super) fn repack_by_default(&mut self) {
        if quant::repack_by_default() {
            self.q4_repack = true;
            self.repack_min = super::repack::min_tokens_from_env(true);
            self.panels.configure_auto();
        }
    }
    /// Whether single-token decode reads this kind from the repacked copies.
    pub(super) fn decodes_panels(&self, kind: Kind) -> bool {
        match kind {
            Kind::Q4K | Kind::Q6K => self.placed || self.once() && self.panels.enabled(),
            Kind::Q5_0 => self.panels.decode_enabled(),
            Kind::Q8_0 | Kind::Q4_0 => self.placed,
            _ => false,
        }
    }
    /// Whether the matrix may use a repacked copy: this request qualifies, or
    /// the repacked form is already resident.
    fn panel_ok(&self, s: Span) -> bool {
        if self.placed {
            return released(&self.holes, s);
        }
        self.repack_open || self.panels.contains(s.start)
    }
    /// Count prompt tokens of the current request. True when this call opens
    /// repacking, so the caller may release the originals now.
    pub(super) fn admit_prefill(&mut self, tokens: usize, counted: bool) -> bool {
        if self.repack_open || !counted || self.expected.is_some() {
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
        let lost = |&(start, _): &(usize, usize)| !self.panels.contains(start);
        if !self.placed && self.holes.iter().any(lost) {
            self.discard_resident();
        }
    }
    /// The listed matrices of these kinds the buffer holds as in the file.
    fn repackable(&self, spans: &[Span], kinds: &[Kind]) -> Result<Vec<Span>, String> {
        let mut found: Vec<Span> = spans
            .iter()
            .copied()
            .filter(|&s| {
                kinds.contains(&s.kind) && span_bytes(&self.resident, &self.holes, s).is_some()
            })
            .collect();
        found.sort_unstable_by_key(|s| s.start);
        found.dedup_by_key(|s| s.start);
        if found
            .windows(2)
            .any(|w| w[0].start + w[0].rows * w[0].stride > w[1].start)
        {
            return Err("overlapping projection spans".into());
        }
        Ok(found)
    }
    /// Without any setting, repack the listed matrices where they lie in the
    /// retained buffer. The fast layout takes the same room, so every prompt
    /// and every generated token uses it, at no cost in memory. A matrix whose
    /// rows do not fill whole groups stays as it is.
    pub(super) fn place(&mut self, spans: &[Span], pool: &mut Pool) -> Result<(), String> {
        if self.resident.is_empty()
            || !self.q4_repack
            || self.ggml_repack
            || self.once()
            || !self.panels.automatic()
            || self.panels.bytes() != 0
        {
            return Ok(());
        }
        for s in self.repackable(spans, &[Kind::Q4K, Kind::Q6K, Kind::Q8_0, Kind::Q4_0])? {
            let end = s.start + s.rows * s.stride;
            let data = &mut self.resident[s.start..end];
            let done = match s.kind {
                _ if !s.rows.is_multiple_of(quant::Q4kMatrix::ROWS) => continue,
                Kind::Q4K => quant::Q4kMatrix::place(data, s.stride, pool),
                Kind::Q8_0 | Kind::Q4_0 => quant::Ref32::place(s.kind, data, s.stride, pool),
                _ => quant::Q6kMatrix::place(data, s.stride, pool),
            };
            if done.is_err() {
                // Half converted. Read the file again and leave it as it is.
                self.discard_resident();
                self.q4_repack = false;
                return Ok(());
            }
            self.holes.push((s.start, end));
            self.placed = true;
        }
        if self.placed && !self.share.is_off() {
            let saved = self.saved.insert(Saved::new(spans));
            saved.load(&mut self.share, &mut self.head_share, &mut self.less);
            if !self.share.is_off() {
                let gpu = super::gpu::Gpu::open(&self.resident, spans);
                if gpu.as_ref().is_some_and(super::gpu::Gpu::tested) {
                    self.share.expect_gain(super::gpu::FIRST_SHARE);
                    self.head_share.expect_gain(super::gpu::FIRST_HEAD_SHARE);
                }
                *self.gpu.get_mut() = gpu;
            }
        }
        Ok(())
    }
    /// Keep one copy of the listed Q4_K and Q6_K matrices, the repacked one.
    /// Each matrix returns its original pages before the next is built, so a
    /// model converts in little more memory than it already holds. Without
    /// `ML2_REPACK_ONCE` this happens when the originals and all copies do not
    /// fit together, or with `SINGLE_THREADS`. Returns the bytes released.
    pub(super) fn release_q4k(&mut self, spans: &[Span], pool: &mut Pool) -> Result<usize, String> {
        if self.resident.is_empty() || !self.q4_repack || self.placed {
            return Ok(0);
        }
        let pending = self.repackable(spans, &[Kind::Q4K, Kind::Q6K])?;
        if !self.once() {
            let copies = pending
                .iter()
                .filter(|s| !self.panels.contains(s.start))
                .filter_map(|s| match s.kind {
                    Kind::Q4K => quant::Q4kMatrix::required(s.rows, s.stride),
                    _ => quant::Q6kMatrix::required(s.rows, s.stride),
                })
                .sum();
            if !self
                .panels
                .single_copy(copies, pool.threads() >= SINGLE_THREADS)
            {
                return Ok(0);
            }
            self.single = true;
        }
        let mut released = 0;
        for s in pending {
            let Some(data) = span_bytes(&self.resident, &self.holes, s) else {
                continue;
            };
            let built = if s.kind == Kind::Q4K {
                self.panels.get_q4k(s, data, pool).is_some()
            } else {
                self.panels.get_q6k(s, data, pool).is_some()
            };
            if built {
                let end = s.start + s.rows * s.stride;
                self.holes.push((s.start, end));
                // Whole pages per part, so none straddles two threads.
                const PART: usize = 1 << 20;
                let old = &mut self.resident[s.start..end];
                let skip = old.as_ptr().align_offset(1 << 14).min(old.len());
                pool.for_chunks(true, &mut old[skip..], PART, |_, part| {
                    ml2_hardware::memory::return_pages(part);
                    Ok(())
                })?;
                self.panels.freed(end - s.start);
                released += end - s.start;
            }
        }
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
        let pages = std::sync::Arc::new(pages);
        #[cfg(unix)]
        let reopen_file = (&file as &dyn std::any::Any)
            .downcast_ref::<std::fs::File>()
            .and_then(|f| f.try_clone().ok());
        #[cfg(unix)]
        let digests = reopen_file.as_ref().map(|_| std::sync::Arc::clone(&pages));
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
        let repack_min = super::repack::min_tokens_from_env(false);
        Ok(Self {
            qkv_jobs: std::env::var_os("ML2_QKV_JOBS").is_some_and(|v| v == "1"),
            ggml_repack: false,
            resident: Vec::new(),
            partial: Default::default(),
            panels: Default::default(),
            q4_repack: quant::q4_repack_enabled(),
            q4_once: quant::q4_repack_once_enabled(),
            single: false,
            repack_min,
            repack_open: repack_min == 0,
            expected: None,
            prefilled: 0,
            holes: Vec::new(),
            placed: false,
            gpu: RefCell::new(None),
            share: Choice::new(super::gpu::layer_shares()).fix(!super::gpu::adapt()),
            head_share: Choice::new(super::gpu::head_shares()).fix(!super::gpu::adapt()),
            width: 1,
            less: Choice::new(&[1, 2])
                .by(super::choice::THREADS)
                .fix(!super::gpu::adapt() || std::env::var_os("ML2_DECODE_THREADS").is_some()),
            saved: None,
            #[cfg(unix)]
            file: reopen_file,
            #[cfg(unix)]
            digests,
            #[cfg(unix)]
            verified_size: size,
            jobs,
            done,
            free: vec![Vec::with_capacity(tile), Vec::with_capacity(tile)],
            tile,
            timer: Timer::default(),
            capture: None,
            head_scratch: Vec::new(),
            screen: None,
            screen_gpu: None,
            heads: 0,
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
        self.placed = false;
        Ok(true)
    }
    /// Like `retain_cancellable`, but on Unix with `threads > 1` and a cloned
    /// `File` handle reads and verifies 1 MiB blocks in parallel.
    pub fn retain_cancellable_parallel(
        &mut self,
        len: usize,
        threads: usize,
        cancel: &AtomicBool,
    ) -> Result<bool, String> {
        #[cfg(unix)]
        if threads > 1
            && len != 0
            && self.free.len() == 2
            && len == self.verified_size
            && let (Some(file), Some(digests)) = (&self.file, &self.digests)
        {
            super::check_cancel(cancel)?;
            self.partial.clear();
            let mut buf = Vec::new();
            if buf.try_reserve_exact(len).is_err() {
                return Ok(false);
            }
            let cached = super::verify::cached(len, crate::resources::available_memory());
            super::verify::read_blocks_verified(
                file, len, cached, &mut buf, threads, digests, cancel,
            )?;
            self.bytes += buf.len();
            self.reads += 1;
            self.resident = buf;
            // A fresh buffer holds every original byte again.
            self.holes.clear();
            self.placed = false;
            return Ok(true);
        }
        #[cfg(not(unix))]
        let _ = threads;
        self.retain_cancellable(len, cancel)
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
        self.repack_open = self.repack_min == 0
            || self
                .expected
                .is_some_and(|tokens| tokens >= self.repack_min);
        self.prefilled = 0;
        self.heads = 0;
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
        if s.kind == Kind::Q4K
            && self.decodes_panels(s.kind)
            && self.panel_ok(s)
            && let Some(matrix) = repacked!(self, s, get_q4k, Q4kRef, &mut Serial)
        {
            let token = quant::Q4kTokens::single(&quant::PackedK::new(x)?)?;
            return matrix
                .dot_one(&token, 0, s.rows, consume)
                .map_err(String::from);
        }
        if s.kind == Kind::Q6K
            && self.decodes_panels(s.kind)
            && self.panel_ok(s)
            && let Some(matrix) = repacked!(self, s, get_q6k, Q6kRef, &mut Serial)
        {
            let token = quant::Q6kTokens::single(&quant::PackedK::new(x)?)?;
            return matrix
                .dot_one(&token, 0, s.rows, consume)
                .map_err(String::from);
        }
        if let Some(matrix) = placed_32!(self, s) {
            let token = quant::Q8Tokens::single(&quant::Packed32::new(x)?)?;
            return matrix
                .dot_one(&token, 0, s.rows, consume)
                .map_err(String::from);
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

    pub(super) fn screen_bytes(&self) -> usize {
        self.screen.as_ref().map_or(0, |(_, s)| s.bytes())
    }
    /// Give the first pass back. Predictions then score every row again.
    pub(super) fn drop_screen(&mut self) {
        self.screen_gpu = None;
        self.screen = None;
    }

    /// `argmax` through a cheap first pass, see `quant::HeadScreen`. `None`
    /// when the first pass does not apply or leaves too many rows.
    fn screened(
        &mut self,
        pool: &mut Pool,
        s: Span,
        x: &[f32],
    ) -> Result<Option<(f32, usize)>, String> {
        if !matches!(s.kind, Kind::Q6K | Kind::Q8_0)
            || s.rows < SCREEN_ROWS
            || x.len() != s.cols
            || self.ggml_repack
        {
            return Ok(None);
        }
        self.heads += 1;
        if self.screen.as_ref().is_none_or(|&(at, _)| at != s.start) {
            // The first prediction ends the prompt, so building would delay
            // the first token. One try per request, at the second one.
            if self.heads != 2 {
                return Ok(None);
            }
            let room = self
                .panels
                .floor()
                .max(crate::resources::WEIGHT_HEADROOM)
                .saturating_add(SCREEN_KEEP);
            let Some(bytes) = quant::HeadScreen::required(s.kind, s.rows, s.stride) else {
                return Ok(None);
            };
            if crate::resources::available_memory()
                .is_none_or(|free| free < room.saturating_add(bytes as u64))
            {
                return Ok(None);
            }
            self.build_screen(pool, s);
        }
        self.through_screen(pool, s, x)
    }

    fn build_screen(&mut self, pool: &mut Pool, s: Span) {
        self.drop_screen();
        let built = self
            .held_rows(s)
            .and_then(|rows| quant::HeadScreen::new_with(s.kind, rows, s.stride, pool).ok());
        // HeadGpu shares the first pass independently of layer GPU sharing.
        if let Some(screen) = &built
            && self.placed
            && !self.head_share.is_off()
            && super::gpu::allowed()
        {
            self.screen_gpu = super::gpu::HeadGpu::open(screen);
        }
        self.screen = built.map(|screen| (s.start, screen));
    }

    fn through_screen(
        &mut self,
        pool: &mut Pool,
        s: Span,
        x: &[f32],
    ) -> Result<Option<(f32, usize)>, String> {
        let mut estimates = std::mem::take(&mut self.head_scratch);
        estimates.resize(s.rows, 0.);
        // One trial at a time, independent of layer GPU sharing.
        let mut gpu = self.screen_gpu.take();
        let choose = gpu.is_some() && !self.head_share.is_off();
        if let Some(gpu) = &mut gpu {
            let share = if choose {
                self.head_share.next(self.width)
            } else {
                0
            };
            gpu.start(share);
            if gpu.risky()
                && let Some(saved) = &mut self.saved
            {
                saved.guard(1);
            }
        }
        let started = std::time::Instant::now();
        let found = self.search(pool, s, x, &mut estimates, gpu.as_mut());
        if let Some(gpu) = &mut gpu {
            let time = started.elapsed();
            match gpu.end() {
                true if choose && !self.less.trying() => self.head_share.record(time),
                true => {}
                false => self.head_share.pause(),
            }
            if !gpu.usable() {
                self.head_share.turn_off();
                // As in `end_token`.
                if gpu.wrong() || !gpu.tested() {
                    self.share.turn_off();
                    *self.gpu.get_mut() = None;
                }
            }
            if let Some(saved) = &mut self.saved {
                saved.settle(gpu.usable(), gpu.wrong());
                saved.update(&self.share, &self.head_share, &self.less);
            }
        }
        self.screen_gpu = gpu.filter(|_| !self.head_share.is_off());
        self.head_scratch = estimates;
        found
    }

    fn search(
        &self,
        pool: &mut Pool,
        s: Span,
        x: &[f32],
        estimates: &mut [f32],
        gpu: Option<&mut super::gpu::HeadGpu>,
    ) -> Result<Option<(f32, usize)>, String> {
        let (Some((_, screen)), Some(data)) = (&self.screen, self.held_rows(s)) else {
            return Ok(None);
        };
        let packed = quant::HeadActivation::new(s.kind, x)?;
        let Some(token) = screen.token(&packed) else {
            return Ok(None);
        };
        let parallel = pool.config.split_decode && pool.threads() > 1;
        let threads = pool.threads();
        let mut estimate = |first: usize, out: &mut [f32]| {
            let chunk = out
                .len()
                .div_ceil(threads * super::pool::PARTS)
                .next_multiple_of(quant::HeadScreen::ROWS);
            pool.for_chunks(parallel, out, chunk, |i, part| {
                screen
                    .estimate(&token, first + i * chunk, part)
                    .map_err(String::from)
            })
        };
        // The GPU takes the last rows if it can.
        let mut gpu = gpu.filter(|_| parallel);
        let cut = gpu
            .as_mut()
            .map_or(s.rows, |gpu| gpu.begin(s.rows, s.cols, &packed));
        let (own, rest) = estimates.split_at_mut(cut);
        estimate(0, own)?;
        if let Some(gpu) = gpu.filter(|_| !rest.is_empty()) {
            gpu.finish(rest, |first, out| estimate(cut + first, out))?;
        }
        let exact = |row: usize| -> Result<f32, String> {
            packed
                .score(&data[row * s.stride..][..s.stride])
                .map_err(String::from)
        };
        let mut first = 0;
        for (i, &estimate) in estimates.iter().enumerate() {
            if estimate > estimates[first] {
                first = i;
            }
        }
        let least = exact(first)?;
        // `first` is among them, because its own score cannot exceed its bound.
        let limit = s.rows / SCREEN_PART;
        let mut left: Vec<(u32, f32)> = screen
            .reaching(&token, estimates, least)
            .map(|row| (row as u32, 0.))
            .collect();
        if left.len() > SCREEN_MANY {
            screen.refine(data, &token, estimates, least, pool, &mut left)?;
        }
        if left.len() > limit {
            return Ok(None);
        }
        pool.for_chunks(parallel && left.len() >= 256, &mut left, 32, |_, part| {
            for (row, score) in part {
                *score = exact(*row as usize)?;
            }
            Ok(())
        })?;
        let mut best = (f32::NEG_INFINITY, 0);
        for (row, score) in left {
            if score > best.0 {
                best = (score, row as usize);
            }
        }
        Ok(Some(best))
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
        if hash.is_none() && self.capture.is_none() && quant::head_screen_enabled() {
            let started = self.timer.start();
            let waited = self.timer.phases.read_wait;
            if let Some(best) = self.screened(pool, s, x)? {
                self.record(
                    s,
                    since(started),
                    Default::default(),
                    waited,
                    pool.threads(),
                );
                return Ok(best);
            }
        }
        let mut best = (f32::NEG_INFINITY, 0);
        let mut capture = self.capture.take();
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
                if let Some(hash) = hash {
                    for (i, &score) in scores.iter().enumerate() {
                        *hash = (*hash ^ u64::from(score.to_bits())).wrapping_mul(0x100_0000_01b3);
                        if score.is_nan() || score > best.0 {
                            best = (score, i);
                        }
                    }
                } else {
                    for (i, &score) in scores.iter().enumerate() {
                        if score.is_nan() || score > best.0 {
                            best = (score, i);
                        }
                    }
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
                if let Some(hash) = hash.as_deref_mut() {
                    *hash = (*hash ^ u64::from(score.to_bits())).wrapping_mul(0x100_0000_01b3);
                }
                if score.is_nan() || score > best.0 {
                    best = (score, i);
                }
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
        let best_row = |row: &[f32]| {
            let mut best = (f32::NEG_INFINITY, 0);
            for (i, &score) in row.iter().enumerate() {
                if score.is_nan() || score > best.0 {
                    best = (score, i);
                }
            }
            best
        };
        let can_screen = self.capture.is_none()
            && quant::head_screen_enabled()
            && !self.ggml_repack
            && matches!(s.kind, Kind::Q6K | Kind::Q8_0)
            && s.rows >= SCREEN_ROWS
            && !xs.is_empty()
            && xs.iter().all(|row| row.len() == s.cols)
            && self.screen.as_ref().is_some_and(|&(at, _)| at == s.start);
        if can_screen {
            let mut results = vec![None; xs.len()];
            let mut missed = Vec::new();
            for (i, row) in xs.iter().enumerate() {
                let started = self.timer.start();
                let waited = self.timer.phases.read_wait;
                if let Some(best) = self.through_screen(pool, s, row)? {
                    if started.is_some() {
                        self.record(
                            s,
                            since(started),
                            Default::default(),
                            waited,
                            pool.threads(),
                        );
                    }
                    results[i] = Some(best);
                } else {
                    missed.push(i);
                }
            }
            if !missed.is_empty() {
                let fallback_xs: Vec<Vec<f32>> = missed.iter().map(|&i| xs[i].clone()).collect();
                let mut scores = vec![vec![0.; s.rows]; fallback_xs.len()];
                self.project_batch(pool, s, &fallback_xs, &mut scores, |_, v| v)?;
                for (idx, row) in missed.into_iter().zip(&scores) {
                    results[idx] = Some(best_row(row));
                }
            }
            return Ok(results.into_iter().map(Option::unwrap).collect());
        }
        let mut scores = vec![vec![0.; s.rows]; xs.len()];
        self.project_batch(pool, s, xs, &mut scores, |_, v| v)?;
        Ok(scores.iter().map(|row| best_row(row)).collect())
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
    /// One or two expert projections over the same inputs, always read in
    /// file layout. Expert stacks are never listed for repacking, so no copy
    /// may overlap them. Finding one means the layout is wrong, and the read
    /// fails rather than guessing.
    pub(super) fn project_file(
        &mut self,
        pool: &mut Pool,
        spans: &[Span],
        inputs: &[Vec<f32>],
        outs: &mut [&mut [Vec<f32>]],
        update: impl Fn(f32, f32) -> f32 + Sync,
    ) -> Result<(), String> {
        if spans.is_empty() || spans.len() > 2 || spans.len() != outs.len() {
            return Err("projection span count mismatch".into());
        }
        for (s, out) in spans.iter().zip(outs.iter()) {
            let end = s.start + s.rows * s.stride;
            if self.panels.contains(s.start)
                || self.holes.iter().any(|&(a, b)| a < end && s.start < b)
            {
                return Err("expert matrix overlaps a repacked copy".into());
            }
            if out.len() != inputs.len()
                || out.iter().any(|y| y.len() != s.rows)
                || inputs.is_empty()
                || inputs.iter().any(|x| x.len() != s.cols)
            {
                return Err("projection batch shape mismatch".into());
            }
        }
        if self.resident.is_empty() {
            for &s in spans {
                self.partial.used(s, inputs.len());
            }
        }
        match (spans, outs) {
            ([a], [o]) => self.project_cpu(pool, [*a], inputs, [&mut **o], update),
            ([a, b], [o, p]) => {
                self.project_cpu(pool, [*a, *b], inputs, [&mut **o, &mut **p], update)
            }
            _ => Err("projection span count mismatch".into()),
        }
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
        if let ([x], [y]) = (inputs, &mut *out)
            && self.project_shared(pool, s, x, y, &update)?
        {
            return Ok(());
        }
        // Released matrices are only readable through their repacked copy.
        macro_rules! resident_one {
            ($kind:expr, $found:expr, $matrix:ty, $packed:ty, $tokens:expr) => {
                if let [x] = inputs
                    && s.kind == $kind
                    && self.decodes_panels($kind)
                    && self.panel_ok(s)
                {
                    let start = self.timer.start();
                    if let Some(matrix) = $found {
                        let repack = since(start);
                        let token = $tokens(&<$packed>::new(x)?)?;
                        let pack = since(start).saturating_sub(repack);
                        let parallel = pool.config.split_decode
                            && pool.threads() > 1
                            && s.stride * s.rows >= PARALLEL_BYTES;
                        let threads = if parallel { pool.threads() } else { 1 };
                        let out = &mut out[0];
                        let chunk = if parallel {
                            out.len()
                                .div_ceil(threads * super::pool::PARTS)
                                .next_multiple_of(<$matrix>::ROWS)
                        } else {
                            out.len()
                        };
                        pool.for_chunks(parallel, out, chunk, |i, ys| {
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
                            self.record(s, since(start), pack + repack, waited, threads);
                            self.timer.phases.pack -= repack;
                        }
                        return Ok(());
                    }
                }
            };
        }
        resident_one!(
            Kind::Q4K,
            repacked!(self, s, get_q4k, Q4kRef, pool),
            quant::Q4kMatrix,
            quant::PackedK,
            quant::Q4kTokens::single
        );
        resident_one!(
            Kind::Q6K,
            repacked!(self, s, get_q6k, Q6kRef, pool),
            quant::Q6kMatrix,
            quant::PackedK,
            quant::Q6kTokens::single
        );
        resident_one!(
            Kind::Q8_0,
            placed_32!(self, s),
            quant::Ref32,
            quant::Packed32,
            quant::Q8Tokens::single
        );
        resident_one!(
            Kind::Q4_0,
            placed_32!(self, s),
            quant::Ref32,
            quant::Packed32,
            quant::Q8Tokens::single
        );
        if let [x] = inputs
            && s.kind == Kind::Q5_0
            && self.panels.decode_enabled()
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

    /// One activation through a repacked matrix, with the last rows on the GPU.
    /// False if it has no part in this, and then nothing has run.
    fn project_shared(
        &mut self,
        pool: &mut Pool,
        s: Span,
        x: &[f32],
        out: &mut [f32],
        update: &(impl Fn(f32, f32) -> f32 + Sync),
    ) -> Result<bool, String> {
        let threads = pool.threads();
        let parallel = pool.config.split_decode && threads > 1;
        let mut guard = self.gpu.borrow_mut();
        let Some(gpu) = guard.as_mut().filter(|gpu| parallel && gpu.takes(&[s])) else {
            return Ok(false);
        };
        let Some(matrices) = self.placed_all([s]) else {
            return Ok(false);
        };
        let started = self.timer.start();
        let token = PlacedToken::new(x, &matrices)?;
        let pack = since(started);
        let mut run = |out: &mut [f32], first: usize| {
            let chunk = Placed::chunk(out.len(), threads);
            pool.for_chunks(true, out, chunk, |i, y| {
                matrices[0]
                    .dot_one(&token, first + i * chunk, y.len(), |j, value| {
                        y[j] = update(y[j], value);
                    })
                    .map_err(String::from)
            })
        };
        if let Some([cut]) = gpu.begin([s], &token) {
            let (own, rest) = out.split_at_mut(cut);
            run(own, 0)?;
            if let Some(scores) = gpu.finish(&matrices, [s.rows], [cut], &token) {
                for (y, &value) in rest.iter_mut().zip(scores) {
                    *y = update(*y, value);
                }
            } else {
                run(rest, cut)?;
            }
        } else {
            run(out, 0)?;
        }
        drop(guard);
        self.record_job(&[s], started, pack, threads);
        if started.is_some() {
            self.timer.phases.panel_calls += 1;
        }
        Ok(true)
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
        let special = inputs.len() == 1 && spans.iter().any(|s| self.decodes_panels(s.kind));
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
        if let [x] = inputs
            && pool.config.split_decode
            && pool.threads() > 1
            && spans.iter().map(|s| s.rows * s.stride).sum::<usize>() >= PARALLEL_BYTES
            && !crate::ablation::disabled("qkv")
            && let Some(matrices) = self.placed_all(spans)
        {
            // One job instead of three, so the threads meet once.
            let started = self.timer.start();
            let token = PlacedToken::new(x, &matrices)?;
            let pack = since(started);
            let threads = pool.threads();
            let rows = spans.map(|s| s.rows);
            let mut gpu = self.gpu.borrow_mut();
            let shared = gpu
                .as_mut()
                .and_then(|gpu| Some((gpu.begin(spans, &token)?, gpu)));
            let cut = shared.as_ref().map_or(rows, |s| s.0);
            let mut run = |outputs: [&mut [f32]; 3], first: [usize; 3]| {
                let chunks = [0, 1, 2].map(|m| Placed::chunk(outputs[m].len(), threads));
                pool.for_three(outputs, chunks, |m, i, y| {
                    let first = first[m] + i * chunks[m];
                    matrices[m]
                        .dot_one(&token, first, y.len(), |j, value| y[j] = value)
                        .map_err(String::from)
                })
            };
            let [q, k, v] = outputs.map(|out| out[0].as_mut_slice());
            let (q, k, v) = (
                q.split_at_mut(cut[0]),
                k.split_at_mut(cut[1]),
                v.split_at_mut(cut[2]),
            );
            run([q.0, k.0, v.0], [0; 3])?;
            if let Some((_, gpu)) = shared {
                if let Some(mut scores) = gpu.finish(&matrices, rows, cut, &token) {
                    for y in [q.1, k.1, v.1] {
                        let (own, rest) = scores.split_at(y.len());
                        y.copy_from_slice(own);
                        scores = rest;
                    }
                } else {
                    run([q.1, k.1, v.1], cut)?;
                }
            }
            drop(gpu);
            self.record_job(&spans, started, pack, threads);
            if started.is_some() {
                self.timer.phases.shared_qkv_calls += 1;
                self.timer.phases.fused_qkv_calls += 1;
            }
            return Ok(());
        }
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
            && !spans.iter().any(|s| self.decodes_panels(s.kind))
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
            *slot = self.held_rows(s).ok_or("short matrix")?;
        }
        let chunks = spans.map(|s| {
            let pair = matches!(s.kind, Kind::Q4K | Kind::Q6K) && quant::ArmTiles::current().decode;
            let rows = projection_chunk(s.rows, threads, pair, false);
            if s.kind == Kind::Q8_0 && quant::q8_rows_enabled() {
                rows.next_multiple_of(4).min(s.rows)
            } else {
                rows
            }
        });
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
        self.record_job(&spans, started, pack, threads);
        if started.is_some() {
            self.timer.phases.fused_qkv_calls += 1;
        }
        Ok(())
    }

    /// Count one job that covered several matrices.
    pub(super) fn record_job(
        &mut self,
        spans: &[Span],
        started: Option<std::time::Instant>,
        pack: std::time::Duration,
        threads: usize,
    ) {
        if started.is_none() {
            return;
        }
        let total = since(started);
        let p = &mut self.timer.phases;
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
        let spread =
            pool.threads() > 1 && inputs.len().saturating_mul(spans[0].cols) >= PARALLEL_VALUES;
        macro_rules! multiply {
            ($packed:ty, $row_bytes:expr) => {{
                // Only batched inputs require a heap array of packed rows.
                let single;
                let batch;
                let packed = if let [x] = inputs {
                    single = <$packed>::new(x)?;
                    std::slice::from_ref(&single)
                } else {
                    let gemm = self.ggml_repack;
                    batch = collect_parallel(pool, spread, inputs.len(), |i| {
                        let x = &inputs[i];
                        if gemm
                            && ((kind == Kind::Q4K && i < inputs.len() / 4 * 4)
                                || (kind == Kind::Q6K && inputs.len() >= 8))
                        {
                            <$packed>::new_gemm(x)
                        } else {
                            <$packed>::new(x)
                        }
                    })?;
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
                let mut interleaved8 = None;
                for (s, out) in spans.into_iter().zip(outputs) {
                    let started = self.timer.start();
                    // A released matrix has no other copy in memory, so even a
                    // short group must use the repacked one.
                    let grouped = batched && packed.len() >= TOKENS
                        || packed.len() > 1 && released(&self.holes, s);
                    let q4 = self.q4_repack && grouped && s.kind == Kind::Q4K && self.panel_ok(s);
                    // Whole matrices in a repacked form, for groups of tokens.
                    macro_rules! resident_rows {
                        ($on:expr, $batch:expr, $found:expr, $cache:ident, $tokens:ident, $matrix:ident) => {
                            if $on
                                && !self.ggml_repack
                                && let Some(tokens) = $batch
                                && let Some(matrix) = $found
                            {
                                let repack = since(started);
                                let mut interleave = std::time::Duration::ZERO;
                                if $cache.is_none() {
                                    let start = self.timer.start();
                                    let count = tokens.len().div_ceil(TOKENS);
                                    $cache = Some(collect_parallel(pool, spread, count, |i| {
                                        let group = &tokens[i * TOKENS..];
                                        quant::$tokens::new(&group[..group.len().min(TOKENS)])
                                    })?);
                                    interleave = since(start);
                                }
                                let groups = $cache.as_deref().unwrap_or_default();
                                let parallel = allow_split
                                    && pool.threads() > 1
                                    && (s.rows * s.stride).saturating_mul(packed.len())
                                        >= PARALLEL_BYTES;
                                let threads = if parallel { pool.threads() } else { 1 };
                                let chunk = if parallel {
                                    projection_chunk(s.rows, threads, false, layout)
                                        .next_multiple_of(quant::$matrix::ROWS)
                                        .min(s.rows)
                                } else {
                                    s.rows
                                };
                                projection_views(
                                    pool,
                                    parallel,
                                    out,
                                    0..s.rows,
                                    chunk,
                                    |i, ys| {
                                        let rows = ys[0].len();
                                        matrix.dot_rows(
                                            groups,
                                            i * chunk,
                                            rows,
                                            |r, group, scores| {
                                                let dest = ys[group * TOKENS..].iter_mut();
                                                for (&value, y) in scores.iter().zip(dest) {
                                                    y[r] = update(y[r], value);
                                                }
                                            },
                                        )?;
                                        Ok(())
                                    },
                                )?;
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
                        };
                    }
                    resident_rows!(
                        q4,
                        KTokens::k_tokens(packed),
                        repacked!(self, s, get_q4k, Q4kRef, pool),
                        interleaved,
                        Q4kTokens,
                        Q4kMatrix
                    );
                    let q6 = self.q4_repack && grouped && s.kind == Kind::Q6K && self.panel_ok(s);
                    resident_rows!(
                        q6,
                        KTokens::k_tokens(packed),
                        repacked!(self, s, get_q6k, Q6kRef, pool),
                        interleaved6,
                        Q6kTokens,
                        Q6kMatrix
                    );
                    resident_rows!(
                        grouped && matches!(s.kind, Kind::Q8_0 | Kind::Q4_0),
                        KTokens::q8_tokens(packed),
                        placed_32!(self, s),
                        interleaved8,
                        Q8Tokens,
                        Ref32
                    );
                    // Choose once per matrix, outside the per-worker hot loop.
                    let q5_pair = batched
                        && packed.len() >= TOKENS
                        && s.kind == Kind::Q5_0
                        && quant::q5_pair_enabled();
                    let pair_rows = q5_pair
                        || (matches!(s.kind, Kind::Q4K | Kind::Q6K)
                            && if batched {
                                panel_budget.is_some() && quant::ArmTiles::current().gemm
                            } else {
                                quant::ArmTiles::current().decode
                            });
                    // Q8_0 rows run in groups of four, for prompts and decode.
                    let q8 = s.kind == Kind::Q8_0 && quant::q8_rows_enabled();
                    let panel_rows = if batched {
                        let rows = weight_panel_rows(panel_budget, s.stride, activations);
                        if q4 {
                            // The stack repack takes whole groups of four rows.
                            rows.next_multiple_of(4)
                        } else if q8 {
                            rows.max(4) & !3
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
                            if q4 || q8 {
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
                // One call, as for resident weights: rows are independent,
                // and each tile would cost a thread pool dispatch.
                return consume(0, &data[start * s.stride..(start + n) * s.stride]);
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

// Each activation layout has its own repacked kernels.
trait KTokens: Sized {
    fn k_tokens(_: &[Self]) -> Option<&[quant::PackedK]> {
        None
    }
    fn q8_tokens(_: &[Self]) -> Option<&[quant::Packed32]> {
        None
    }
}
impl KTokens for quant::PackedK {
    fn k_tokens(packed: &[Self]) -> Option<&[Self]> {
        Some(packed)
    }
}
impl KTokens for quant::Packed32 {
    fn q8_tokens(packed: &[Self]) -> Option<&[Self]> {
        Some(packed)
    }
}

// Opt in separately from the CPU kernel selection for A/B runs.
/// Bytes of `s` in the retained buffer, or None when they are not there.
/// Without released matrices the file offset is the buffer offset.
fn span_bytes<'a>(resident: &'a [u8], holes: &[(usize, usize)], s: Span) -> Option<&'a [u8]> {
    let len = s.rows.checked_mul(s.stride)?;
    let end = s.start.checked_add(len)?;
    if released(holes, s) {
        return None;
    }
    resident.get(s.start..end)
}

/// Bytes of a matrix that was repacked where it lies.
fn placed_bytes<'a>(resident: &'a [u8], holes: &[(usize, usize)], s: Span) -> Option<&'a [u8]> {
    let end = s.start.checked_add(s.rows.checked_mul(s.stride)?)?;
    let found = holes.contains(&(s.start, end));
    found.then(|| resident.get(s.start..end)).flatten()
}

/// Whether a released or repacked matrix lies inside `s`. Its original bytes
/// come from the file.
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
    let rows = count.div_ceil(threads * super::pool::PARTS);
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
        assert_eq!(projection_chunk(1025, 4, true, false), 12);
        assert_eq!(projection_chunk(1025, 4, true, true), 16);
        assert_eq!(projection_chunk(137, 4, true, true), 2);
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
        // The reference mode rejects repacked kernels by design.
        if quant::arm_reference() {
            return;
        }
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
            let full = r.resident_bytes();
            // Prefill builds the first matrix; ONCE decode also builds the second.
            let copies = if once { 2 * q4 } else { q4 };
            // Short prompt: no copies, originals stay, same bits.
            assert!(!r.admit_prefill(7, true));
            assert_eq!(run(&mut r, &mut pool), want);
            assert_eq!(r.panels.bytes(), 0);
            assert_eq!(r.resident_bytes(), full);
            // Generated tokens do not count toward the threshold.
            assert!(!r.admit_prefill(1, false));
            assert_eq!(r.prefilled, 7);
            // Reaching the threshold opens it; only then may originals go.
            assert!(r.admit_prefill(41, true));
            if once {
                r.release_q4k(&spans, &mut pool).unwrap();
                assert_eq!(r.resident_bytes(), full - 2 * q4_source);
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
        // The reference mode rejects repacked kernels by design.
        if quant::arm_reference() {
            return;
        }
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
        // The reference mode rejects repacked kernels by design.
        if quant::arm_reference() {
            return;
        }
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
        for tokens in [1, 2, 3, 5] {
            let want = run(&mut fresh(false, 0), &mut pool, tokens);
            // Budget for both Q4_K copies, then for one of them.
            for (budget, released) in [(2 * q4, 2 * q4_source), (q4, q4_source)] {
                let mut r = fresh(true, budget);
                let spans_before = r.resident_bytes();
                let freed = r.release_q4k(&spans, &mut pool).unwrap();
                assert_eq!(freed, released);
                assert_eq!(r.resident_bytes(), spans_before - freed);
                assert_eq!(r.panels.bytes(), released / q4_source * q4);
                let read = r.bytes;
                assert_eq!(run(&mut r, &mut pool, tokens), want);
                assert_eq!(r.bytes, read, "{tokens} tokens read released weights");
                // Releasing again is a no-op while the copies stand.
                assert_eq!(r.release_q4k(&spans, &mut pool).unwrap(), 0);
            }
        }
        // Losing the budget takes the retained buffer with the copies.
        let mut r = fresh(true, 2 * q4);
        r.release_q4k(&spans, &mut pool).unwrap();
        // A larger budget keeps the copies, which are the only ones left.
        r.panels.configure(3 * q4);
        r.sync_release();
        assert!(!r.resident.is_empty() && r.panels.bytes() == 2 * q4);
        r.panels.configure(0);
        r.sync_release();
        assert!(r.resident.is_empty());
        assert!(r.holes.is_empty());
    }

    #[test]
    fn a_model_too_large_for_two_copies_keeps_one_and_the_same_bits() {
        if quant::arm_reference() {
            return;
        }
        let (blocks, rows) = (3, 21);
        let cols = 256 * blocks;
        let mut data = Vec::new();
        let spans = [Kind::Q4K, Kind::Q6K, Kind::Q4K].map(|kind| {
            let width = if kind == Kind::Q4K { 144 } else { 210 };
            let start = data.len();
            for i in 0..rows * blocks {
                let mut block: Vec<u8> = (0..width)
                    .map(|j| (((i * width + j) as u32).wrapping_mul(2654435761) >> 24) as u8)
                    .collect();
                if kind == Kind::Q4K {
                    block[..4].copy_from_slice(&[(i % 251) as u8, 0x2c, i as u8, 0x21]);
                } else {
                    block[208..].copy_from_slice(&[0, 0x21]);
                }
                data.extend(block);
            }
            Span {
                start,
                rows,
                cols,
                stride: blocks * width,
                kind,
            }
        });
        let copies: usize = 2 * quant::Q4kMatrix::required(rows, spans[0].stride).unwrap()
            + quant::Q6kMatrix::required(rows, spans[1].stride).unwrap();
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
            out.iter()
                .flatten()
                .flatten()
                .map(|v| v.to_bits())
                .collect()
        };
        // Memory for both forms, for part of the copies, for none of them
        // beside the originals, and none to work with.
        let keep = 3 << 29;
        for (available, freed_all) in [
            (keep + copies as u64, false),
            (keep + copies as u64 / 2, true),
            (keep, true),
            (crate::resources::WEIGHT_HEADROOM, false),
        ] {
            for tokens in [1, 3, 5] {
                let mut r = Reader::new(std::io::Cursor::new(data.clone()), PAGE).unwrap();
                assert!(
                    r.retain_cancellable(data.len(), &AtomicBool::new(false))
                        .unwrap()
                );
                let want = run(&mut r, &mut pool, tokens);
                r.q4_repack = true;
                r.panels.configure_auto();
                r.panels.begin(Some(available), 0);
                r.repack_open = true;
                let full = r.resident_bytes();
                let freed = r.release_q4k(&spans, &mut pool).unwrap();
                assert_eq!(r.resident_bytes(), full - freed);
                assert_eq!(freed, if freed_all { data.len() } else { 0 });
                let read = r.bytes;
                assert_eq!(run(&mut r, &mut pool, tokens), want);
                assert_eq!(r.bytes, read, "released weights were read again");
                // Losing the only copy sends the next request to the file.
                r.panels.clear();
                r.sync_release();
                assert_eq!(r.resident.is_empty(), freed != 0);
                assert_eq!(run(&mut r, &mut pool, tokens), want);
            }
        }
    }

    /// Matrices repacked where they lie give the same bits as the original
    /// bytes, take no memory, and come back after the buffer was dropped. One
    /// whose rows do not fill a group stays as it is.
    #[test]
    fn repacked_in_place_keeps_bits_and_memory() {
        // The reference mode rejects repacked kernels by design.
        if quant::arm_reference() {
            return;
        }
        let blocks = 3;
        let mut data = Vec::new();
        let spans = [(Kind::Q4K, 24), (Kind::Q6K, 520), (Kind::Q4K, 21)].map(|(kind, rows)| {
            let width = if kind == Kind::Q4K { 144 } else { 210 };
            let start = data.len();
            for i in 0..rows * blocks {
                let mut block: Vec<u8> = (0..width)
                    .map(|j| (((i * width + j) as u32).wrapping_mul(2654435761) >> 24) as u8)
                    .collect();
                if kind == Kind::Q4K {
                    block[..4].copy_from_slice(&[(i % 251) as u8, 0x2c, i as u8, 0x21]);
                } else {
                    block[208..].copy_from_slice(&[0, 0x21]);
                }
                data.extend(block);
            }
            Span {
                start,
                rows,
                cols: 256 * blocks,
                stride: blocks * width,
                kind,
            }
        });
        let pool = |threads| {
            Pool::new(Parallelism {
                threads,
                multi_token_kernel: true,
                split_decode: true,
                ..Parallelism::from(CpuSettings::default())
            })
        };
        let run = |r: &mut Reader, pool: &mut Pool, tokens: usize| -> Vec<u32> {
            let inputs: Vec<Vec<f32>> = (0..tokens)
                .map(|t| {
                    (0..256 * blocks)
                        .map(|i| ((i * 31 + t * 17) % 97) as f32 / 13. - 3.)
                        .collect()
                })
                .collect();
            let mut out: [Vec<Vec<f32>>; 3] = std::array::from_fn(|_| vec![Vec::new(); tokens]);
            let [a, b, c] = &mut out;
            r.project_qkv(pool, spans, &inputs, [a, b, c]).unwrap();
            let batch = out.iter().flatten().flatten().map(|v| v.to_bits());
            let mut bits: Vec<u32> = batch.collect();
            for s in spans {
                r.project(s, &inputs[0], |_, v| bits.push(v.to_bits()))
                    .unwrap();
            }
            bits
        };
        let keep = |r: &mut Reader| {
            let cancel = AtomicBool::new(false);
            assert!(r.retain_cancellable(data.len(), &cancel).unwrap());
        };
        for (threads, tokens) in [(1, 1), (3, 1), (3, 2), (1, 5), (3, 5)] {
            let mut pool = pool(threads);
            let mut r = Reader::new(std::io::Cursor::new(data.clone()), PAGE).unwrap();
            keep(&mut r);
            let want = run(&mut r, &mut pool, tokens);
            let full = r.resident_bytes();
            r.place(&spans, &mut pool).unwrap();
            assert!(!r.placed, "repacking is off");
            r.q4_repack = true;
            r.panels.configure_auto();
            r.place(&spans, &mut pool).unwrap();
            assert!(r.placed && r.resident != data);
            assert_eq!(r.holes.len(), 2);
            assert_eq!(r.resident_bytes(), full);
            let held = spans.map(|s| r.held_rows(s).is_some());
            assert_eq!(held, [false, false, true]);
            // Neither a second call, nor the end of a long prompt, nor a
            // lost budget touches them.
            let read = r.bytes;
            r.place(&spans, &mut pool).unwrap();
            r.panels.begin(Some(u64::MAX), 0);
            assert_eq!(r.release_q4k(&spans, &mut pool).unwrap(), 0);
            assert_eq!(run(&mut r, &mut pool, tokens), want);
            r.panels.clear();
            r.sync_release();
            assert_eq!(run(&mut r, &mut pool, tokens), want);
            assert_eq!((r.panels.bytes(), r.bytes), (0, read));
            r.discard_resident();
            assert_eq!(run(&mut r, &mut pool, tokens), want);
            keep(&mut r);
            assert_eq!(run(&mut r, &mut pool, tokens), want);
            r.place(&spans, &mut pool).unwrap();
            assert!(r.placed);
            assert_eq!(run(&mut r, &mut pool, tokens), want);
        }
        // A scale that is not finite leaves the file's own bytes in use.
        let mut bad = data.clone();
        bad[spans[1].start + 209] = 0x7c;
        let mut r = Reader::new(std::io::Cursor::new(bad.clone()), PAGE).unwrap();
        let cancel = AtomicBool::new(false);
        assert!(r.retain_cancellable(bad.len(), &cancel).unwrap());
        r.q4_repack = true;
        r.panels.configure_auto();
        r.place(&spans, &mut pool(2)).unwrap();
        assert!(r.resident.is_empty() && !r.placed && !r.q4_repack);
        assert!(r.retain_cancellable(bad.len(), &cancel).unwrap());
        r.place(&spans, &mut pool(2)).unwrap();
        assert_eq!(r.resident, bad);
    }

    #[test]
    fn repacked_qkv_runs_as_one_job_and_keeps_bits() {
        if quant::arm_reference() {
            return;
        }
        let run = |r: &mut Reader, pool: &mut Pool, spans, x: &[Vec<f32>]| -> Vec<u32> {
            let mut out: [Vec<Vec<f32>>; 3] = std::array::from_fn(|_| vec![Vec::new()]);
            let [a, b, c] = &mut out;
            r.project_qkv(pool, spans, x, [a, b, c]).unwrap();
            out.iter()
                .flatten()
                .flatten()
                .map(|v| v.to_bits())
                .collect()
        };
        for kinds in [
            [Kind::Q8_0; 3],
            [Kind::Q4_0; 3],
            [Kind::Q4K, Kind::Q4K, Kind::Q6K],
        ] {
            let mut data: Vec<u8> = Vec::new();
            let mut spans = Vec::new();
            for (kind, rows) in kinds.into_iter().zip([1024, 512, 520]) {
                // Bytes and columns of a block, and where its scales lie.
                let (width, cols, scales): (usize, usize, &[usize]) = match kind {
                    Kind::Q8_0 => (34, 32, &[0]),
                    Kind::Q4_0 => (18, 32, &[0]),
                    Kind::Q4K => (144, 256, &[0, 2]),
                    _ => (210, 256, &[208]),
                };
                let (start, blocks) = (data.len(), 768 / cols);
                for i in 0..rows * blocks {
                    let mut block: Vec<u8> = (0..width)
                        .map(|j| (((i * width + j) as u32).wrapping_mul(2654435761) >> 24) as u8)
                        .collect();
                    for &at in scales {
                        block[at..at + 2].copy_from_slice(&[(i % 251) as u8, 0x21]);
                    }
                    data.extend(block);
                }
                spans.push(Span {
                    start,
                    rows,
                    cols: 768,
                    stride: blocks * width,
                    kind,
                });
            }
            let spans: [Span; 3] = spans.try_into().unwrap();
            let x = vec![(0..768).map(|i| (i * 31 % 97) as f32 / 13. - 3.).collect()];
            for threads in [1, 2, 5] {
                let mut pool = Pool::new(Parallelism {
                    threads,
                    split_decode: true,
                    multi_token_kernel: true,
                    ..Parallelism::from(CpuSettings::default())
                });
                let mut r = Reader::new(std::io::Cursor::new(data.clone()), PAGE).unwrap();
                r.timer.enabled = true;
                let cancel = AtomicBool::new(false);
                assert!(r.retain_cancellable(data.len(), &cancel).unwrap());
                let want = run(&mut r, &mut pool, spans, &x);
                r.q4_repack = true;
                r.panels.configure_auto();
                r.place(&spans, &mut pool).unwrap();
                assert_eq!(r.holes.len(), 3);
                let jobs = r.timer.phases.fused_qkv_calls;
                assert_eq!(run(&mut r, &mut pool, spans, &x), want);
                let merged = r.timer.phases.fused_qkv_calls - jobs;
                assert_eq!(merged, usize::from(threads > 1));
            }
        }
    }

    #[test]
    fn q8_and_q4_0_repacked_in_place_keep_bits() {
        if quant::arm_reference() {
            return;
        }
        repacked_32_keeps_bits::<34>(Kind::Q8_0);
        repacked_32_keeps_bits::<18>(Kind::Q4_0);
    }

    fn repacked_32_keeps_bits<const BLOCK: usize>(kind: Kind) {
        // The second matrix has a partial group, so it stays as in the file.
        let shape = |start, rows| Span {
            start,
            rows,
            cols: 96,
            stride: 3 * BLOCK,
            kind,
        };
        let first = shape(0, 4096);
        let second = shape(4096 * 3 * BLOCK, 13);
        let mut data: Vec<u8> = (0..(4096 + 13) * 3 * BLOCK as u32)
            .map(|i| i.wrapping_mul(2654435761).to_le_bytes()[3])
            .collect();
        for b in data.as_chunks_mut::<BLOCK>().0 {
            b[..2].copy_from_slice(&[0x53, 0x17]);
        }
        let x: Vec<Vec<f32>> = (0..7)
            .map(|t| {
                (0..96)
                    .map(|i| ((i * 31 + t * 17) % 97) as f32 / 13. - 3.)
                    .collect()
            })
            .collect();
        let run = |r: &mut Reader, pool: &mut Pool, tokens: usize| {
            let mut bits = Vec::new();
            for s in [first, second] {
                let mut y = vec![vec![1.; s.rows]; tokens];
                r.project_batch(pool, s, &x[..tokens], &mut y, |a, b| a + b)
                    .unwrap();
                bits.extend(y.iter().flatten().map(|v| v.to_bits()));
                r.project(s, &x[0], |_, v| bits.push(v.to_bits())).unwrap();
                r.rows(s, 9, 2, |_, row| {
                    bits.extend(row.iter().map(|v| v.to_bits()))
                })
                .unwrap();
            }
            bits
        };
        for threads in [1, 3] {
            let mut pool = Pool::new(Parallelism {
                threads,
                split_decode: true,
                multi_token_kernel: true,
                ..Parallelism::from(CpuSettings::default())
            });
            for tokens in 1..=7 {
                let mut r = Reader::new(std::io::Cursor::new(data.clone()), 65536).unwrap();
                assert!(
                    r.retain_cancellable(data.len(), &AtomicBool::new(false))
                        .unwrap()
                );
                let want = run(&mut r, &mut pool, tokens);
                r.q4_repack = true;
                r.panels.configure_auto();
                r.place(&[first, second], &mut pool).unwrap();
                assert!(r.placed && r.holes.len() == 1 && r.resident != data);
                assert_eq!(run(&mut r, &mut pool, tokens), want);
                if tokens == 1 {
                    r.timer.enabled = true;
                    let mut y = vec![vec![0.; first.rows]];
                    r.project_batch(&mut pool, first, &x[..1], &mut y, |_, value| value)
                        .unwrap();
                    let p = r.timer.phases;
                    assert_eq!(p.panel_calls, 1);
                    assert!(!p.pack.is_zero());
                    assert_eq!(
                        p.projection,
                        p.pack + p.repack + p.kernel[kind_index(first.kind)]
                    );
                }
            }
        }
    }

    #[test]
    fn resident_q6_repack_keeps_bits_under_budget_and_release() {
        // The reference mode rejects repacked kernels by design.
        if quant::arm_reference() {
            return;
        }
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
                let before = r.resident_bytes();
                let freed = r.release_q4k(&spans, &mut pool).unwrap();
                assert_eq!(freed, released);
                assert_eq!(r.resident_bytes(), before - freed);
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
        assert!(r.partial.configure(Some("8193"), true).is_err());
        r.partial.configure(None, true).unwrap();
        assert_eq!(r.partial.ceiling, 0);
        r.partial.configure(None, false).unwrap();
        assert_eq!(
            r.partial.ceiling as u64,
            super::super::loading::MAX_SIZE.min((isize::MAX as u64 >> 20) << 20)
        );
        r.partial.configure(Some("1"), false).unwrap();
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
        r.tiles(span, 0, span.rows, |_, _| Ok(())).unwrap();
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
        assert_eq!(hits, [(0, len)]);
        assert_eq!(r.held_rows(span), Some(&data[span.start..][..len]));
        assert_eq!(r.held_rows(second), None);
        r.raw(span, 50, 1, |_, b| {
            let at = span.start + 50 * span.stride;
            assert_eq!(b, &data[at..at + 34]);
            Ok(())
        })
        .unwrap();
        assert_eq!(r.bytes, 0);
        r.partial.pressure(None, true);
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
    fn pressure_releases_only_what_is_missing() {
        // Four small matrices: a shortfall of one byte must cost one of them.
        let span = |i: usize| Span {
            start: i * 3072 * 34,
            rows: 3072,
            cols: 32,
            stride: 34,
            kind: Kind::Q8_0,
        };
        let len = 3072 * 34;
        let data: Vec<u8> = (0..4 * len).map(|i| i as u8).collect();
        let mut r = Reader::new(std::io::Cursor::new(data), PAGE).unwrap();
        r.partial.configure(Some("1"), true).unwrap();
        let floor = crate::resources::WEIGHT_HEADROOM;
        r.partial.admit(floor + (1 << 20), 0, 0);
        for i in 0..4 {
            r.tiles(span(i), 0, 3072, |_, _| Ok(())).unwrap();
        }
        let held = |r: &Reader| (0..4).filter(|&i| r.held_rows(span(i)).is_some()).count();
        assert_eq!(held(&r), 4);
        // Enough memory: nothing moves.
        r.partial.pressure(Some(floor as usize), false);
        assert_eq!(held(&r), 4);
        // A request short by one byte gives up one matrix, not all of them,
        // and the freed room is not filled again in the same request.
        r.partial.admit(floor - 1, 0, 0);
        assert_eq!(held(&r), 3);
        assert!(r.held_rows(span(0)).is_some());
        r.tiles(span(3), 0, 3072, |_, _| Ok(())).unwrap();
        assert_eq!(held(&r), 3);
        // Admission with room restores it.
        r.partial.admit(floor + (1 << 20), 0, 0);
        r.tiles(span(3), 0, 3072, |_, _| Ok(())).unwrap();
        assert_eq!(held(&r), 4);
        // A large shortfall frees everything, and so does a missing reading.
        r.partial.pressure(Some(0), true);
        assert_eq!((held(&r), r.partial.bytes()), (0, 0));
        // The same request fills again, but only after a pause, and never
        // beside the full copy.
        let fill = |r: &mut Reader| r.tiles(span(0), 0, 3072, |_, _| Ok(())).unwrap();
        r.partial.pressure(Some(2 << 30), true);
        fill(&mut r);
        assert_eq!(held(&r), 0);
        r.partial.skip_wait();
        r.partial.pressure(Some(2 << 30), false);
        fill(&mut r);
        assert_eq!(held(&r), 0);
        r.partial.pressure(Some(2 << 30), true);
        fill(&mut r);
        assert_eq!(held(&r), 1);
        r.partial.admit(floor + (1 << 20), 0, 0);
        r.tiles(span(0), 0, 3072, |_, _| Ok(())).unwrap();
        r.partial.pressure(None, true);
        assert_eq!(r.partial.bytes(), 0);
    }
    #[test]
    fn corrupted_late_tile_is_never_published() {
        let mut data = vec![0u8; 3 * PAGE];
        let pages = data.chunks(PAGE).map(digest).collect();
        let len = data.len();
        data[2 * PAGE] = 1;
        let mut r = Reader::verified(std::io::Cursor::new(data), PAGE, len, pages).unwrap();
        r.partial.configure(Some("1"), true).unwrap();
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
    #[cfg(unix)]
    #[test]
    fn parallel_reload_verifies_bytes_cancellation_tamper_and_reset() {
        let path = std::env::temp_dir().join(format!(
            "ml2-parallel-reload-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        let len = (3 << 20) + (2 * PAGE) + 137;
        let data: Vec<u8> = (0..len).map(|i| (i * 29 + i / 257) as u8).collect();
        let pages: Vec<[u8; 32]> = data.chunks(PAGE).map(digest).collect();
        std::fs::write(&path, &data).unwrap();
        let file = std::fs::File::open(&path).unwrap();
        let mut reader = Reader::verified(file, PAGE, len, pages).unwrap();
        let cancel = AtomicBool::new(false);

        // Byte-for-byte match with multiple threads, resetting any prior placed state.
        reader.placed = true;
        reader.holes.push((0, PAGE));
        reader.begin_request().unwrap();
        assert!(reader.retain_cancellable_parallel(len, 4, &cancel).unwrap());
        assert_eq!(reader.resident, data);
        assert_eq!((reader.bytes, reader.reads), (len, 1));
        assert!(!reader.is_placed());
        assert!(reader.holes.is_empty());

        // Single-thread fallback after discard still matches byte-for-byte.
        reader.discard_resident();
        reader.begin_request().unwrap();
        assert!(reader.retain_cancellable_parallel(len, 1, &cancel).unwrap());
        assert_eq!(reader.resident, data);

        // Respects cancellation and leaves resident empty.
        reader.discard_resident();
        let cancelled = AtomicBool::new(true);
        reader.begin_request().unwrap();
        assert_eq!(
            reader
                .retain_cancellable_parallel(len, 4, &cancelled)
                .unwrap_err(),
            "cancelled"
        );
        assert!(reader.resident.is_empty());

        // Retrying after clearing cancel succeeds cleanly.
        cancelled.store(false, std::sync::atomic::Ordering::Relaxed);
        reader.begin_request().unwrap();
        assert!(
            reader
                .retain_cancellable_parallel(len, 4, &cancelled)
                .unwrap()
        );
        assert_eq!(reader.resident, data);

        // Tampered page digest is rejected and never published into resident.
        reader.discard_resident();
        let mut tampered = data;
        tampered[(2 << 20) + PAGE + 7] ^= 0x5a;
        std::fs::write(&path, &tampered).unwrap();
        reader.begin_request().unwrap();
        let err = reader
            .retain_cancellable_parallel(len, 4, &cancel)
            .unwrap_err();
        assert!(err.contains("changed"), "unexpected error: {err}");
        assert!(reader.resident.is_empty());

        let _ = std::fs::remove_file(&path);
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
            Kind::Q4_0 => (256, 8 * 18),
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
                Kind::Q4_0 => {
                    for b in row.as_chunks_mut::<18>().0 {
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
    fn q6_and_q8_head_argmax_and_project_batch_match_serial_bits() {
        assert_eq!(projection_chunk(151_936, 5, false, false), 1267);
        assert_eq!(projection_chunk(151_936, 5, true, false), 1268);
        for kind in [Kind::Q6K, Kind::Q8_0] {
            let (span, mut data) = split_span(kind);
            let x: Vec<f32> = (0..span.cols)
                .map(|i| ((i * 37 + 11) % 61) as f32 / 30. - 1.)
                .collect();
            let mut reader = Reader::new(std::io::Cursor::new(data.clone()), 1 << 20).unwrap();
            let mut expected = vec![0f32; span.rows];
            reader.project(span, &x, |i, v| expected[i] = v).unwrap();
            // Duplicate the winning row further down so ties must pick the lower index.
            let best_row = (0..span.rows)
                .max_by(|&a, &b| expected[a].total_cmp(&expected[b]))
                .unwrap();
            let row = data[best_row * span.stride..][..span.stride].to_vec();
            let tie_at = 11_500;
            data[tie_at * span.stride..][..span.stride].copy_from_slice(&row);
            expected[tie_at] = expected[best_row];
            let expected_best = (expected[best_row].to_bits(), best_row.min(tie_at));
            let expected_bits: Vec<u32> = expected.iter().map(|v| v.to_bits()).collect();
            let mut expected_hash = 0xcbf2_9ce4_8422_2325u64;
            for &bits in &expected_bits {
                expected_hash = (expected_hash ^ u64::from(bits)).wrapping_mul(0x100_0000_01b3);
            }

            let mut reader = Reader::new(std::io::Cursor::new(data.clone()), 1 << 20).unwrap();
            reader.resident = data;
            for (threads, split_decode, with_screen) in [
                (1, false, false),
                (1, true, false),
                (3, true, false),
                (5, true, false),
                (5, true, true),
            ] {
                let mut pool = Pool::new(Parallelism {
                    threads,
                    split_decode,
                    multi_token_kernel: true,
                    ..Parallelism::default()
                });
                reader.begin_request().unwrap();
                if with_screen {
                    reader.build_screen(&mut pool, span);
                    assert!(reader.screen_bytes() != 0);
                } else {
                    reader.drop_screen();
                }

                // project_batch bit-exact parity.
                let mut y = vec![vec![0f32; span.rows]];
                reader
                    .project_batch(&mut pool, span, std::slice::from_ref(&x), &mut y, |_, v| v)
                    .unwrap();
                let y_bits: Vec<u32> = y[0].iter().map(|v| v.to_bits()).collect();
                assert_eq!(y_bits, expected_bits, "{kind:?} t={threads} project_batch");

                // argmax: hash=None, capture=None (greedy, screened when built).
                let got = reader.argmax(&mut pool, span, &x, None).unwrap();
                assert_eq!(
                    (got.0.to_bits(), got.1),
                    expected_best,
                    "{kind:?} t={threads} screen={with_screen} greedy"
                );

                // argmax: hash=Some, capture=None (profiled).
                let mut hash = 0xcbf2_9ce4_8422_2325u64;
                let got = reader.argmax(&mut pool, span, &x, Some(&mut hash)).unwrap();
                assert_eq!(
                    (got.0.to_bits(), got.1),
                    expected_best,
                    "{kind:?} t={threads} hashed"
                );
                assert_eq!(hash, expected_hash, "{kind:?} t={threads} hash");

                // argmax: hash=None, capture=Some(empty) (direct capture path).
                let capture = Vec::with_capacity(span.rows);
                let ptr = capture.as_ptr();
                reader.capture = Some(capture);
                let got = reader.argmax(&mut pool, span, &x, None).unwrap();
                let captured = reader.capture.take().unwrap();
                assert_eq!((got.0.to_bits(), got.1), expected_best);
                if split_decode && threads > 1 {
                    assert_eq!(captured.as_ptr(), ptr);
                }
                assert_eq!(
                    captured.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                    expected_bits,
                    "{kind:?} t={threads} capture direct"
                );

                // argmax: hash=Some, capture=Some(empty).
                let mut hash = 0xcbf2_9ce4_8422_2325u64;
                reader.capture = Some(Vec::with_capacity(span.rows));
                let got = reader.argmax(&mut pool, span, &x, Some(&mut hash)).unwrap();
                let captured = reader.capture.take().unwrap();
                assert_eq!((got.0.to_bits(), got.1), expected_best);
                assert_eq!(hash, expected_hash);
                assert_eq!(
                    captured.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                    expected_bits,
                    "{kind:?} t={threads} capture+hash"
                );

                // argmax: hash=None, capture=Some(non-empty) (append path).
                reader.capture = Some(vec![-9.0]);
                let got = reader.argmax(&mut pool, span, &x, None).unwrap();
                let captured = reader.capture.take().unwrap();
                assert_eq!((got.0.to_bits(), got.1), expected_best);
                assert_eq!(captured[0].to_bits(), (-9.0f32).to_bits());
                assert_eq!(
                    captured[1..]
                        .iter()
                        .map(|v| v.to_bits())
                        .collect::<Vec<_>>(),
                    expected_bits,
                    "{kind:?} t={threads} capture append"
                );
            }
        }
    }
    #[test]
    #[cfg(target_pointer_width = "64")]
    fn verified_q8_read_keeps_a_file_offset_above_four_gib() {
        struct LastPage {
            seek: u64,
            page: Vec<u8>,
        }
        impl Seek for LastPage {
            fn seek(&mut self, pos: SeekFrom) -> std::io::Result<u64> {
                let SeekFrom::Start(at) = pos else {
                    unreachable!()
                };
                self.seek = at;
                Ok(at)
            }
        }
        impl Read for LastPage {
            fn read(&mut self, dst: &mut [u8]) -> std::io::Result<usize> {
                let mut src = self.page.as_slice();
                src.read(dst)
            }
        }
        let base = (4usize << 30) + PAGE;
        let mut page = vec![0; PAGE];
        page[64..64 + 34 * 8].fill(23);
        let mut pages = vec![[0; 32]; base / PAGE + 1];
        pages[base / PAGE] = digest(&page);
        let integrity = Integrity {
            size: base + PAGE,
            pages: std::sync::Arc::new(pages),
        };
        let mut stream = LastPage { seek: 0, page };
        let mut scratch = vec![0; PAGE];
        let mut data = [0; 34 * 8];
        integrity
            .read(&mut stream, base + 64, &mut data, &mut scratch)
            .unwrap();
        assert_eq!(stream.seek, base as u64);
        assert_eq!(data, [23; 34 * 8]);
    }

    /// The first pass must not change the winner, its score or the tie rule,
    /// for any thread count.
    #[test]
    fn a_screened_head_returns_the_winner_of_a_full_pass() {
        for kind in [Kind::Q6K, Kind::Q8_0] {
            screened_head_matches(kind);
        }
    }
    fn screened_head_matches(kind: Kind) {
        let (s, mut data) = split_span(kind);
        let pool = |threads| {
            Pool::new(Parallelism {
                threads,
                split_decode: true,
                multi_token_kernel: true,
                ..Parallelism::default()
            })
        };
        let inputs: Vec<Vec<f32>> = (0..12)
            .map(|t| {
                let mut x: Vec<f32> = (0..s.cols)
                    .map(|i| ((i * (31 + t) + i / 7) % 61) as f32 / 30. - 1.)
                    .collect();
                // Odd inputs point along a row, as after training.
                if t % 2 == 1 {
                    let row = 977 * t;
                    let mut w = vec![0.; s.cols];
                    quant::decode(s.kind, &data[row * s.stride..][..s.stride], &mut w).unwrap();
                    let peak = w.iter().fold(0f32, |a, b| a.max(b.abs()));
                    for (x, w) in x.iter_mut().zip(w) {
                        *x = *x * 0.2 + w / peak;
                    }
                }
                x
            })
            .collect();
        // A copy of one winner further down: the lower index must win.
        let row = data[977 * s.stride..][..s.stride].to_vec();
        data[11500 * s.stride..][..s.stride].copy_from_slice(&row);
        let mut reader = Reader::new(std::io::Cursor::new(data.clone()), 1 << 20).unwrap();
        reader.resident = data;
        let mut used = 0;
        for threads in [1, 3, 4] {
            let mut pool = pool(threads);
            reader.drop_screen();
            reader.build_screen(&mut pool, s);
            assert!(reader.screen_bytes() != 0);
            for x in &inputs {
                // The hash keeps this on the full pass.
                let want = reader.argmax(&mut pool, s, x, Some(&mut 0)).unwrap();
                if let Some(got) = reader.through_screen(&mut pool, s, x).unwrap() {
                    used += 1;
                    assert_eq!((got.0.to_bits(), got.1), (want.0.to_bits(), want.1));
                }
            }
        }
        // Inputs along a row separate it from the others.
        assert!(used >= 18, "{kind:?} {used}");
        reader.discard_resident();
        assert_eq!(reader.screen_bytes(), 0);
    }
    #[test]
    fn q6_head_scores_a_winner_outside_the_statistical_bound() {
        let span = Span {
            start: 0,
            stride: 210,
            cols: 256,
            rows: 4096,
            kind: Kind::Q6K,
        };
        let mut data = vec![0; span.rows * span.stride];
        for (row, pair) in [(0, [4, -4]), (1, [15, 0])] {
            let block = &mut data[row * span.stride..][..span.stride];
            for (tile, weight) in pair.into_iter().enumerate() {
                let code = (weight + 32) as u8;
                block[tile * 64..][..64].fill((code & 15) * 0x11);
                block[128 + tile * 32..][..32].fill((code >> 4) * 0x55);
            }
            block[192..208].fill(1);
            block[208..].copy_from_slice(&0x3c00u16.to_le_bytes());
        }
        let x: Vec<_> = (0..span.cols)
            .map(|i| if i < 128 { 1. } else { -1. })
            .collect();
        // The old screen estimated row 0 at 2048 and bounded row 1 at
        // 590.11, below row 0's true score of 1024. Row 1 scores 1920.
        data.copy_within(span.stride..2 * span.stride, 2 * span.stride);

        let mut reader = Reader::new(std::io::Cursor::new(Vec::new()), 1 << 20).unwrap();
        reader.resident = data;
        for threads in [1, 4] {
            let mut pool = Pool::new(Parallelism {
                threads,
                split_decode: true,
                multi_token_kernel: true,
                ..Parallelism::default()
            });
            for _ in 0..2 {
                assert_eq!(
                    reader.argmax(&mut pool, span, &x, None).unwrap(),
                    (1920., 1)
                );
            }
            // The proven bound keeps the row that the statistical one lost.
            reader.build_screen(&mut pool, span);
            assert_eq!(
                reader.through_screen(&mut pool, span, &x).unwrap(),
                Some((1920., 1))
            );
            assert_eq!(
                reader.argmax(&mut pool, span, &x, Some(&mut 0)).unwrap(),
                (1920., 1)
            );
        }
        let mut pool = Pool::new(Parallelism {
            threads: 4,
            split_decode: true,
            multi_token_kernel: true,
            ..Parallelism::default()
        });
        let xs = vec![x.clone(); 5];
        assert_eq!(
            reader.argmax_rows(&mut pool, span, &xs).unwrap(),
            vec![(1920., 1); xs.len()]
        );
    }

    #[test]
    fn single_token_row_split_matches_serial_bits() {
        for kind in [Kind::Q8_0, Kind::Q4_0, Kind::Q4K, Kind::Q6K] {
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
        for kind in [Kind::Q8_0, Kind::Q4_0, Kind::Q5_0, Kind::Q4K, Kind::Q6K] {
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
