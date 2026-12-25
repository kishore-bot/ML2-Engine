//! One GPU session that computes rows of a model beside the CPU.
use super::super::rows::{Place, Programs, command_space, launches, token};
use super::*;
use crate::device::{Activation, RowPart};
use crate::kernel::a8xx::rows::{block_len, block_words};
use std::time::{Duration, Instant};

const IO_COHERENT: u32 = 1 << 31;
const CACHED: u32 = 3 << 26;
/// Wait of a stuck job before the CPU takes over for good.
const PATIENCE: Duration = Duration::from_millis(500);
/// Different job sequences after which the model does not suit this.
const CHANGES: usize = 16;
const MAX_LAUNCHES: usize = 4096;
/// Failures after which the CPU keeps all rows. Android can stop a process in
/// the middle of a token, and KGSL then ends its GPU context.
const FAILURES: usize = 3;
/// Lowest of the KGSL priorities, so that the screen goes first.
const PRIORITY: u32 = 15 << 12;
/// Word of the `mark` page that the GPU writes.
const DONE: usize = 64;

#[repr(C)]
struct Import {
    address: u64,
    bytes: u64,
    flags: u64,
    kind: u32,
    id: u32,
}

#[repr(C)]
#[derive(Default)]
struct Info {
    gpu: u64,
    flags: u64,
    size: u64,
    mapped: u64,
    address: u64,
    id: u32,
}

#[repr(C)]
struct Constraint {
    kind: u32,
    context: u32,
    data: u64,
    size: u64,
}

#[repr(C)]
struct Property {
    kind: u32,
    value: u64,
    size: u64,
}

const _: () = {
    assert!(size_of::<Import>() == 32 && size_of::<Info>() == 48);
    assert!(size_of::<Constraint>() == 24 && size_of::<Property>() == 24);
};

struct Buffer {
    alloc: Allocation,
    map: Mapping,
}

impl Buffer {
    fn new(d: &Kgsl, flags: u32, bytes: usize) -> Result<Self> {
        let size = (bytes as u64).next_multiple_of(d.page);
        let alloc = d.allocate(flags, size)?;
        let map = alloc
            .offset(d.page, flags & !IO_COHERENT, size)
            .and_then(|offset| d.map(alloc, offset));
        match map {
            Ok(map) => Ok(Self { alloc, map }),
            Err(e) => {
                let _ = d.free(alloc.id);
                Err(e)
            }
        }
    }

    fn put(&self, first: usize, words: &[u32]) {
        assert!((first + words.len()) * 4 <= self.map.len);
        for (i, &w) in words.iter().enumerate() {
            // SAFETY: in bounds. The mapping is private to this session and
            // the GPU reads it only after the barrier in `go` or `submit`.
            unsafe { self.map.base.as_ptr().add(first + i).write_volatile(w) }
        }
    }

    fn get(&self, i: usize) -> u32 {
        assert!(i * 4 < self.map.len);
        // SAFETY: in bounds and aligned.
        unsafe { self.map.base.as_ptr().add(i).read_volatile() }
    }

    fn free(self, d: &Kgsl) {
        let _ = d.unmap(self.map);
        let _ = d.free(self.alloc.id);
    }
}

fn barrier() {
    // SAFETY: orders accesses to memory shared with the GPU.
    unsafe { std::arch::asm!("dsb sy", options(nostack, preserves_flags)) }
}

struct Ready {
    code: Buffer,
    table: Buffer,
    out: Buffer,
    command_bytes: u64,
}

pub(in crate::device) struct Rows {
    driver: Kgsl,
    context: u32,
    generation: Generation,
    /// Whether this was tested on this chip.
    pub tested: bool,
    /// The caller's weights in GPU memory: object, address, bytes.
    weights: (u32, u64, u64),
    mark: Option<Buffer>,
    /// The jobs of a token, in order. Learned from the first one.
    script: Vec<Vec<RowPart>>,
    learning: bool,
    ready: Option<Ready>,
    /// Job of the token that comes next.
    at: usize,
    /// Rows of the job that runs.
    running: Option<usize>,
    /// Last submission, while jobs of it may still wait.
    live: Option<u32>,
    changes: usize,
    /// The context has to be made again.
    broken: bool,
    failures: usize,
    dead: bool,
    probe: u32,
    log: Vec<(u64, u32, u32, u32)>,
    tokens: usize,
}

// SAFETY: the mappings and the file belong to this value alone, and KGSL calls
// may come from any thread of the process.
unsafe impl Send for Rows {}

impl Rows {
    /// The GPU only reads `weights`. KGSL holds their pages, so they stay valid
    /// for the GPU even if the caller frees them first.
    pub fn open(weights: &[u8]) -> Result<Self> {
        let driver = super::open()?;
        let identity = driver.identity();
        let tested = identity.matches_q8_rows();
        let (_, generation) = admit(identity)?;
        // Android tags heap pointers in the top byte. The kernel wants none.
        let start = weights.as_ptr() as u64 & ((1 << 56) - 1);
        if weights.is_empty() || !start.is_multiple_of(16) {
            return Err(error(Stage::Map, 0));
        }
        let base = start & !(driver.page - 1);
        let bytes = (start - base + weights.len() as u64).next_multiple_of(driver.page);
        let address = [base];
        let mut import = Import {
            address: address.as_ptr() as u64,
            bytes,
            flags: u64::from(READ_ONLY | CACHED | IO_COHERENT),
            kind: 2, // KGSL_USER_MEM_TYPE_ADDR
            id: 0,
        };
        request!(driver, Stage::Map, 0xc020_0948, import)?;
        let mut rows = Self {
            driver,
            context: 0,
            generation,
            tested,
            weights: (import.id, 0, weights.len() as u64),
            mark: None,
            script: Vec::new(),
            learning: false,
            ready: None,
            at: 0,
            running: None,
            live: None,
            changes: 0,
            broken: false,
            failures: 0,
            dead: false,
            probe: std::env::var("ML2_GPU_PROBE").map_or(0, |v| v.parse().unwrap_or(0)),
            log: Vec::new(),
            tokens: 0,
        };
        // From here on `drop` releases what exists.
        let mut info = Info {
            id: import.id,
            ..Info::default()
        };
        let driver = &rows.driver;
        request!(driver, Stage::Map, 0xc030_0947, info)?;
        let coherent = u64::from(IO_COHERENT);
        if info.gpu == 0 || info.size < bytes || info.flags & coherent == 0 {
            return Err(error(Stage::Map, 0));
        }
        rows.weights.1 = info.gpu + (start - base);
        rows.connect()?;
        rows.mark = Some(Buffer::new(&rows.driver, 0, 4096)?);
        Ok(rows)
    }

    fn connect(&mut self) -> Result<()> {
        const POWER: u32 = 0x800; // KGSL_CONTEXT_PWR_CONSTRAINT
        let driver = &self.driver;
        let mut context = [CONTEXT_FLAGS | POWER | PRIORITY, 0];
        request!(driver, Stage::Context, 0xc008_0913, context)?;
        self.context = context[1];
        // Full clock while this context has work. Without it the clock takes
        // 60 to 130 ms to rise, and falls in every pause.
        let level = [1u32];
        let constraint = Constraint {
            kind: 1,
            context: self.context,
            data: level.as_ptr() as u64,
            size: 4,
        };
        let mut property = Property {
            kind: 0x12,
            value: &raw const constraint as u64,
            size: size_of::<Constraint>() as u64,
        };
        // A kernel that refuses it is only slower.
        let _: Result<()> = request!(driver, Stage::Context, 0x4018_0932, property);
        Ok(())
    }

    fn fits(&self, p: &RowPart) -> bool {
        let cols = p.format.block_cols() as u32;
        let stride = u64::from(p.cols / cols) * p.format.block_bytes() as u64;
        p.cols > 0
            && p.cols.is_multiple_of(cols)
            && p.cols <= 1 << 16
            && p.rows > 0
            && p.rows.is_multiple_of(p.format.group_rows() as u32)
            && p.rows <= 1 << 18
            && p.offset.is_multiple_of(16)
            && stride * u64::from(p.rows) < 1 << 30
            && p.offset
                .checked_add(stride * u64::from(p.rows))
                .is_some_and(|end| end <= self.weights.2)
    }

    /// Let every waiting job pass, then wait until the GPU is done.
    fn drain(&mut self) {
        if let Some(last) = self.live.take() {
            if let Some(mark) = &self.mark {
                mark.put(0, &[u32::MAX]);
                barrier();
            }
            self.broken |= self.driver.wait(self.context, last, WAIT_MS).is_err();
        }
        self.at = 0;
        self.running = None;
    }

    fn forget(&mut self) {
        self.drain();
        self.script.clear();
        self.release();
    }

    fn release(&mut self) {
        if self.broken && self.context != 0 {
            // Without a context nothing of this session runs any more. If this
            // fails too, `free` leaves the memory to KGSL.
            let _ = self.driver.destroy(self.context);
            self.context = 0;
        }
        if let Some(r) = self.ready.take() {
            for b in [r.code, r.table, r.out] {
                b.free(&self.driver);
            }
        }
    }

    fn build(&mut self) -> Result<()> {
        let count = launches(&self.script);
        let space = command_space(count);
        let Some(mark) = &self.mark else {
            return Err(error(Stage::Allocate, 0));
        };
        let mut at = Place {
            weights: self.weights.1,
            code: 0,
            table: 0,
            out: 0,
            go: mark.alloc.gpu,
            done: mark.alloc.gpu + 4 * DONE as u64,
        };
        let programs = Programs::new(&self.script, self.generation);
        // Sizes do not depend on the addresses.
        let plan = token(&self.script, &programs, at);
        let d = &self.driver;
        let code = Buffer::new(d, READ_ONLY, space + programs.code.len())?;
        let table = Buffer::new(d, READ_ONLY, 4 * plan.table.len());
        let out = Buffer::new(d, CACHED | IO_COHERENT, 4 * plan.out_words);
        let (table, out) = match (table, out) {
            (Ok(t), Ok(o)) => (t, o),
            (t, o) => {
                let failed = t.as_ref().err().or(o.as_ref().err()).map(|e| e.errno);
                code.free(d);
                for b in [t, o].into_iter().flatten() {
                    b.free(d);
                }
                return Err(error(Stage::Allocate, failed.unwrap_or(0)));
            }
        };
        (at.code, at.table, at.out) = (code.alloc.gpu, table.alloc.gpu, out.alloc.gpu);
        let plan = token(&self.script, &programs, at);
        assert!(plan.commands.len() * 4 <= space);
        code.put(0, &plan.commands);
        let programs: Vec<u32> = programs
            .code
            .as_chunks::<4>()
            .0
            .iter()
            .map(|&b| u32::from_le_bytes(b))
            .collect();
        code.put(space / 4, &programs);
        table.put(0, &plan.table);
        self.ready = Some(Ready {
            code,
            table,
            out,
            command_bytes: plan.commands.len() as u64 * 4,
        });
        Ok(())
    }

    /// A token begins. The first one only teaches the order of its jobs.
    pub fn start(&mut self) {
        self.end();
        if self.broken && !self.dead {
            self.release();
            self.failures += 1;
            self.broken = false;
            let allowed = if self.tested { FAILURES } else { 0 };
            self.dead = self.failures > allowed || self.connect().is_err();
        }
        if !self.dead && self.ready.is_none() {
            self.learning = self.script.is_empty();
            self.dead = !self.learning && self.build().is_err();
        }
    }

    /// The token is over, complete or not. No job stays behind on the GPU.
    /// True if it computed its part of every job.
    pub fn end(&mut self) -> bool {
        if self.probe > 0 && !self.log.is_empty() {
            self.tokens += 1;
            if self.tokens.is_multiple_of(20) {
                let sum = |f: fn(&(u64, u32, u32, u32)) -> u64| self.log.iter().map(f).sum::<u64>();
                eprintln!(
                    "probe jobs={} bytes={} begin_ns={} gpu_ns={} wait_ns={}",
                    self.log.len(),
                    sum(|v| v.0),
                    sum(|v| u64::from(v.1)),
                    sum(|v| u64::from(v.2)),
                    sum(|v| u64::from(v.3))
                );
                if self.tokens == 40 {
                    eprintln!("probe_jobs {:?}", self.log);
                }
            }
            self.log.clear();
        }
        self.learning = false;
        let whole = self.ready.is_some() && self.at == self.script.len();
        if self.at != 0 && !whole {
            self.drain();
        }
        self.at = 0;
        whole
    }

    /// Start a job. False if the caller has to compute all of it.
    pub fn begin<'a>(
        &mut self,
        parts: &[RowPart],
        x: impl ExactSizeIterator<Item = Activation<'a>>,
    ) -> bool {
        let Some(&RowPart { format, cols, .. }) = parts.first() else {
            return false;
        };
        let alike = |p: &RowPart| self.fits(p) && p.cols == cols && p.format.shares_input(format);
        if self.dead
            || self.broken
            || !parts.iter().all(alike)
            || x.len() != cols as usize / format.block_cols()
        {
            return false;
        }
        if self.learning {
            self.script.push(parts.to_vec());
            self.dead = launches(&self.script) > MAX_LAUNCHES;
            return false;
        }
        if self.ready.is_some() && self.script.get(self.at).is_none_or(|s| s != parts) {
            // Another kind of token. The next one teaches the order again.
            self.changes += 1;
            self.dead = self.changes > CHANGES;
            self.forget();
            return false;
        }
        let (Some(ready), Some(mark)) = (&self.ready, &self.mark) else {
            return false;
        };
        let began = Instant::now();
        if self.at == 0 {
            // Every job of the last token has finished.
            mark.put(0, &[0]);
            mark.put(DONE, &[0]);
            let (code, out) = (ready.code.alloc, ready.out.alloc);
            match self
                .driver
                .submit(self.context, code, out, ready.command_bytes)
            {
                Ok(last) => self.live = Some(last),
                Err(_) => {
                    self.broken = true;
                    return false;
                }
            }
        }
        let mut words = Vec::with_capacity(x.len() * block_len(format));
        for block in x {
            block_words(format, block, &mut words);
        }
        ready.table.put(0, &words);
        barrier();
        mark.put(0, &[self.at as u32 + 1]);
        barrier();
        if self.probe > 0 {
            let bytes = parts.iter().map(|p| {
                let blocks = p.cols as usize / p.format.block_cols();
                (p.rows as usize * blocks * p.format.block_bytes()) as u64
            });
            let begin = began.elapsed().as_nanos() as u32;
            let gone = Instant::now();
            while self.probe == 1 && mark.get(DONE) <= self.at as u32 && gone.elapsed() < PATIENCE {
                std::hint::spin_loop();
            }
            let gpu = gone.elapsed().as_nanos() as u32;
            self.log.push((bytes.sum(), begin, gpu, 0));
        }
        self.running = Some(parts.iter().map(|p| p.rows as usize).sum());
        true
    }

    /// Scores of the job that `begin` started, part after part. None if the
    /// GPU failed. It then rests for the rest of the token.
    pub fn finish(&mut self) -> Option<&[f32]> {
        let rows = self.running.take()?;
        let number = self.at as u32 + 1;
        let started = Instant::now();
        while self.mark.as_ref()?.get(DONE) < number {
            // Look again: this process may have been stopped for that long.
            if started.elapsed() > PATIENCE && self.mark.as_ref()?.get(DONE) < number {
                self.broken = true;
                self.drain();
                return None;
            }
            std::hint::spin_loop();
        }
        barrier();
        if let Some(l) = self.log.last_mut() {
            l.3 = started.elapsed().as_nanos() as u32;
        }
        self.at += 1;
        Some(self.scores(rows))
    }

    /// The first `rows` scores of the last finished job.
    pub fn scores(&self, rows: usize) -> &[f32] {
        let Some(ready) = self.ready.as_ref().filter(|_| self.running.is_none()) else {
            return &[];
        };
        let out = &ready.out;
        assert!(rows * 4 <= out.map.len);
        // SAFETY: in bounds, any bits are a valid f32, and the GPU writes the
        // buffer again only after the next `begin`, which needs `&mut self`.
        unsafe { std::slice::from_raw_parts(out.map.base.as_ptr().cast(), rows) }
    }

    /// Stop using the GPU, for example after a wrong result.
    pub fn stop(&mut self) {
        self.dead = true;
        self.drain();
    }
}

impl Drop for Rows {
    fn drop(&mut self) {
        self.forget();
        if self.context != 0 {
            let _ = self.driver.destroy(self.context);
        }
        if let Some(mark) = self.mark.take() {
            mark.free(&self.driver);
        }
        let _ = self.driver.free(self.weights.0);
    }
}
