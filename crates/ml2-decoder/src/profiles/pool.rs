//! Persistent workers with an active subset. Dynamic claims are the
//! default. Static ranges are available only for independent math chunks.
//! The calling thread works too. It is pinned by default on Android arm64 (`ML2_PIN_EACH=0` disables), or with `ML2_PIN_EACH=1`, and
//! only while a job or graph guard is live.
//!
//! `ML2_SPIN_MS=<n>` (at most 50) keeps idle workers and the joining caller
//! spinning for that long before they park, only inside a graph guard and only
//! when every thread can have a core. Android arm64 defaults to 2, which
//! decodes 6% faster on SM7635. 0 parks at once, the default elsewhere.

use ml_tensor::{affinity, cpu_settings::CpuSettings, dispatch, topology};
use std::{
    panic::{AssertUnwindSafe, catch_unwind},
    sync::{
        Arc, Condvar, Mutex, MutexGuard, PoisonError,
        atomic::{AtomicBool, AtomicUsize, Ordering},
    },
    thread::JoinHandle,
    time::{Duration, Instant},
};

/// How kernels run and spread across cores. It never changes any output bit.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Parallelism {
    /// Threads per parallel step, calling thread included. 1 is serial.
    pub threads: usize,
    /// Restrict the workers to the fast cluster, within the allowed CPU set.
    pub pin_fast: bool,
    /// Attention runs in parallel once queries times cached positions reaches this.
    pub attention_min: usize,
    /// Also split the weight rows of single-token projections and the output
    /// head. Off by default.
    pub split_decode: bool,
    /// Hand each weight row all its tokens at once. ARM64 has a kernel for
    /// this with Q4_K and Q6_K. Off by default.
    pub multi_token_kernel: bool,
}

impl Default for Parallelism {
    /// The fixed [`CpuSettings`] defaults. No environment variable is read.
    fn default() -> Self {
        Self::from(CpuSettings::default())
    }
}

type Task<'a> = dyn Fn(usize) -> Result<(), String> + Sync + 'a;

// Isolate writes to the hot counter from read-mostly task descriptors.
#[repr(align(128))]
#[derive(Default)]
struct Counter(AtomicUsize);

struct Job<'a> {
    task: &'a Task<'a>,
    count: usize,
    next: Counter,
    error: Mutex<Option<String>>,
    samples: Option<&'a [Mutex<WorkerSample>]>,
    // Zero means dynamic. Otherwise each participant owns one fixed range.
    partitions: usize,
    issued: Option<Instant>,
    head: bool,
}

#[derive(Default)]
struct WorkerSample {
    claims: usize,
    elapsed: Duration,
    entries: usize,
    max_wait: Duration,
    kernels: dispatch::KernelProfile,
}

impl Job<'_> {
    fn work_on_peer(&self, slot: usize) {
        let Some(samples) = self.samples else {
            self.work(slot + 1);
            return;
        };
        let start = Instant::now();
        let run = || self.work(slot + 1);
        let (claims, kernels) = dispatch::profile(|| {
            if self.head {
                dispatch::with_head(run)
            } else {
                run()
            }
        });
        let elapsed = start.elapsed();
        // One slot per peer. No mutex is shared between workers in the hot loop.
        let mut sample = lock(&samples[slot]);
        sample.entries += 1;
        if let Some(issued) = self.issued {
            sample.max_wait = sample.max_wait.max(start.duration_since(issued));
        }
        if claims != 0 {
            sample.claims += claims;
            sample.elapsed += elapsed;
            sample.kernels.merge(&kernels);
        }
    }

    // Panics become errors here, so neither a worker nor the caller can unwind
    // past the join.
    fn work(&self, rank: usize) -> usize {
        let mut claims = 0;
        let mut range = partition(self.count, self.partitions, rank);
        loop {
            let i = if self.partitions == 0 {
                let i = self.next.0.fetch_add(1, Ordering::Relaxed);
                if i >= self.count {
                    return claims;
                }
                i
            } else {
                if self.next.0.load(Ordering::Relaxed) == self.count {
                    return claims;
                }
                let Some(i) = range.next() else { return claims };
                i
            };
            let result = catch_unwind(AssertUnwindSafe(|| (self.task)(i))).unwrap_or_else(|p| {
                // Dropping a payload can panic too, which must not end a worker.
                if let Err(second) = catch_unwind(AssertUnwindSafe(|| drop(p))) {
                    std::mem::forget(second);
                }
                Err("prefill worker panicked".into())
            });
            if let Err(error) = result {
                lock(&self.error).get_or_insert(error);
                // Stop further claims. Tasks already running finish normally.
                self.next.0.store(self.count, Ordering::Relaxed);
                return claims;
            }
            claims += 1;
        }
    }
}

fn partition(count: usize, width: usize, rank: usize) -> std::ops::Range<usize> {
    if rank >= width {
        return 0..0;
    }
    let (base, extra) = (count / width, count % width);
    let start = rank * base + rank.min(extra);
    start..start + base + usize::from(rank < extra)
}

#[derive(Clone, Copy)]
struct JobRef(*const Job<'static>);
// SAFETY: a Job only holds Sync data, and `run` keeps it alive while shared.
unsafe impl Send for JobRef {}

#[derive(Default)]
struct State {
    job: Option<JobRef>,
    epoch: usize,
    active: usize,
    parked: usize,
    enabled: usize,
    // Static participants which have yet to acquire the published job.
    pending: usize,
    participants: usize,
    wakeups: usize,
    joining: bool,
    shutdown: bool,
}

#[derive(Default)]
struct Shared {
    state: Mutex<State>,
    published: Counter,
    drained: Counter,
    join_spin: usize,
    graph_spin: usize,
    graphs: Counter,
    // ML2_SPIN_MS. Zero leaves every wait as it is without it.
    spin_window: Duration,
    // Sampled at construction. More threads than this park instead.
    cores: usize,
    // Set while a guard holds the calling thread on its own core.
    caller_held: AtomicBool,
    wake: Condvar,
    standby: Condvar,
    idle: Condvar,
}

impl Shared {
    fn spin(&self) -> usize {
        if self.graph_spin != 0 && self.graphs.0.load(Ordering::Relaxed) != 0 {
            self.graph_spin
        } else {
            self.join_spin
        }
    }

    // Read `enabled` under the lock. A spinner must never take a core which
    // another thread of this pool needs.
    fn may_spin(&self, state: &State) -> bool {
        !self.spin_window.is_zero()
            && self.graphs.0.load(Ordering::Relaxed) != 0
            && state.enabled < self.cores
    }

    // Poll a hint, without the lock, until it fires, the last graph ends or the
    // deadline passes. Yield between batches so other runnable threads get in.
    fn spin_until(&self, deadline: Instant, ready: impl Fn() -> bool) {
        loop {
            for _ in 0..64 {
                if ready() || self.graphs.0.load(Ordering::Relaxed) == 0 {
                    return;
                }
                std::hint::spin_loop();
            }
            if Instant::now() >= deadline {
                return;
            }
            std::thread::yield_now();
        }
    }
}

/// This guard only controls scheduling: the spin hints and the caller's core.
/// It owns no borrowed job data. Every job still retires before its caller can
/// reuse the output buffers.
#[must_use]
pub(super) struct Graph {
    spin: Option<Arc<Shared>>,
    _caller: Option<CallerPin>,
}

impl Drop for Graph {
    fn drop(&mut self) {
        if let Some(shared) = &self.spin {
            shared.graphs.0.fetch_sub(1, Ordering::Relaxed);
        }
    }
}

// The outermost guard owns the caller's mask. Nested scopes leave it alone,
// also after a refused pin, so one graph does not retry it on every job.
struct CallerPin {
    shared: Arc<Shared>,
    _restore: Option<affinity::Restore>,
}

impl Drop for CallerPin {
    fn drop(&mut self) {
        self.shared.caller_held.store(false, Ordering::Relaxed);
    }
}

// No user code runs under these locks, so a poisoned value is still consistent.
fn lock<T>(mutex: &Mutex<T>) -> MutexGuard<'_, T> {
    mutex.lock().unwrap_or_else(PoisonError::into_inner)
}

fn spin_budget(value: Option<&str>) -> usize {
    value
        .and_then(|v| v.parse::<usize>().ok())
        .unwrap_or(0)
        .min(4096)
}

const SPIN_MS_DEFAULT: u64 = if cfg!(all(target_os = "android", target_arch = "aarch64")) {
    2
} else {
    0
};

// ML2_SPIN_MS, in milliseconds.
fn spin_window(value: Option<&str>) -> Duration {
    let ms = value.map_or(SPIN_MS_DEFAULT, |v| v.parse::<u64>().unwrap_or(0));
    Duration::from_millis(ms.min(50))
}

fn worker(shared: &Shared, slot: usize) {
    let mut seen = 0;
    // The publication this worker is idle behind, and since when.
    let mut idle: Option<(usize, Instant)> = None;
    let mut state = lock(&shared.state);
    while !state.shutdown {
        if slot >= state.enabled {
            state = shared
                .standby
                .wait(state)
                .unwrap_or_else(PoisonError::into_inner);
            continue;
        }
        match state.job {
            Some(job) if state.epoch != seen && slot < state.participants => {
                seen = state.epoch;
                idle = None;
                state.active += 1;
                if state.pending != 0 {
                    state.pending -= 1;
                    if state.pending == 0 && state.joining {
                        shared.idle.notify_one();
                    }
                }
                drop(state);
                // SAFETY: `active` was raised under the lock while the job was
                // published. `run` does not return before it falls to zero.
                unsafe { &*job.0 }.work_on_peer(slot);
                state = lock(&shared.state);
                state.active -= 1;
                if state.active == 0 && state.job.is_none() {
                    shared.drained.0.store(seen, Ordering::Relaxed);
                    // A caller polling drained has not gone to sleep yet.
                    if state.joining {
                        shared.idle.notify_one();
                    }
                }
                // One finite spin window per completed job. Never hold the
                // publication lock while waiting. Only the mutex grants access
                // to a job, so a stale hint merely ends the spin late.
                let spin = shared.spin();
                if spin != 0 {
                    drop(state);
                    for _ in 0..spin {
                        if shared.published.0.load(Ordering::Relaxed) != seen {
                            break;
                        }
                        std::hint::spin_loop();
                    }
                    state = lock(&shared.state);
                }
            }
            _ => {
                if shared.may_spin(&state) {
                    // Not `seen`: a worker left out of this job is behind it.
                    let epoch = state.epoch;
                    let since = match idle {
                        Some((at, since)) if at == epoch => since,
                        _ => Instant::now(),
                    };
                    idle = Some((epoch, since));
                    if since.elapsed() < shared.spin_window {
                        drop(state);
                        shared.spin_until(since + shared.spin_window, || {
                            shared.published.0.load(Ordering::Relaxed) != epoch
                        });
                        // Match again: only the locked state decides to park.
                        state = lock(&shared.state);
                        continue;
                    }
                }
                // Count sleepers under the same lock used to publish jobs.
                // A worker outside this count must check the epoch again
                // before parking, even if it exhausted its spin budget.
                state.parked += 1;
                state = shared
                    .wake
                    .wait(state)
                    .unwrap_or_else(PoisonError::into_inner);
                state.parked -= 1;
                state.wakeups = state.wakeups.saturating_add(1);
            }
        }
    }
}

// Withdraw the job, then wait only for workers that actually picked it up. A
// worker that has not woken yet cannot delay the join.
struct Retire<'a>(&'a Shared);
impl Drop for Retire<'_> {
    fn drop(&mut self) {
        let mut state = lock(&self.0.state);
        // Dynamic participants may miss a job. A static participant owns
        // disjoint output that nobody else can claim, so keep the job live
        // until each designated slot has raised active under this lock.
        while state.pending != 0 {
            state.joining = true;
            state = self
                .0
                .idle
                .wait(state)
                .unwrap_or_else(PoisonError::into_inner);
            state.joining = false;
        }
        state.job = None;
        // The generation is withdrawn. No late worker can start it. The
        // counter is only a hint to reacquire the lock, never proof of safety.
        let spin = self.0.spin();
        if state.active != 0 && spin != 0 {
            let epoch = state.epoch;
            drop(state);
            for _ in 0..spin {
                if self.0.drained.0.load(Ordering::Relaxed) == epoch {
                    break;
                }
                std::hint::spin_loop();
            }
            state = lock(&self.0.state);
        }
        if state.active != 0 && self.0.may_spin(&state) {
            let epoch = state.epoch;
            drop(state);
            self.0.spin_until(Instant::now() + self.0.spin_window, || {
                self.0.drained.0.load(Ordering::Relaxed) == epoch
            });
            state = lock(&self.0.state);
        }
        while state.active != 0 {
            state.joining = true;
            state = self
                .0
                .idle
                .wait(state)
                .unwrap_or_else(PoisonError::into_inner);
            state.joining = false;
        }
    }
}

/// Exclusive borrow of a slice for one synchronous job. Only the claimed
/// range is ever reborrowed, never the whole slice while workers are active.
struct Chunks<'a, T> {
    ptr: *mut T,
    len: usize,
    chunk: usize,
    borrow: std::marker::PhantomData<&'a mut [T]>,
}

// SAFETY: the pointer is private. Access requires the unique-claim contract
// below. Sending an exclusive range to a worker only requires T: Send.
unsafe impl<T: Send> Sync for Chunks<'_, T> {}

impl<'a, T> Chunks<'a, T> {
    fn new(items: &'a mut [T], chunk: usize) -> Self {
        Self {
            len: items.len(),
            ptr: items.as_mut_ptr(),
            chunk,
            borrow: std::marker::PhantomData,
        }
    }

    // Returning a raw slice does not borrow anything. The dispatcher must
    // establish unique ownership before dereferencing a claimed range.
    fn range(&self, i: usize) -> Result<*mut [T], String> {
        let start = i
            .checked_mul(self.chunk)
            .filter(|&n| n < self.len)
            .ok_or("invalid chunk index")?;
        let n = self.chunk.min(self.len - start);
        Ok(std::ptr::slice_from_raw_parts_mut(
            self.ptr.wrapping_add(start),
            n,
        ))
    }
}

// Batch only enough work to leave at least two claims per worker.
// Small jobs and the default mode retain the original claim granularity.
fn claim_width(count: usize, threads: usize, requested: usize) -> usize {
    requested.min((count / (2 * threads)).max(1))
}
/// Parts per thread a matrix is split into. Cores of different speed, whose
/// clocks change while they work, finish closer together with small parts.
pub(super) const PARTS: usize = 24;
pub(super) struct Pool {
    claim_batch: usize,
    fixed: bool,
    placement: &'static str,
    fallback: Option<&'static str>,
    peers: Vec<(i32, bool)>,
    // The caller's own core, with ML2_PIN_EACH and enough fast cores.
    caller: Option<u32>,
    pub(super) timing: Option<super::phases::WorkerTimes>,
    samples: Vec<Mutex<WorkerSample>>,
    prior_dispatch: dispatch::KernelProfile,
    shared: Arc<Shared>,
    workers: Vec<JoinHandle<()>>,
    pub(super) config: Parallelism,
    pub(super) cache_sizing: bool,
    pub(super) l1_bytes: Option<usize>,
    pub(super) panel_budget: Option<usize>,
}

// The working-set target includes packed inputs and weights. Keep a software
// budget or a benchmark override separate from measured hardware capacity.
fn panel_budget(l1: Option<usize>, requested_kib: Option<&str>) -> (&'static str, usize) {
    let requested = requested_kib
        .and_then(|v| v.parse::<usize>().ok())
        .filter(|kib| (4..=512).contains(kib));
    if let Some(kib) = requested {
        ("override", kib * 1024)
    } else if let Some(capacity) = l1 {
        ("hardware", capacity - capacity / 4)
    } else {
        ("portable", 16 * 1024)
    }
}

#[test]
fn software_budget_never_impersonates_hardware() {
    assert_eq!(panel_budget(None, None), ("portable", 16384));
    assert_eq!(panel_budget(Some(32768), None), ("hardware", 24576));
    assert_eq!(panel_budget(Some(32768), Some("8")), ("override", 8192));
    assert_eq!(panel_budget(None, Some("512")), ("override", 524288));
    for invalid in ["0", "3", "513", "-8", "64K"] {
        assert_eq!(panel_budget(None, Some(invalid)), ("portable", 16384));
    }
}

/// One fast core per thread is on by default only on Android arm64 (phone:
/// first token 5.8 s to 4.4 s, 6 of 6 rounds). `ML2_PIN_EACH=1` forces it on
/// elsewhere and `ML2_PIN_EACH=0` turns it off. Without enough allowed fast
/// cores the pool falls back to its earlier placement.
const PIN_EACH_DEFAULT: bool = cfg!(all(target_os = "android", target_arch = "aarch64"));

fn pin_each_enabled(env: Option<&str>, default: bool) -> bool {
    match env {
        Some("0") => false,
        Some("1") => true,
        _ => default,
    }
}

#[test]
fn pin_each_environment_switch() {
    assert!(!pin_each_enabled(Some("0"), true));
    assert!(pin_each_enabled(Some("1"), false));
    assert!(pin_each_enabled(None, true));
    assert!(!pin_each_enabled(None, false));
    assert!(pin_each_enabled(Some("x"), true));
}

impl Pool {
    /// A worker that cannot be started or pinned only costs speed.
    pub(super) fn new(config: Parallelism) -> Self {
        Self::with_options(
            config,
            spin_budget(std::env::var("ML2_SPIN").ok().as_deref()),
            spin_budget(std::env::var("ML2_GRAPH_SPIN").ok().as_deref()),
            pin_each_enabled(
                std::env::var("ML2_PIN_EACH").ok().as_deref(),
                PIN_EACH_DEFAULT,
            ),
            spin_window(std::env::var("ML2_SPIN_MS").ok().as_deref()),
            None,
        )
    }

    /// Keep workers ready across adjacent projections in this forward pass.
    /// No extra allocation. A worker that has seen no new
    /// work after one bounded window always returns to the condition variable.
    /// Dropping the last guard ends every `ML2_SPIN_MS` window.
    pub(super) fn graph(&self) -> Option<Graph> {
        if self.threads() == 1 {
            return None;
        }
        let caller = self.pin_caller();
        let spins = self.shared.graph_spin != 0 || !self.shared.spin_window.is_zero();
        let spin = spins.then(|| {
            self.shared.graphs.0.fetch_add(1, Ordering::Relaxed);
            self.shared.clone()
        });
        (spin.is_some() || caller.is_some()).then_some(Graph {
            spin,
            _caller: caller,
        })
    }

    // Skipped silently if the caller's current mask no longer allows its core.
    fn pin_caller(&self) -> Option<CallerPin> {
        let core = self.caller?;
        if self.shared.caller_held.load(Ordering::Relaxed) {
            return None;
        }
        let restore = affinity::pin_scoped(core).ok();
        self.shared.caller_held.store(true, Ordering::Relaxed);
        Some(CallerPin {
            shared: self.shared.clone(),
            _restore: restore,
        })
    }

    #[cfg(test)]
    fn with_budgets(config: Parallelism, spin: usize, graph_spin: usize) -> Self {
        Self::with_options(config, spin, graph_spin, false, Duration::ZERO, None)
    }

    fn with_options(
        config: Parallelism,
        spin: usize,
        graph_spin: usize,
        pin_each: bool,
        spin_window: Duration,
        // Tests replace the sampled count.
        cores: Option<usize>,
    ) -> Self {
        let requested = match std::env::var("ML2_PLACEMENT").as_deref() {
            Ok("fast") => "fast",
            Ok("pinned") => "pinned",
            Err(_)
                if config.pin_fast && std::env::var("ML2_OS_PLACEMENT").as_deref() != Ok("1") =>
            {
                if ml_tensor::snapdragon::detected()
                    && std::env::var("ML2_PIN_WORKERS").as_deref() == Ok("1")
                {
                    "pinned"
                } else {
                    "fast"
                }
            }
            _ => "os",
        };
        let (eligible, clocks) = if requested != "os" {
            let eligible = affinity::eligible_cpus();
            let clocks = topology::max_khz(&eligible);
            (eligible, clocks)
        } else {
            Default::default()
        };
        let fast = Arc::new(topology::pinnable_fast_cpus(&eligible, &clocks));
        let order = if requested == "pinned" && !fast.is_empty() {
            ml_tensor::snapdragon::worker_order(
                &eligible,
                &clocks,
                config.threads.saturating_sub(1),
            )
        } else {
            Vec::new()
        };
        // Takes the place of the requested placement only when every thread
        // can have a fast core to itself.
        let each = (pin_each && requested != "os")
            .then(|| topology::distinct_fast_cpus(&eligible, &clocks, config.threads.clamp(1, 64)))
            .flatten();
        let (caller, order, requested) = match each {
            Some((caller, workers)) => (Some(caller), workers, "each"),
            None => (None, order, requested),
        };
        let fallback = match requested {
            "os" | "each" => None,
            _ if config.threads <= 1 => Some("no_peers"),
            _ if fast.is_empty() => Some("unknown_or_uniform_topology"),
            "pinned" if order.len() < config.threads - 1 => Some("insufficient_fast_cpus"),
            _ => None,
        };
        let placement = if fallback.is_some() { "os" } else { requested };
        let cores = cores.unwrap_or_else(|| {
            if spin_window.is_zero() {
                return 0;
            }
            let allowed = std::thread::available_parallelism().map_or(1, |n| n.get());
            // Workers held to the fast cluster have only that many cores.
            if placement == "fast" {
                allowed.min(fast.len())
            } else {
                allowed
            }
        });
        let shared = Arc::new(Shared {
            join_spin: spin,
            graph_spin,
            spin_window,
            cores,
            state: Mutex::new(State {
                enabled: config.threads.clamp(1, 64) - 1,
                ..Default::default()
            }),
            ..Default::default()
        });
        // Only successful spawns get slots. Static partitions and Android
        // hints both need a dense, stable slot-to-thread mapping.
        let (ready, started) = std::sync::mpsc::channel();
        let mut workers = Vec::new();
        for slot in 0..config.threads.clamp(1, 64) - 1 {
            let core = order.get(slot).copied();
            let (shared, fast, ready) = (shared.clone(), fast.clone(), ready.clone());
            let handle = std::thread::Builder::new()
                .name("prefill".into())
                .stack_size(128 * 1024)
                .spawn(move || {
                    let mask = match placement {
                        "fast" => fast.as_slice(),
                        "pinned" | "each" => core.as_slice(),
                        _ => &[],
                    };
                    let pinned = !mask.is_empty() && affinity::restrict_current(mask).is_ok();
                    let _ = ready.send((slot, ml_tensor::hints::tid(), pinned));
                    drop(ready);
                    worker(&shared, slot);
                });
            let Ok(handle) = handle else { break };
            workers.push(handle);
        }
        drop(ready);
        let mut peers = vec![(0, false); workers.len()];
        for (slot, tid, pinned) in started {
            peers[slot] = (tid, pinned);
        }
        let cache_sizing = cfg!(all(target_arch = "aarch64", target_endian = "little"))
            && std::env::var("ML2_ARM_CACHE")
                .or_else(|_| std::env::var("ML2_ARM_TILES"))
                .map_or(cfg!(target_os = "android"), |v| v == "1");
        let l1_bytes = if cache_sizing {
            topology::common_l1_bytes(&affinity::eligible_cpus())
        } else {
            None
        };
        let panel_budget = cache_sizing.then(|| {
            let requested = std::env::var("ML2_ARM_PANEL_KIB").ok();
            let (source, bytes) = panel_budget(l1_bytes, requested.as_deref());
            if std::env::var("ML2_PROFILE").as_deref() == Ok("1") {
                eprintln!("arm_panel source={source} working_set_bytes={bytes}");
            }
            bytes
        });
        let claim_batch = match std::env::var("ML2_CLAIM_BATCH").as_deref() {
            Ok("2") => 2,
            Ok("4") => 4,
            _ => 1,
        };
        Self {
            claim_batch,
            fixed: std::env::var("ML2_SCHEDULE").as_deref() == Ok("static"),
            placement,
            fallback,
            peers,
            caller,
            shared,
            workers,
            cache_sizing,
            l1_bytes,
            panel_budget,
            timing: None,
            samples: Vec::new(),
            prior_dispatch: Default::default(),
            config,
        }
    }

    pub(super) fn worker_ids(&self) -> Vec<i32> {
        self.peers[..self.threads() - 1]
            .iter()
            .map(|p| p.0)
            .filter(|&id| id > 0)
            .collect()
    }
    pub(super) fn pinned(&self) -> usize {
        self.peers[..self.threads() - 1]
            .iter()
            .filter(|p| p.1)
            .count()
    }

    pub(super) fn capacity(&self) -> usize {
        self.workers.len() + 1
    }

    pub(super) fn activate(&mut self, config: Parallelism) {
        let old = self.threads();
        self.config = config;
        let new = self.threads();
        if old == new {
            return;
        }
        let start = self.timing.as_ref().map(|_| Instant::now());
        lock(&self.shared.state).enabled = new - 1;
        if new > old {
            self.shared.standby.notify_all();
        } else {
            // Surplus workers move to standby at the next epoch boundary.
            self.shared.wake.notify_all();
        }
        if let (Some(t), Some(start)) = (&mut self.timing, start) {
            t.width_changes += 1;
            t.transition += start.elapsed();
        }
    }

    // Jobs have retired before a snapshot or a pool replacement. Drain only
    // the requested counters so the order of the two snapshots is immaterial.
    pub(super) fn take_worker_times(&mut self) -> super::phases::WorkerTimes {
        let Some(timing) = self.timing.as_mut() else {
            return Default::default();
        };
        let mut result = std::mem::take(timing);
        result.wakeups += std::mem::take(&mut lock(&self.shared.state).wakeups);
        result.capacity = self.capacity();
        result.schedule = if self.fixed { "static" } else { "dynamic" };
        result.placement = self.placement;
        result.placement_fallback = self.fallback;
        if self.placement != "os" && self.threads() == 1 {
            result.placement = "os";
            result.placement_fallback = Some("no_peers");
        } else if self.placement != "os" && self.pinned() + 1 != self.threads() {
            result.placement = if self.pinned() == 0 { "os" } else { "mixed" };
            result.placement_fallback = Some("affinity_failed");
        }
        let mut minimum = None;
        for (slot, sample) in self.samples.iter().enumerate() {
            let mut sample = lock(sample);
            result.entries += std::mem::take(&mut sample.entries);
            result.entry_wait_max = result
                .entry_wait_max
                .max(std::mem::take(&mut sample.max_wait));
            if slot + 1 < self.threads() {
                minimum = Some(minimum.map_or(sample.elapsed, |n: Duration| n.min(sample.elapsed)));
            }
            if sample.claims != 0 {
                result.active_mask |= 1 << slot;
                result.worker_claims += std::mem::take(&mut sample.claims);
                result.peer_work_max = result.peer_work_max.max(sample.elapsed);
                result.worker_time += std::mem::take(&mut sample.elapsed);
            }
        }
        result.peer_work_min = minimum.unwrap_or_default();
        result
    }

    pub(super) fn take_dispatch(&mut self) -> dispatch::KernelProfile {
        let mut result = std::mem::take(&mut self.prior_dispatch);
        for slot in &self.samples {
            result.merge(&std::mem::take(&mut lock(slot).kernels));
        }
        result
    }

    pub(super) fn merge_dispatch(&mut self, other: &dispatch::KernelProfile) {
        self.prior_dispatch.merge(other);
    }

    /// Threads a parallel step can use, calling thread included.
    pub(super) fn threads(&self) -> usize {
        self.config.threads.clamp(1, self.capacity())
    }

    /// Run `work` once per item. Items are exclusive to the thread that claims
    /// them. The first error stops further claims and is returned.
    pub(super) fn for_each<T: Send>(
        &mut self,
        parallel: bool,
        items: &mut [T],
        work: impl Fn(usize, &mut T) -> Result<(), String> + Sync,
    ) -> Result<(), String> {
        // Item callbacks may block on one another. Do not reserve later
        // indices for the same worker until the current item completes.
        self.dispatch_chunks(parallel, items, 1, None, |i, chunk| work(i, &mut chunk[0]))
    }

    /// Distribute independent math ranges without allocating task descriptors.
    /// A worker can process adjacent ranges sequentially. Callbacks must
    /// never wait for another range in this dispatch.
    pub(super) fn for_chunks<T: Send>(
        &mut self,
        parallel: bool,
        items: &mut [T],
        chunk: usize,
        work: impl Fn(usize, &mut [T]) -> Result<(), String> + Sync,
    ) -> Result<(), String> {
        self.dispatch_chunks(parallel, items, chunk, Some(self.claim_batch), work)
    }

    fn dispatch_chunks<T: Send>(
        &mut self,
        parallel: bool,
        items: &mut [T],
        chunk: usize,
        batch: Option<usize>,
        work: impl Fn(usize, &mut [T]) -> Result<(), String> + Sync,
    ) -> Result<(), String> {
        if chunk == 0 {
            return Err("empty task chunk".into());
        }
        let count = items.len().div_ceil(chunk);
        let chunks = Chunks::new(items, chunk);
        self.dispatch_indices(parallel, count, batch, |i| {
            // SAFETY: each index is unique and the job joins before return.
            work(i, unsafe { &mut *chunks.range(i)? })
        })
    }

    /// Concatenate three logical task ranges without materializing a vector
    /// of per-stripe descriptors. Each output may have a different tail.
    pub(super) fn for_three<T: Send>(
        &mut self,
        outputs: [&mut [T]; 3],
        widths: [usize; 3],
        work: impl Fn(usize, usize, &mut [T]) -> Result<(), String> + Sync,
    ) -> Result<(), String> {
        if widths.contains(&0) {
            return Err("empty task chunk".into());
        }
        let mut ends = [0; 3];
        let mut count = 0usize;
        for (i, out) in outputs.iter().enumerate() {
            count = count
                .checked_add(out.len().div_ceil(widths[i]))
                .ok_or("too many task chunks")?;
            ends[i] = count;
        }
        let mut iter = outputs.into_iter();
        let ranges = widths.map(|w| Chunks::new(iter.next().unwrap(), w));
        self.dispatch_indices(true, count, Some(self.claim_batch), |i| {
            let m = usize::from(i >= ends[0]) + usize::from(i >= ends[1]);
            let j = if m == 0 { i } else { i - ends[m - 1] };
            // SAFETY: prefix sums map each claim to a unique (matrix, stripe).
            // The three input slices are exclusive until all workers join.
            work(m, j, unsafe { &mut *ranges[m].range(j)? })
        })
    }

    /// Each task borrows the same row range from every token. Metadata is
    /// bounded by the batch size, regardless of the number of worker stripes.
    pub(super) fn for_columns<const N: usize>(
        &mut self,
        parallel: bool,
        outputs: &mut [Vec<f32>],
        rows: std::ops::Range<usize>,
        width: usize,
        work: impl Fn(usize, &mut [&mut [f32]]) -> Result<(), String> + Sync,
    ) -> Result<(), String> {
        let tokens = outputs.len();
        if !(1..=N).contains(&tokens)
            || width == 0
            || rows.is_empty()
            || outputs.iter().any(|y| y.len() < rows.end)
        {
            return Err("invalid projection ranges".into());
        }
        let mut columns = outputs
            .iter_mut()
            .map(|y| Chunks::new(&mut y[rows.clone()], width));
        let ranges: [_; N] = std::array::from_fn(|_| columns.next());
        self.dispatch_indices(
            parallel,
            rows.len().div_ceil(width),
            Some(self.claim_batch),
            |i| {
                let mut views: [&mut [f32]; N] = std::array::from_fn(|_| &mut [][..]);
                for (view, column) in views[..tokens].iter_mut().zip(&ranges) {
                    // SAFETY: columns borrow distinct token buffers. For each
                    // column, i selects a unique stripe. Only this callback gets
                    // these slices and all workers retire before outputs return.
                    *view = unsafe { &mut *column.as_ref().unwrap().range(i)? };
                }
                work(i, &mut views[..tokens])
            },
        )
    }

    // Issue each index at most once, including serial execution and errors.
    fn dispatch_indices(
        &mut self,
        parallel: bool,
        count: usize,
        batch: Option<usize>,
        work: impl Fn(usize) -> Result<(), String> + Sync,
    ) -> Result<(), String> {
        if !parallel || self.threads() == 1 || count < 2 {
            for i in 0..count {
                work(i)?;
            }
            return Ok(());
        }
        // A ZST slice may have usize::MAX elements. Leave room for one
        // final out-of-range fetch per participant to prevent claim wrap.
        if count > usize::MAX - self.threads() {
            return Err("too many task chunks".into());
        }
        // fetch_add or disjoint fixed partitions assign unique
        // indices below count. The stop store only writes count. Retire
        // joins all active tasks before this borrow ends, even on unwind.
        let fixed = self.fixed && batch.is_some();
        let width = claim_width(count, self.threads(), batch.unwrap_or(1));
        if width == 1 {
            return self.run(count, count, fixed, &work);
        }
        // Each claim owns a disjoint run of consecutive task indices. Within
        // the run, propagate the first error before executing the next task.
        self.run(count.div_ceil(width), count, fixed, &|claim| {
            let start = claim * width;
            for i in start..start.saturating_add(width).min(count) {
                work(i)?;
            }
            Ok(())
        })
    }

    // `&mut self` rules out nested and concurrent jobs on one pool.
    fn run(
        &mut self,
        count: usize,
        chunks: usize,
        fixed: bool,
        task: &Task<'_>,
    ) -> Result<(), String> {
        let begin = self.timing.as_ref().map(|_| std::time::Instant::now());
        if begin.is_some() && self.samples.is_empty() {
            self.samples
                .resize_with(self.workers.len(), Default::default);
        }
        // Covers jobs outside a graph guard, such as the output head. Dropped
        // after `Retire`, so the caller stays put through the join.
        let _caller = self.pin_caller();
        let participants = self.threads().min(count);
        let job = Job {
            task,
            count,
            next: Counter::default(),
            error: Mutex::new(None),
            samples: begin.map(|_| self.samples.as_slice()),
            partitions: if fixed { participants } else { 0 },
            issued: begin,
            head: begin.is_some() && dispatch::is_head(),
        };
        let wake = {
            let mut state = lock(&self.shared.state);
            // Only the lifetime is erased. `Retire` ends all access before
            // `job` and everything it borrows go out of scope.
            state.job = Some(JobRef((&raw const job).cast()));
            state.participants = participants.saturating_sub(1);
            state.pending = job.partitions.saturating_sub(1);
            state.epoch = state.epoch.wrapping_add(1);
            self.shared
                .published
                .0
                .store(state.epoch, Ordering::Relaxed);
            state.parked != 0
        };
        let retire = Retire(&self.shared);
        if wake {
            self.shared.wake.notify_all();
        }
        if let (Some(t), Some(begin)) = (&mut self.timing, begin) {
            let issued = std::time::Instant::now();
            t.caller_claims += job.work(0);
            let finished = std::time::Instant::now();
            drop(retire);
            t.join += finished.elapsed();
            t.jobs += 1;
            t.static_jobs += usize::from(fixed);
            t.chunks += chunks;
            t.dispatch += issued.duration_since(begin);
            t.caller += finished.duration_since(issued);
        } else {
            job.work(0);
            drop(retire);
        }
        let error = lock(&job.error).take();
        error.map_or(Ok(()), Err)
    }
}

// SAFETY: `dispatch_indices` issues every index once, joins all workers before
// it returns, and returns the first error.
unsafe impl ml_tensor::quant::fill::Fill for Pool {
    fn fill<T: Send>(
        &mut self,
        items: &mut [T],
        chunk: usize,
        work: impl Fn(usize, &mut [T]) -> Result<(), String> + Sync,
    ) -> Result<(), String> {
        self.for_chunks(true, items, chunk, work)
    }
}

impl Drop for Pool {
    fn drop(&mut self) {
        {
            let mut state = lock(&self.shared.state);
            state.shutdown = true;
            // No job: this only ends spin windows, so the join does not wait.
            state.epoch = state.epoch.wrapping_add(1);
            self.shared
                .published
                .0
                .store(state.epoch, Ordering::Relaxed);
        }
        self.shared.wake.notify_all();
        self.shared.standby.notify_all();
        for handle in self.workers.drain(..) {
            let _ = handle.join();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn pool(threads: usize, pin_fast: bool) -> Pool {
        Pool::new(Parallelism {
            threads,
            pin_fast,
            ..Parallelism::default()
        })
    }

    #[test]
    fn grouped_claims_cover_each_output_once_and_recover_from_errors() {
        for threads in [1, 2, 4] {
            let mut p = pool(threads, false);
            for fixed in [false, true] {
                p.fixed = fixed;
                for batch in [1, 4] {
                    p.claim_batch = batch;
                    for lengths in [[0, 0, 0], [0, 1, 0], [31, 0, 89], [203, 211, 47]] {
                        let mut outputs = lengths.map(|n| vec![0usize; n]);
                        let widths = [7, 3, 2];
                        let [a, b, c] = &mut outputs;
                        p.for_three([a, b, c], widths, |m, i, ys| {
                            for (j, v) in ys.iter_mut().enumerate() {
                                *v += 1000 * m + i * widths[m] + j + 1;
                            }
                            Ok(())
                        })
                        .unwrap();
                        for (m, values) in outputs.iter().enumerate() {
                            assert!(
                                values
                                    .iter()
                                    .enumerate()
                                    .all(|(j, &v)| v == 1000 * m + j + 1)
                            );
                        }
                    }
                    let mut columns = vec![vec![0.; 79]; 5];
                    assert!(
                        p.for_columns::<4>(true, &mut columns, 0..79, 2, |_, _| Ok(()))
                            .is_err()
                    );
                    assert!(
                        p.for_columns::<8>(true, &mut columns, 0..80, 2, |_, _| Ok(()))
                            .is_err()
                    );
                    assert!(
                        p.for_columns::<8>(true, &mut columns, 0..79, 0, |_, _| Ok(()))
                            .is_err()
                    );
                    let failed = p.for_columns::<8>(true, &mut columns, 0..79, 2, |i, _| {
                        if i == 5 {
                            return Err("stop".into());
                        }
                        Ok(())
                    });
                    assert_eq!(failed.unwrap_err(), "stop");
                    p.for_columns::<8>(true, &mut columns, 1..78, 2, |_, ys| {
                        for y in ys {
                            for v in y.iter_mut() {
                                *v += 1.;
                            }
                        }
                        Ok(())
                    })
                    .unwrap();
                    for y in &columns {
                        assert_eq!((y[0], y[78]), (0., 0.));
                        assert_eq!(y[1..78], [1.; 77]);
                    }
                }
            }
        }
    }

    #[test]
    fn fixed_ranges_partition_odd_counts_without_overflow() {
        for count in [1, 3, 13, 512, usize::MAX] {
            for width in 1..=8 {
                let mut end = 0;
                for rank in 0..width {
                    let range = partition(count, width, rank);
                    assert_eq!(range.start, end);
                    assert!(range.len().abs_diff(count / width) <= 1);
                    end = range.end;
                }
                assert_eq!(end, count);
                assert!(partition(count, width, width).is_empty());
            }
        }
    }

    #[test]
    fn alternating_active_sets_preserve_slots_and_retire_every_chunk() {
        let mut p = pool(4, false);
        p.timing = Some(Default::default());
        let capacity = p.capacity();
        let handles = || {
            p.workers
                .iter()
                .map(|w| w.thread().id())
                .collect::<Vec<_>>()
        };
        let original = handles();
        let mut items = [0; 79];
        for turn in 0..160 {
            let width = [1, 4, 2, 3, 4][turn % 5].min(capacity);
            p.fixed = turn % 2 == 0;
            p.claim_batch = [1, 2, 4][turn % 3];
            p.activate(Parallelism {
                threads: width,
                ..p.config
            });
            assert_eq!(p.threads(), width);
            p.for_chunks(true, &mut items, 3, |_, part| {
                for item in part {
                    *item += 1;
                }
                Ok(())
            })
            .unwrap();
            assert!(items.iter().all(|&x| x == turn + 1));
            let times = p.take_worker_times();
            assert_eq!(times.capacity, capacity);
            assert_eq!(times.active_mask >> (width - 1), 0);
            if p.fixed && width > 1 {
                assert_eq!(times.static_jobs, 1);
                assert_eq!(times.entries, width - 1);
                assert_eq!(times.active_mask.count_ones() as usize, width - 1);
                assert!(times.peer_work_min <= times.peer_work_max);
            }
        }
        assert_eq!(
            p.workers
                .iter()
                .map(|w| w.thread().id())
                .collect::<Vec<_>>(),
            original
        );
        p.activate(Parallelism {
            threads: 1,
            ..p.config
        });
        // Drop must wake standby workers even when no job is published.
    }

    #[test]
    fn static_ranges_recover_from_peer_errors_and_unwinds() {
        let mut p = pool(4, false);
        if p.capacity() < 2 {
            return;
        }
        p.fixed = true;
        for bad in [0, 1, 48] {
            let error = p.for_chunks(true, &mut [(); 49], 1, |i, _| {
                if i == bad {
                    Err("cancel".into())
                } else {
                    Ok(())
                }
            });
            assert_eq!(error, Err("cancel".into()));
            let panic = p.for_chunks(true, &mut [(); 49], 1, |i, _| {
                assert_ne!(i, bad);
                Ok(())
            });
            assert_eq!(panic, Err("prefill worker panicked".into()));
        }
        let mut small = [0; 2];
        p.for_chunks(true, &mut small, 1, |_, part| {
            part[0] += 1;
            Ok(())
        })
        .unwrap();
        assert_eq!(small, [1, 1]);
    }

    #[test]
    #[ignore = "local scheduler measurement, no timing threshold"]
    fn compare_pool_recreation_and_width_changes() {
        let mut p = pool(4, false);
        assert_eq!(p.capacity(), 4);
        let start = Instant::now();
        for _ in 0..100 {
            for width in [2, 4] {
                p = pool(width, false);
                assert_eq!(p.threads(), width);
            }
        }
        let recreated = start.elapsed();
        let start = Instant::now();
        for _ in 0..100 {
            for width in [2, 4] {
                p.activate(Parallelism {
                    threads: width,
                    ..p.config
                });
                assert_eq!(p.threads(), width);
            }
        }
        eprintln!(
            "width_changes=200 recreate_us={} activate_us={}",
            recreated.as_micros(),
            start.elapsed().as_micros()
        );
    }

    #[test]
    fn profiled_claims_include_the_caller_and_reset_between_phases() {
        let mut pool = pool(4, false);
        pool.timing = Some(Default::default());
        pool.run(31, 31, false, &|_| Ok(())).unwrap();
        let first = pool.take_worker_times();
        assert_eq!(first.jobs, 1);
        assert_eq!(first.caller_claims + first.worker_claims, 31);
        assert_eq!(first.active_mask == 0, first.worker_claims == 0);
        let second = pool.take_worker_times();
        assert_eq!(second.caller_claims + second.worker_claims, 0);
        assert_eq!(second.active_mask, 0);
    }

    #[test]
    fn spin_is_bounded_and_chunks_cover_partial_rows() {
        assert_eq!(spin_budget(None), 0);
        assert_eq!(spin_budget(Some("-5")), 0);
        assert_eq!(spin_budget(Some("7777")), 4096);
        for spin in [0, 64, 4096] {
            let mut pool = Pool::with_budgets(
                Parallelism {
                    threads: 4,
                    ..Default::default()
                },
                spin,
                0,
            );
            for n in [0, 1, 7, 17, 67, 1025] {
                let mut values = vec![0; n];
                for _ in 0..8 {
                    pool.for_chunks(true, &mut values, 7, |i, part| {
                        for v in part {
                            *v += i + 1;
                        }
                        Ok(())
                    })
                    .unwrap();
                }
                for (j, v) in values.into_iter().enumerate() {
                    assert_eq!(v, 8 * (j / 7 + 1));
                }
            }
            assert!(
                pool.for_chunks(true, &mut [(); 4], 0, |_, _| Ok(()))
                    .is_err()
            );
            let count = AtomicUsize::new(0);
            pool.for_chunks(true, &mut [(); 77], 8, |_, part| {
                count.fetch_add(part.len(), Ordering::Relaxed);
                Ok(())
            })
            .unwrap();
            assert_eq!(count.load(Ordering::Relaxed), 77);
        }
    }

    #[test]
    fn graph_windows_end_on_error_and_unwind_and_do_not_lose_jobs() {
        let config = Parallelism {
            threads: 4,
            ..Default::default()
        };
        assert!(Pool::with_budgets(config, 0, 0).graph().is_none());
        let mut pool = Pool::with_budgets(config, 0, 512);
        let mut values = [0usize; 65];
        let failed = catch_unwind(AssertUnwindSafe(|| {
            let _graph = pool.graph().unwrap();
            assert_eq!(pool.shared.spin(), 512);
            pool.for_each(true, &mut values, |_, _| Err("cancel".into()))
                .unwrap_err();
            panic!("end graph");
        }));
        assert!(failed.is_err());
        assert_eq!(pool.shared.spin(), 0);
        for _ in 0..8 {
            let _graph = pool.graph().unwrap();
            let error = pool.for_each(true, &mut values, |i, _| {
                assert_ne!(i, 17);
                Ok(())
            });
            assert_eq!(error, Err("prefill worker panicked".into()));
            for _ in 0..128 {
                pool.for_chunks(true, &mut values, 4, |_, part| {
                    for value in part {
                        *value += 1;
                    }
                    Ok(())
                })
                .unwrap();
            }
        }
        assert_eq!(values, [1024; 65]);
        assert_eq!(pool.shared.spin(), 0);
        assert_eq!(lock(&pool.shared.state).active, 0);
    }

    // Four threads with a chosen window. The host's core count is replaced so
    // that the policy under test does not depend on it.
    fn timed(window: Duration, cores: usize) -> Pool {
        let config = Parallelism {
            threads: 4,
            ..Default::default()
        };
        Pool::with_options(config, 0, 0, false, window, Some(cores))
    }

    fn wait_for_parked(pool: &Pool, count: usize) {
        let start = Instant::now();
        while lock(&pool.shared.state).parked != count {
            assert!(
                start.elapsed() < Duration::from_secs(5),
                "parked != {count}"
            );
            std::thread::yield_now();
        }
    }

    // Every thread holds one item, so all workers take part.
    fn job_on_all_threads(pool: &mut Pool) {
        let all = std::sync::Barrier::new(4);
        let mut items = [0; 4];
        pool.for_each(true, &mut items, |_, v| {
            all.wait();
            *v += 1;
            Ok(())
        })
        .unwrap();
        assert_eq!(items, [1; 4]);
    }

    #[test]
    fn spin_window_has_a_default_and_a_cap() {
        assert_eq!(spin_window(None), Duration::from_millis(SPIN_MS_DEFAULT));
        for off in [Some("0"), Some("-1"), Some("2ms")] {
            assert_eq!(spin_window(off), Duration::ZERO);
        }
        assert_eq!(spin_window(Some("5")), Duration::from_millis(5));
        assert_eq!(spin_window(Some("9000")), Duration::from_millis(50));
    }

    #[test]
    fn workers_spin_only_inside_a_graph() {
        let mut pool = timed(Duration::from_secs(600), 4);
        job_on_all_threads(&mut pool);
        wait_for_parked(&pool, 3);
        let graph = pool.graph().unwrap();
        job_on_all_threads(&mut pool);
        wait_for_parked(&pool, 0);
        lock(&pool.shared.state).wakeups = 0;
        for _ in 0..32 {
            job_on_all_threads(&mut pool);
        }
        assert_eq!(lock(&pool.shared.state).wakeups, 0);
        assert_eq!(lock(&pool.shared.state).parked, 0);
        drop(graph);
        wait_for_parked(&pool, 3);
    }

    #[test]
    fn idle_and_oversubscribed_workers_park_inside_a_graph() {
        for (window, cores) in [(Duration::from_millis(1), 4), (Duration::from_secs(600), 3)] {
            let mut pool = timed(window, cores);
            let _graph = pool.graph().unwrap();
            job_on_all_threads(&mut pool);
            wait_for_parked(&pool, 3);
            job_on_all_threads(&mut pool);
        }
    }

    #[test]
    fn spinning_keeps_jobs_exact_through_errors_and_width_changes() {
        for window in [Duration::from_micros(20), Duration::from_millis(50)] {
            let mut pool = timed(window, 4);
            let graph = pool.graph().unwrap();
            let mut items = [0; 79];
            for turn in 0..200 {
                pool.fixed = turn % 2 == 0;
                pool.activate(Parallelism {
                    threads: [1, 4, 2, 3, 4][turn % 5],
                    ..pool.config
                });
                // Alternate a returned error with a panic. A serial step would
                // let the panic through to the caller.
                let panics = turn % 3 == 0 && pool.threads() > 1;
                let failed = pool.for_chunks(true, &mut [(); 49], 1, |i, _| {
                    assert!(!(panics && i == 17));
                    if i == 31 {
                        Err("cancel".into())
                    } else {
                        Ok(())
                    }
                });
                assert!(failed.is_err());
                pool.for_chunks(true, &mut items, 3, |_, part| {
                    for item in part {
                        *item += 1;
                    }
                    Ok(())
                })
                .unwrap();
                assert!(items.iter().all(|&x| x == turn + 1));
                assert_eq!(lock(&pool.shared.state).active, 0);
            }
            drop(graph);
        }
    }

    #[test]
    fn dropping_the_pool_ends_a_spin_window() {
        let mut pool = timed(Duration::from_secs(600), 4);
        let _graph = pool.graph().unwrap();
        job_on_all_threads(&mut pool);
        let (send, receive) = std::sync::mpsc::channel();
        std::thread::spawn(move || {
            drop(pool);
            let _ = send.send(());
        });
        assert_eq!(receive.recv_timeout(Duration::from_secs(30)), Ok(()));
    }

    #[test]
    fn batched_claims_cover_ragged_tails_and_recover_from_errors() {
        assert_eq!(claim_width(3, 4, 4), 1);
        assert_eq!(claim_width(32, 4, 4), 4);
        for width in [2, 4] {
            let mut pool = pool(4, false);
            pool.claim_batch = width;
            let mut data = [0usize; 257];
            for bad in [0, 19, 85] {
                let result = pool.for_chunks(true, &mut data, 3, |i, _| {
                    if i == bad {
                        Err("abort".into())
                    } else {
                        Ok(())
                    }
                });
                assert_eq!(result, Err("abort".into()));
            }
            assert!(
                pool.for_chunks(true, &mut data, 2, |i, _| {
                    assert_ne!(i, 123);
                    Ok(())
                })
                .is_err()
            );
            for _ in 0..100 {
                pool.for_chunks(true, &mut data, 3, |i, part| {
                    for item in part {
                        *item += i + 1;
                    }
                    Ok(())
                })
                .unwrap();
            }
            for (i, &item) in data.iter().enumerate() {
                assert_eq!(item, (i / 3 + 1) * 100);
            }
        }
    }

    #[test]
    fn pinned_caller_gets_its_mask_back_after_errors_and_unwinds() {
        std::thread::spawn(|| {
            let before = affinity::eligible_cpus();
            let Some(&core) = before.first() else { return };
            let mut pool = pool(4, false);
            // The host need not have enough fast cores, so assign one directly.
            pool.caller = Some(core);
            let pinned = || affinity::eligible_cpus() == [core];
            let mut items = [0; 64];
            let error = pool.for_each(true, &mut items, |_, _| Err("stop".into()));
            assert_eq!(error, Err("stop".into()));
            assert_eq!(affinity::eligible_cpus(), before);
            let unwound = catch_unwind(AssertUnwindSafe(|| {
                let _graph = pool.graph().unwrap();
                assert!(pinned());
                // A job inside the graph must not release the caller.
                pool.for_each(true, &mut items, |_, _| Ok(())).unwrap();
                assert!(pinned());
                panic!("end graph");
            }));
            assert!(unwound.is_err());
            assert_eq!(affinity::eligible_cpus(), before);
            assert!(!pool.shared.caller_held.load(Ordering::Relaxed));
            pool.activate(Parallelism {
                threads: 1,
                ..pool.config
            });
            assert!(pool.graph().is_none());
        })
        .join()
        .unwrap();
    }

    #[test]
    fn every_item_runs_exactly_once_and_the_pool_is_reusable() {
        for threads in [1, 2, 4, 9] {
            for pin in [false, true] {
                let mut pool = pool(threads, pin);
                for len in [0, 1, 2, 3, 257] {
                    let mut items = vec![0usize; len];
                    pool.for_each(true, &mut items, |i, v| {
                        *v += i + 1;
                        Ok(())
                    })
                    .unwrap();
                    assert!(items.iter().enumerate().all(|(i, &v)| v == i + 1));
                }
            }
        }
    }

    #[test]
    fn errors_and_panics_are_returned_and_do_not_poison_later_jobs() {
        for threads in [1, 4] {
            let mut pool = pool(threads, false);
            let mut items = vec![0; 64];
            for bad in [0, 31, 63] {
                let error = pool.for_each(true, &mut items, |i, _| {
                    if i == bad { Err("stop".into()) } else { Ok(()) }
                });
                assert_eq!(error, Err("stop".into()));
            }
            // Serial execution propagates a panic to the caller as before.
            if threads > 1 {
                for bad in [0, 63] {
                    let error = pool.for_each(true, &mut items, |i, _| {
                        assert!(i != bad, "intentional");
                        Ok(())
                    });
                    assert_eq!(error, Err("prefill worker panicked".into()));
                }
            }
            pool.for_each(true, &mut items, |_, v| {
                *v += 1;
                Ok(())
            })
            .unwrap();
            assert!(items.iter().all(|&v| v == 1));
        }
    }

    #[test]
    fn a_blocked_task_does_not_stop_the_others() {
        use std::sync::mpsc::channel;
        let mut pool = pool(2, false);
        pool.fixed = true;
        pool.claim_batch = 4;
        let (send, receive) = channel();
        let receive = Mutex::new(receive);
        let done = AtomicUsize::new(0);
        // Task 0 waits for all the others, which the second thread must claim.
        pool.for_each(true, &mut [(); 33], |i, _| {
            if i == 0 {
                lock(&receive)
                    .recv_timeout(std::time::Duration::from_secs(30))
                    .map_err(|e| e.to_string())?;
            } else if done.fetch_add(1, Ordering::SeqCst) == 31 {
                send.send(()).map_err(|e| e.to_string())?;
            }
            Ok(())
        })
        .unwrap();
    }

    #[test]
    fn a_panic_payload_that_panics_on_drop_cannot_strand_the_join() {
        struct Bomb;
        impl Drop for Bomb {
            fn drop(&mut self) {
                // A zero-sized payload, so forgetting it leaks nothing.
                std::panic::panic_any(());
            }
        }
        let (send, receive) = std::sync::mpsc::channel();
        std::thread::spawn(move || {
            let mut pool = pool(2, false);
            // Both threads hold one task, so a worker raises one of the panics.
            let both = std::sync::Barrier::new(2);
            let _ = send.send(pool.for_each(true, &mut [(); 2], |_, _| {
                both.wait();
                std::panic::panic_any(Bomb)
            }));
        });
        let result = receive.recv_timeout(std::time::Duration::from_secs(30));
        assert_eq!(result, Ok(Err("prefill worker panicked".into())));
    }

    #[test]
    fn dropping_the_pool_joins_its_workers() {
        for threads in [1, 4] {
            let mut pool = pool(threads, false);
            pool.for_each(true, &mut [0; 8], |_, _| Ok(())).unwrap();
            let shared = Arc::downgrade(&pool.shared);
            drop(pool);
            // Each worker owned a reference, so none is still running.
            assert!(shared.upgrade().is_none());
        }
    }
}
