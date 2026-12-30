use super::{
    AGAIN, BUSY, BYTES, CALIBRATED, CANCELLED, CLOSED, ERROR, EventV2, FINISHED, INVALID, PIECE,
    READY,
};
use ml2_hardware::{
    condition::{Conditions, decide},
    plan::{Device, Explicit, Hardware, Plan, choose_plan, read_battery},
    thermal::Monitor,
};
use ml2_runtime::{
    Config, Error, Input, Kernels, MAX_PREFIX_SLOTS, Metrics, NO_TOKEN, RequestOptions, Session,
    TokenEvent,
};
use std::{
    collections::VecDeque,
    panic::{AssertUnwindSafe, catch_unwind},
    sync::{
        Condvar, Mutex, MutexGuard,
        atomic::{AtomicBool, Ordering},
    },
    time::{Duration, Instant},
};

const PIECES: usize = 8;

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::{Arc, mpsc};
    use std::time::Duration;

    #[test]
    fn cancel_or_close_releases_blocked_producer() {
        for close in [true, false] {
            let shared = Arc::new(Shared::new(512));
            let producer = shared.clone();
            let (tx, rx) = mpsc::channel();
            let worker = std::thread::spawn(move || {
                assert!(producer.emit(0, &vec![0; BYTES * PIECES]));
                tx.send(()).unwrap();
                assert!(!producer.emit(0, b"blocked"));
                producer.finish(Err(Error::Cancelled), Instant::now(), false);
                tx.send(()).unwrap();
            });
            rx.recv_timeout(Duration::from_secs(5)).unwrap();
            if close {
                shared.shutdown();
            } else {
                shared.cancel(0).unwrap();
            }
            rx.recv_timeout(Duration::from_secs(5)).unwrap();
            worker.join().unwrap();
            if close {
                assert!(matches!(shared.poll(), Err(CLOSED)));
            } else {
                assert_eq!(shared.poll().unwrap().kind, CANCELLED);
            }
        }
    }

    #[test]
    fn byte_chunks_round_trip_split_utf8() {
        let shared = Shared::new(512);
        let text = "a".repeat(BYTES - 1) + "🌿";
        assert!(shared.emit(0, text.as_bytes()));
        let a = shared.poll().unwrap();
        let b = shared.poll().unwrap();
        assert!(std::str::from_utf8(&a.bytes).is_err());
        assert_eq!(
            [&a.bytes[..], &b.bytes[..b.length as usize]].concat(),
            text.as_bytes()
        );
    }

    #[test]
    fn a_late_cancel_takes_a_finished_turn_back() {
        // The cancel arrives before or after the worker reports the turn.
        for (turn, late) in [(true, true), (true, false), (false, true)] {
            let shared = Shared::new(512);
            shared.lock().turn = turn;
            let done = Ok(EventV2::new(0, FINISHED, &[]));
            if late {
                shared.finish(done, Instant::now(), false);
                shared.cancel(0).unwrap();
            } else {
                shared.cancel(0).unwrap();
                shared.finish(done, Instant::now(), false);
            }
            assert_eq!(shared.poll().unwrap().kind, CANCELLED);
            assert_eq!(shared.lock().undo, turn);
        }
    }

    #[test]
    fn every_token_has_one_event_with_its_id() {
        let shared = Shared::new(512);
        let send = |id, piece: &[u8]| {
            let logprob = None;
            assert!(shared.emit_v2(0, TokenEvent { id, piece, logprob }));
        };
        send(7, b"");
        send(8, &vec![b'a'; BYTES + 1]);
        send(NO_TOKEN, b"tail");
        send(NO_TOKEN, b"");
        let ids: Vec<u32> = std::iter::from_fn(|| shared.poll().ok())
            .map(|e| e.token_id)
            .collect();
        assert_eq!(ids, [7, 8, u32::MAX, u32::MAX]);
    }

    #[test]
    fn wait_times_out_and_returns_a_queued_event_promptly() {
        let shared = Arc::new(Shared::new(512));
        let start = Instant::now();
        assert_eq!(shared.wait(Duration::from_millis(30)).err(), Some(AGAIN));
        assert!(start.elapsed() >= Duration::from_millis(25));

        let producer = shared.clone();
        let sender = std::thread::spawn(move || {
            std::thread::sleep(Duration::from_millis(20));
            assert!(producer.emit(0, b"hi"));
        });
        let start = Instant::now();
        let event = shared.wait(Duration::from_secs(30)).unwrap();
        assert_eq!(event.kind, PIECE);
        assert_eq!(&event.bytes[..event.length as usize], b"hi");
        assert!(start.elapsed() < Duration::from_secs(20));
        sender.join().unwrap();
    }

    #[test]
    fn cancel_and_shutdown_wake_a_blocked_wait() {
        let shared = Arc::new(Shared::new(512));
        let waiter = shared.clone();
        let blocked = std::thread::spawn(move || {
            let start = Instant::now();
            (waiter.wait(Duration::from_secs(30)).err(), start.elapsed())
        });
        std::thread::sleep(Duration::from_millis(50));
        shared.cancel(0).unwrap();
        let (status, elapsed) = blocked.join().unwrap();
        assert_eq!(status, Some(AGAIN));
        assert!(elapsed < Duration::from_secs(20));

        let waiter = shared.clone();
        let blocked = std::thread::spawn(move || {
            let start = Instant::now();
            (waiter.wait(Duration::from_secs(30)).err(), start.elapsed())
        });
        std::thread::sleep(Duration::from_millis(50));
        shared.shutdown();
        let (status, elapsed) = blocked.join().unwrap();
        assert_eq!(status, Some(CLOSED));
        assert!(elapsed < Duration::from_secs(20));
    }
}
/// What a job does with its text.
pub(super) enum Task {
    Generate,
    GenerateV2(Box<RequestOptions>),
    GenerateTokensV2 {
        ids: Vec<i32>,
        options: Box<RequestOptions>,
    },
    Calibrate,
    /// Keep the state of the text in the file of this name, optionally in `slot`.
    Prefix {
        slot: Option<usize>,
        path: String,
    },
    /// Multi-turn chat: start, end, or send one user turn.
    Chat(Chat),
}

/// Conversation actions. Turn sends the job text as the next user message.
#[derive(Clone, Copy)]
pub(super) enum Chat {
    Begin,
    End,
    Turn,
}
pub(super) struct Job {
    pub id: u64,
    pub mode: u32,
    pub limit: usize,
    pub text: String,
    pub task: Task,
}

/// What the host reports. Memory is always sampled by the library.
#[derive(Clone, Copy)]
pub(super) struct HostCondition {
    /// None reads AThermal.
    pub thermal_status: Option<i32>,
    pub power_saver: bool,
}

// The last successful calibration. The timings stay in the session's cache.
struct Calibrated {
    mode: u32,
    limit: usize,
    text: String,
    settings: [u8; 2],
    trials: u32,
    prompt_tokens: u32,
}

fn input(mode: u32, text: &str) -> Result<Input<'_>, Error> {
    match mode {
        0 => Ok(Input::Completion(text)),
        1 => Ok(Input::Chat(text)),
        _ => Err(Error::Invalid("invalid request mode")),
    }
}

impl Calibrated {
    fn event(&self, id: u64) -> EventV2 {
        let mut event = EventV2::new(id, CALIBRATED, &self.settings);
        event.generated = self.trials;
        event.prompt_tokens = self.prompt_tokens;
        event
    }
}

/// Thread ceiling for the next load or request.
fn ceiling(
    host: HostCondition,
    cfg: &Config,
    monitor: &mut Option<Monitor>,
) -> Result<usize, Error> {
    let conditions = Conditions {
        thermal_status: host
            .thermal_status
            .or_else(|| monitor.get_or_insert_with(Monitor::default).level()),
        available_bytes: ml2_policy::available_memory(),
        power_saver: host.power_saver,
    };
    decide(cfg.threads, cfg.reserve_bytes, conditions).map_err(Error::Stopped)
}

/// `ML2_AUTO_PLAN=1`: choose widths and repack budget from the device between
/// requests (see `ml2_hardware::plan`). Off by default.
fn auto_plan_enabled() -> bool {
    std::env::var("ML2_AUTO_PLAN").as_deref() == Ok("1")
}

/// Settings the user fixed by env. They win over the plan.
fn explicit_settings(threads: usize) -> Explicit {
    let num = |k: &str| {
        std::env::var(k)
            .ok()
            .and_then(|v| v.trim().parse::<usize>().ok())
    };
    Explicit {
        decode_threads: num("ML2_DECODE_THREADS").filter(|n| (1..=threads).contains(n)),
        repack_mib: num("ML2_REPACK_MIB"),
        pin_each: match std::env::var("ML2_PIN_EACH").as_deref() {
            Ok("0") => Some(false),
            Ok("1") => Some(true),
            _ => None,
        },
    }
}

/// Sample the device and pick the plan for the next request.
fn next_plan(
    host: Option<HostCondition>,
    cfg: &Config,
    monitor: &mut Option<Monitor>,
    previous: Option<Plan>,
) -> Plan {
    let (battery_percent, charging) = read_battery();
    let device = Device {
        thermal_status: host
            .and_then(|h| h.thermal_status)
            .or_else(|| monitor.get_or_insert_with(Monitor::default).level()),
        battery_percent,
        charging,
        power_saver: host.is_some_and(|h| h.power_saver),
        available_bytes: ml2_policy::available_memory(),
    };
    // Repack is only in play when the user opted in to the ARM repack path.
    let wanted = if std::env::var("ML2_ARM_REPACK").as_deref() == Ok("1") {
        AUTO_REPACK_MIB
    } else {
        0
    };
    let hw = Hardware {
        threads: cfg.threads,
        reserve_bytes: cfg.reserve_bytes,
        repack_wanted_mib: wanted,
        explicit: explicit_settings(cfg.threads),
    };
    choose_plan(device, &hw, previous)
}

/// First guess for the repack ceiling when `ML2_ARM_REPACK=1`.
const AUTO_REPACK_MIB: usize = 1024;

// Hold at most one pending/active input. Reserve a separate terminal slot so
// cancellation never needs a consumer to make space in the output queue.
#[derive(Default)]
struct State {
    id: u64,
    busy: bool,
    job: Option<Job>,
    pieces: VecDeque<EventV2>,
    terminal: Option<EventV2>,
    trim: bool,
    trim_light: bool,
    clear_slots: u8,
    active_slot: usize,
    condition: Option<HostCondition>,
    prefix_reuse: bool,
    // The running job is a chat turn.
    turn: bool,
    // The last turn was completed but reported as cancelled. The worker takes
    // it out of the transcript before the next job.
    undo: bool,
    failed: bool,
    closed: bool,
    // Bumped by each accepted cancel, so a blocked wait can return at once.
    wakes: u64,
}

pub(super) struct Shared {
    pub context: usize,
    state: Mutex<State>,
    // Producers wait on `changed` for queue space. Consumers wait on `ready`.
    changed: Condvar,
    ready: Condvar,
    cancel: AtomicBool,
}

impl Shared {
    pub fn new(context: usize) -> Self {
        Self {
            context,
            state: Mutex::new(State {
                busy: true,
                ..State::default()
            }),
            changed: Condvar::new(),
            ready: Condvar::new(),
            cancel: AtomicBool::new(false),
        }
    }

    fn lock(&self) -> MutexGuard<'_, State> {
        self.state.lock().unwrap_or_else(|p| p.into_inner())
    }

    pub fn submit(&self, job: Job) -> Result<(), i32> {
        let mut s = self.lock();
        if s.closed || s.failed {
            return Err(CLOSED);
        }
        if s.busy {
            return Err(BUSY);
        }
        if job.id <= s.id {
            return Err(INVALID);
        }
        self.cancel.store(false, Ordering::Relaxed);
        s.id = job.id;
        s.busy = true;
        s.job = Some(job);
        self.changed.notify_one();
        Ok(())
    }

    pub fn poll(&self) -> Result<EventV2, i32> {
        let mut s = self.lock();
        self.next_event(&mut s)
    }

    /// Like `poll`, but blocks up to `timeout` for an event. Returns AGAIN on
    /// timeout, and also when a cancel wakes the wait before any event.
    pub fn wait(&self, timeout: Duration) -> Result<EventV2, i32> {
        let mut s = self.lock();
        let wake = s.wakes;
        let deadline = Instant::now() + timeout;
        loop {
            if s.closed
                || s.failed
                || s.wakes != wake
                || !s.pieces.is_empty()
                || s.terminal.is_some()
            {
                return self.next_event(&mut s);
            }
            let Some(left) = deadline.checked_duration_since(Instant::now()) else {
                return Err(AGAIN);
            };
            s = self
                .ready
                .wait_timeout(s, left)
                .unwrap_or_else(|p| p.into_inner())
                .0;
        }
    }

    fn next_event(&self, s: &mut State) -> Result<EventV2, i32> {
        if s.closed {
            return Err(CLOSED);
        }
        if let Some(event) = s.pieces.pop_front() {
            self.changed.notify_one();
            return Ok(event);
        }
        if let Some(event) = s.terminal.take() {
            s.busy = false;
            return Ok(event);
        }
        Err(if s.failed { CLOSED } else { AGAIN })
    }

    pub fn cancel(&self, id: u64) -> Result<(), i32> {
        let mut s = self.lock();
        if s.closed {
            return Err(CLOSED);
        }
        if !s.busy || s.id != id {
            return Err(INVALID);
        }
        self.cancel.store(true, Ordering::Relaxed);
        s.pieces.clear();
        if let Some(done) = &s.terminal {
            s.undo |= s.turn && done.kind == FINISHED;
            s.terminal = Some(EventV2::new(id, CANCELLED, &[]));
            s.failed |= id == 0;
        }
        s.wakes = s.wakes.wrapping_add(1);
        self.changed.notify_one();
        self.ready.notify_all();
        Ok(())
    }

    pub fn trim(&self) -> Result<(), i32> {
        let mut s = self.lock();
        if s.closed || s.failed {
            return Err(CLOSED);
        }
        s.trim = true;
        self.changed.notify_one();
        Ok(())
    }

    pub fn trim_light(&self) -> Result<(), i32> {
        let mut s = self.lock();
        if s.closed || s.failed {
            return Err(CLOSED);
        }
        s.trim_light = true;
        self.changed.notify_one();
        Ok(())
    }

    pub fn set_condition(&self, condition: HostCondition) -> Result<(), i32> {
        let mut s = self.lock();
        if s.closed || s.failed {
            return Err(CLOSED);
        }
        s.condition = Some(condition);
        Ok(())
    }

    pub fn set_prefix_reuse(&self, enabled: bool) -> Result<(), i32> {
        let mut s = self.lock();
        if s.closed || s.failed {
            return Err(CLOSED);
        }
        s.prefix_reuse = enabled;
        Ok(())
    }

    pub fn set_prefix_slot(&self, slot: usize) -> Result<(), i32> {
        let mut s = self.lock();
        if s.closed || s.failed {
            return Err(CLOSED);
        }
        s.active_slot = slot;
        Ok(())
    }

    pub fn clear_prefix_slot(&self, slot: usize) -> Result<(), i32> {
        let mut s = self.lock();
        if s.closed || s.failed {
            return Err(CLOSED);
        }
        s.clear_slots |= 1u8 << slot;
        self.changed.notify_one();
        Ok(())
    }

    pub fn shutdown(&self) {
        let mut s = self.lock();
        s.closed = true;
        self.cancel.store(true, Ordering::Relaxed);
        self.changed.notify_one();
        self.ready.notify_all();
    }

    fn emit(&self, id: u64, bytes: &[u8]) -> bool {
        for chunk in bytes.chunks(BYTES) {
            let mut s = self
                .changed
                .wait_while(self.lock(), |s| {
                    s.pieces.len() >= PIECES && !self.cancel.load(Ordering::Relaxed)
                })
                .unwrap_or_else(|p| p.into_inner());
            if self.cancel.load(Ordering::Relaxed) {
                return false;
            }
            let mut event = EventV2::new(id, PIECE, chunk);
            event.token_id = u32::MAX;
            s.pieces.push_back(event);
            self.ready.notify_all();
        }
        true
    }

    pub(super) fn emit_v2(&self, id: u64, ev: TokenEvent<'_>) -> bool {
        let mut first = true;
        let mut chunks = ev.piece.chunks(BYTES);
        loop {
            let chunk = match chunks.next() {
                Some(c) => c,
                // Every token has an event, also one without text.
                None if first && ev.id != NO_TOKEN => &[],
                None => break,
            };
            let mut s = self
                .changed
                .wait_while(self.lock(), |s| {
                    s.pieces.len() >= PIECES && !self.cancel.load(Ordering::Relaxed)
                })
                .unwrap_or_else(|p| p.into_inner());
            if self.cancel.load(Ordering::Relaxed) {
                return false;
            }
            let mut event = EventV2::new(id, PIECE, chunk);
            event.token_id = u32::MAX;
            if first {
                event.token_id = u32::try_from(ev.id).unwrap_or(u32::MAX);
                if let Some(lp) = ev.logprob {
                    event.logprob = lp;
                    event.has_logprob = 1;
                }
                first = false;
            }
            s.pieces.push_back(event);
            self.ready.notify_all();
        }
        true
    }

    fn finish(&self, result: Result<EventV2, Error>, started: Instant, fatal: bool) {
        let mut s = self.lock();
        if s.closed {
            return;
        }
        let mut event =
            if self.cancel.load(Ordering::Relaxed) || matches!(result, Err(Error::Cancelled)) {
                s.undo |= s.turn && result.is_ok();
                EventV2::new(s.id, CANCELLED, &[])
            } else {
                match result {
                    Ok(event) => event,
                    Err(e) => {
                        let msg = e.to_string();
                        EventV2::new(
                            s.id,
                            ERROR,
                            &msg.as_bytes()[..msg.floor_char_boundary(BYTES)],
                        )
                    }
                }
            };
        if event.kind != FINISHED && event.kind != CALIBRATED {
            event.elapsed_us = started.elapsed().as_micros() as u64;
        }
        s.failed |= fatal || (s.id == 0 && event.kind != READY);
        s.terminal = Some(event);
        self.ready.notify_all();
    }

    pub fn run(&self, path: String, cfg: Config) {
        let start = Instant::now();
        if catch_unwind(AssertUnwindSafe(|| self.serve(path, cfg, start))).is_err() {
            self.finish(Err(Error::Stopped("session worker panicked")), start, true);
        }
    }

    fn serve(&self, path: String, cfg: Config, start: Instant) {
        // Acquired only if a condition leaves the thermal reading to us.
        let mut monitor = None;
        let condition = self.lock().condition;
        if let Some(host) = condition
            && let Err(e) = ceiling(host, &cfg, &mut monitor)
        {
            return self.finish(Err(e), start, true);
        }
        let mut calibrated = None;
        let auto = auto_plan_enabled();
        let mut plan: Option<Plan> = None;
        let mut applied_repack: Option<usize> = None;
        let mut session = match Session::open_cancellable(
            path,
            cfg,
            Kernels::for_host(cfg.threads),
            &self.cancel,
        ) {
            Ok(session) => session,
            Err(e) => return self.finish(Err(e), start, true),
        };
        self.finish(
            Ok(EventV2::new(0, READY, session.model_hash().as_bytes())),
            start,
            false,
        );
        loop {
            let mut s = self
                .changed
                .wait_while(self.lock(), |s| {
                    !s.closed
                        && !s.failed
                        && !s.trim
                        && !s.trim_light
                        && s.clear_slots == 0
                        && s.job.is_none()
                })
                .unwrap_or_else(|p| p.into_inner());
            if s.closed || s.failed {
                return;
            }
            if std::mem::take(&mut s.trim) {
                s.trim_light = false;
                s.clear_slots = 0;
                drop(s);
                session.trim();
                calibrated = None;
                continue;
            }
            if std::mem::take(&mut s.trim_light) {
                s.clear_slots = 0;
                drop(s);
                session.trim_light();
                calibrated = None;
                continue;
            }
            if s.clear_slots != 0 {
                let mask = std::mem::take(&mut s.clear_slots);
                drop(s);
                for slot in 0..MAX_PREFIX_SLOTS {
                    if (mask & (1u8 << slot)) != 0 {
                        let _ = session.clear_prefix_slot(slot);
                    }
                }
                continue;
            }
            let job = s.job.take().expect("ready job");
            let condition = s.condition;
            s.prefix_reuse |= matches!(job.task, Task::Prefix { .. });
            let prefix_reuse = s.prefix_reuse;
            let active_slot = s.active_slot;
            s.turn = matches!(job.task, Task::Chat(Chat::Turn));
            let undo = std::mem::take(&mut s.undo);
            drop(s);
            if undo {
                session.undo_turn();
            }
            // An open conversation owns prefix reuse and slot until it ends.
            if !session.in_conversation() {
                session.set_prefix_reuse(prefix_reuse);
                let _ = session.select_prefix_slot(active_slot);
            }
            let begin = Instant::now();
            // Without a host condition the session keeps its own limits.
            let threads = condition.map_or(Ok(cfg.threads), |host| {
                let n = ceiling(host, &cfg, &mut monitor)?;
                let decode = explicit_settings(cfg.threads).decode_threads;
                session.set_phase_threads(n, decode.unwrap_or(n).min(n))?;
                Ok(n)
            });
            // Apply the plan here, between requests, never during one.
            let threads = threads.and_then(|n| {
                if auto && !matches!(job.task, Task::Calibrate) {
                    let p = next_plan(condition, &cfg, &mut monitor, plan);
                    plan = Some(p);
                    session.set_phase_threads(p.prefill_threads.min(n), p.decode_threads.min(n))?;
                    if let Some(mib) = p.repack_mib
                        && applied_repack != Some(mib)
                    {
                        session.set_repack_budget(mib << 20);
                        applied_repack = Some(mib);
                    }
                }
                Ok(n)
            });
            let result = threads.and_then(|threads| match job.task {
                Task::Generate => {
                    self.generate(&mut session, job.id, job.mode, job.limit, &job.text)
                }
                Task::GenerateV2(options) => self.generate_v2(
                    &mut session,
                    job.id,
                    job.mode,
                    job.limit,
                    &job.text,
                    &options,
                ),
                Task::GenerateTokensV2 { ids, options } => {
                    self.generate_tokens_v2(&mut session, job.id, job.limit, &ids, &options)
                }
                Task::Chat(Chat::Begin) => {
                    session.begin_conversation();
                    Ok(EventV2::new(job.id, FINISHED, &[]))
                }
                Task::Chat(Chat::End) => {
                    session.end_conversation();
                    Ok(EventV2::new(job.id, FINISHED, &[]))
                }
                Task::Chat(Chat::Turn) => self.turn(&mut session, job.id, job.limit, &job.text),
                Task::Prefix { slot, path } => {
                    let start = Instant::now();
                    let path = std::path::Path::new(&path);
                    let input = input(job.mode, &job.text)?;
                    let done = match slot {
                        Some(slot) => {
                            session.prepare_prefix_in_slot(slot, input, path, &self.cancel)?
                        }
                        None => session.prepare_prefix(input, path, &self.cancel)?,
                    };
                    let mut end = EventV2::new(job.id, FINISHED, &[]);
                    end.prompt_tokens = done.tokens as u32;
                    end.ended = u32::from(done.loaded);
                    end.elapsed_us = start.elapsed().as_micros() as u64;
                    Ok(end)
                }
                Task::Calibrate if threads < cfg.threads => {
                    Err(Error::Stopped("device condition prevents calibration"))
                }
                Task::Calibrate => self.calibrate(&mut session, job, &mut calibrated),
            });
            self.finish(result, begin, false);
        }
    }

    fn calibrate(
        &self,
        session: &mut Session,
        job: Job,
        cache: &mut Option<Calibrated>,
    ) -> Result<EventV2, Error> {
        if let Some(c) = cache
            && (c.mode, c.limit) == (job.mode, job.limit)
            && c.text == job.text
        {
            return Ok(c.event(job.id));
        }
        let start = Instant::now();
        let input = input(job.mode, &job.text)?;
        let prompt_tokens = session.prompt_ids(input, job.limit)?.len() as u32;
        let report = session.calibrate(input, job.limit, &self.cancel)?;
        let done = Calibrated {
            mode: job.mode,
            limit: job.limit,
            text: job.text,
            settings: [
                u8::from(report.selected.decode_split),
                u8::from(report.selected.multi_token_kernel),
            ],
            trials: report.trials.len() as u32,
            prompt_tokens,
        };
        let mut event = done.event(job.id);
        event.elapsed_us = start.elapsed().as_micros() as u64;
        *cache = Some(done);
        Ok(event)
    }

    fn generate(
        &self,
        session: &mut Session,
        id: u64,
        mode: u32,
        limit: usize,
        text: &str,
    ) -> Result<EventV2, Error> {
        let input = input(mode, text)?;
        let metrics = session.generate(input, limit, &self.cancel, |bytes| self.emit(id, bytes))?;
        Ok(finished(id, &metrics))
    }

    fn generate_v2(
        &self,
        session: &mut Session,
        id: u64,
        mode: u32,
        limit: usize,
        text: &str,
        options: &RequestOptions,
    ) -> Result<EventV2, Error> {
        let input = input(mode, text)?;
        let metrics = session.generate_with(input, limit, options, &self.cancel, |ev| {
            self.emit_v2(id, ev)
        })?;
        Ok(finished(id, &metrics))
    }

    fn generate_tokens_v2(
        &self,
        session: &mut Session,
        id: u64,
        limit: usize,
        ids: &[i32],
        options: &RequestOptions,
    ) -> Result<EventV2, Error> {
        let metrics = session
            .generate_tokens_with(ids, limit, options, &self.cancel, |ev| self.emit_v2(id, ev))?;
        Ok(finished(id, &metrics))
    }

    fn turn(
        &self,
        session: &mut Session,
        id: u64,
        limit: usize,
        text: &str,
    ) -> Result<EventV2, Error> {
        let metrics = session.chat_turn(text, limit, &self.cancel, |bytes| self.emit(id, bytes))?;
        Ok(finished(id, &metrics))
    }
}

fn finished(id: u64, metrics: &Metrics) -> EventV2 {
    let mut end = EventV2::new(id, FINISHED, &[]);
    end.generated = metrics.generated as u32;
    end.prompt_tokens = metrics.prompt_tokens as u32;
    end.ended = u32::from(metrics.ended);
    end.elapsed_us = metrics.elapsed.as_micros() as u64;
    end.first_token_us = metrics.first_token.map_or(0, |t| t.as_micros() as u64);
    end
}
