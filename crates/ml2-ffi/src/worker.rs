use super::{
    AGAIN, BUSY, BYTES, CALIBRATED, CANCELLED, CLOSED, ERROR, Event, FINISHED, INVALID, PIECE,
    READY,
};
use ml2_hardware::{
    condition::{Conditions, decide},
    thermal::Monitor,
};
use ml2_runtime::{Config, Error, Input, Kernels, Session};
use std::{
    collections::VecDeque,
    panic::{AssertUnwindSafe, catch_unwind},
    sync::{
        Condvar, Mutex, MutexGuard,
        atomic::{AtomicBool, Ordering},
    },
    time::Instant,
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
}
pub(super) struct Job {
    pub id: u64,
    pub mode: u32,
    pub limit: usize,
    pub text: String,
    pub calibrate: bool,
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
    fn event(&self, id: u64) -> Event {
        let mut event = Event::new(id, CALIBRATED, &self.settings);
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
            .or_else(|| monitor.get_or_insert_with(Monitor::default).status()),
        available_bytes: ml2_policy::available_memory(),
        power_saver: host.power_saver,
    };
    decide(cfg.threads, cfg.reserve_bytes, conditions).map_err(Error::Stopped)
}

// Hold at most one pending/active input. Reserve a separate terminal slot so
// cancellation never needs a consumer to make space in the output queue.
#[derive(Default)]
struct State {
    id: u64,
    busy: bool,
    job: Option<Job>,
    pieces: VecDeque<Event>,
    terminal: Option<Event>,
    trim: bool,
    condition: Option<HostCondition>,
    prefix_reuse: bool,
    failed: bool,
    closed: bool,
}

pub(super) struct Shared {
    pub context: usize,
    state: Mutex<State>,
    changed: Condvar,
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

    pub fn poll(&self) -> Result<Event, i32> {
        let mut s = self.lock();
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
        if s.terminal.is_some() {
            s.terminal = Some(Event::new(id, CANCELLED, &[]));
            s.failed |= id == 0;
        }
        self.changed.notify_one();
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

    pub fn shutdown(&self) {
        let mut s = self.lock();
        s.closed = true;
        self.cancel.store(true, Ordering::Relaxed);
        self.changed.notify_one();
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
            s.pieces.push_back(Event::new(id, PIECE, chunk));
        }
        true
    }

    fn finish(&self, result: Result<Event, Error>, started: Instant, fatal: bool) {
        let mut s = self.lock();
        if s.closed {
            return;
        }
        let mut event =
            if self.cancel.load(Ordering::Relaxed) || matches!(result, Err(Error::Cancelled)) {
                Event::new(s.id, CANCELLED, &[])
            } else {
                match result {
                    Ok(event) => event,
                    Err(e) => {
                        let msg = e.to_string();
                        Event::new(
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
            Ok(Event::new(0, READY, session.model_hash().as_bytes())),
            start,
            false,
        );
        loop {
            let mut s = self
                .changed
                .wait_while(self.lock(), |s| {
                    !s.closed && !s.failed && !s.trim && s.job.is_none()
                })
                .unwrap_or_else(|p| p.into_inner());
            if s.closed || s.failed {
                return;
            }
            if std::mem::take(&mut s.trim) {
                drop(s);
                session.trim();
                calibrated = None;
                continue;
            }
            let job = s.job.take().expect("ready job");
            let condition = s.condition;
            let prefix_reuse = s.prefix_reuse;
            drop(s);
            session.set_prefix_reuse(prefix_reuse);
            let begin = Instant::now();
            // Without a host condition the session keeps its own limits.
            let threads = condition.map_or(Ok(cfg.threads), |host| {
                let n = ceiling(host, &cfg, &mut monitor)?;
                session.set_phase_threads(n, n)?;
                Ok(n)
            });
            let result = threads.and_then(|threads| {
                if !job.calibrate {
                    self.generate(&mut session, job)
                } else if threads < cfg.threads {
                    Err(Error::Stopped("device condition prevents calibration"))
                } else {
                    self.calibrate(&mut session, job, &mut calibrated)
                }
            });
            self.finish(result, begin, false);
        }
    }

    fn calibrate(
        &self,
        session: &mut Session,
        job: Job,
        cache: &mut Option<Calibrated>,
    ) -> Result<Event, Error> {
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

    fn generate(&self, session: &mut Session, job: Job) -> Result<Event, Error> {
        let input = input(job.mode, &job.text)?;
        let metrics = session.generate(input, job.limit, &self.cancel, |bytes| {
            self.emit(job.id, bytes)
        })?;
        let mut end = Event::new(job.id, FINISHED, &[]);
        end.generated = metrics.generated as u32;
        end.prompt_tokens = metrics.prompt_tokens as u32;
        end.ended = u32::from(metrics.ended);
        end.elapsed_us = metrics.elapsed.as_micros() as u64;
        end.first_token_us = metrics.first_token.map_or(0, |t| t.as_micros() as u64);
        Ok(end)
    }
}
