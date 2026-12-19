use crate::Error;
use ml2_hardware::thermal::{Monitor, Pace, level};
use ml2_policy::{Budget, Governor, available_memory};
use std::time::{Duration, Instant};

/// Keep votes and stop decisions across requests. Token cancellation is never throttled.
pub(crate) struct Control {
    monitor: Monitor,
    governor: Governor,
    reserve: u64,
    last: Option<(Instant, Result<Budget, &'static str>)>,
    pub progress: bool,
    qualify: bool,
    fixed: Option<Budget>,
    status: Option<i32>,
    forecast: Option<f32>,
    pace: Pace,
    threads: usize,
    available: Option<u64>,
}

impl Control {
    pub fn new(base: Budget, reserve: u64) -> Self {
        let policy = std::env::var("ML2_QUALIFY");
        Self {
            monitor: Monitor::default(),
            governor: Governor::new(base, reserve),
            reserve,
            last: None,
            progress: std::env::var("ML2_PROGRESS").as_deref() == Ok("1"),
            qualify: matches!(policy.as_deref(), Ok("adaptive" | "fixed")),
            fixed: (policy.as_deref() == Ok("fixed")).then_some(base),
            status: None,
            forecast: None,
            pace: Pace::default(),
            threads: base.threads,
            available: None,
        }
    }
    pub fn budget(&mut self) -> Result<Budget, Error> {
        self.budget_or(|_| false)
    }
    /// Offer the missing bytes to `release` before stopping for memory. It
    /// returns whether it freed anything, which takes a new reading.
    pub fn budget_or(&mut self, release: impl FnOnce(u64) -> bool) -> Result<Budget, Error> {
        if let Some((when, decision)) = self.last
            && when.elapsed() < Duration::from_secs(1)
        {
            return decision.map_err(Error::Stopped);
        }
        self.status = self.monitor.status();
        self.forecast = self.monitor.forecast();
        self.pace = self.pace.next(self.forecast);
        self.available = available_memory();
        if let Some(missing) = self.available.and_then(|n| shortfall(n, self.reserve))
            && release(missing)
        {
            self.available = available_memory();
        }
        let decision = self
            .governor
            .observe(level(self.status, self.forecast), self.available)
            .and_then(|budget| {
                if self.qualify && (self.status.is_none() || self.available.is_none()) {
                    Err("missing qualification telemetry")
                } else if self.fixed.is_some_and(|base| budget != base) {
                    // Never override a governor reduction to preserve a benchmark.
                    Err(match self.governor.restrictions() {
                        "memory" => "fixed policy stopped by memory limit",
                        "thermal" => "fixed policy stopped by thermal limit",
                        _ => "fixed policy stopped by thermal and memory limits",
                    })
                } else {
                    Ok(budget)
                }
            });
        self.last = Some((Instant::now(), decision));
        decision.map_err(Error::Stopped)
    }

    /// Narrow a budget that is close to the severe limit, where work stops.
    pub fn paced(&self, budget: usize, decode: bool) -> usize {
        budget.min(self.pace.ceiling(self.threads, decode))
    }

    pub fn unrestricted(&self) -> bool {
        self.governor.restrictions() == "none"
            && (!cfg!(target_os = "android") || self.status == Some(0))
    }

    pub fn report(&self, elapsed: Duration, offset: usize, generated: usize, b: Budget) {
        // Report the actual selected width before each batch, including
        // short-lived transitions between watchdog samples. Never log text.
        eprintln!(
            "ml2_progress={} {offset} {generated} {} {} {} {} {} {}",
            elapsed.as_nanos(),
            b.threads,
            b.batch,
            self.governor.restrictions(),
            self.status.unwrap_or(-1),
            self.forecast.unwrap_or(-1.),
            self.available.unwrap_or(0),
        );
    }
}

/// Bytes to free when the reserve is breached, up to the point where the
/// governor lifts every memory limit again.
fn shortfall(available: u64, reserve: u64) -> Option<u64> {
    (available < reserve).then(|| (reserve - available).saturating_add(256 << 20))
}

#[cfg(test)]
mod tests {
    use super::*;
    #[cfg(not(target_os = "android"))]
    #[test]
    fn qualification_fails_closed_without_android_status() {
        let mut control = Control::new(
            Budget {
                threads: 2,
                batch: 32,
            },
            0,
        );
        control.qualify = true;
        for _ in 0..2 {
            assert!(matches!(
                control.budget(),
                Err(Error::Stopped("missing qualification telemetry"))
            ));
        }
    }

    #[test]
    fn weights_go_before_the_reply_stops() {
        assert_eq!(shortfall(512 << 20, 512 << 20), None);
        assert_eq!(shortfall(500 << 20, 512 << 20), Some(268 << 20));
        assert_eq!(shortfall(0, u64::MAX), Some(u64::MAX));
    }
}
