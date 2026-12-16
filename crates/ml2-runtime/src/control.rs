use crate::Error;
use ml2_hardware::thermal::Monitor;
use ml2_policy::{Budget, Governor, available_memory};
use std::time::{Duration, Instant};

/// Keep votes and stop decisions across requests. Token cancellation is never throttled.
pub(crate) struct Control {
    monitor: Monitor,
    governor: Governor,
    last: Option<(Instant, Result<Budget, &'static str>)>,
}

impl Control {
    pub fn new(base: Budget, reserve: u64) -> Self {
        Self {
            monitor: Monitor::default(),
            governor: Governor::new(base, reserve),
            last: None,
        }
    }
    pub fn budget(&mut self) -> Result<Budget, Error> {
        if let Some((when, decision)) = self.last
            && when.elapsed() < Duration::from_secs(1)
        {
            return decision.map_err(Error::Stopped);
        }
        let status = self.monitor.status();
        let forecast = self.monitor.forecast();
        let decision = self
            .governor
            .observe(anticipate(status, forecast), available_memory());
        self.last = Some((Instant::now(), decision));
        decision.map_err(Error::Stopped)
    }
}

// Only escalate a known reading. Missing samples must not clear an existing
// stop. A forecast of 1 represents the severe threshold on Android.
fn anticipate(status: Option<i32>, forecast: Option<f32>) -> Option<i32> {
    status.map(|actual| {
        if forecast.is_some_and(|h| h >= 1.) {
            actual.max(2)
        } else {
            actual
        }
    })
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn forecast_never_relaxes_a_stop() {
        assert_eq!(anticipate(None, Some(1.2)), None);
        assert_eq!(anticipate(Some(0), Some(1.)), Some(2));
        assert_eq!(anticipate(Some(3), Some(1.)), Some(3));
        assert_eq!(anticipate(Some(1), None), Some(1));
    }
}
