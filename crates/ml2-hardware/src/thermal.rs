//! API 30+ thermal status. A missing reading is distinct from a cool device.
#[cfg(target_os = "android")]
use std::{ffi::c_void, ptr::NonNull};

#[cfg(target_os = "android")]
#[link(name = "android")]
unsafe extern "C" {
    fn AThermal_acquireManager() -> *mut c_void;
    fn AThermal_getCurrentThermalStatus(manager: *mut c_void) -> i32;
    fn AThermal_releaseManager(manager: *mut c_void);
}

#[cfg_attr(not(target_os = "android"), derive(Default))]
pub struct Monitor {
    #[cfg(target_os = "android")]
    manager: Option<NonNull<c_void>>,
}

#[cfg(target_os = "android")]
impl Default for Monitor {
    fn default() -> Self {
        // SAFETY: Android returns a newly acquired handle or null.
        Self {
            manager: NonNull::new(unsafe { AThermal_acquireManager() }),
        }
    }
}

#[cfg(any(target_os = "android", test))]
fn valid_status(raw: i32) -> Option<i32> {
    (0..=6).contains(&raw).then_some(raw)
}

/// About one degree of skin temperature below severe. [`Pace`] narrows further
/// from here. A lower value costs a quarter of the prompt speed on a phone that
/// is merely warm.
const CLOSE_TO_SEVERE: f32 = 0.97;

/// The status that limits should act on. A forecast of 1 is the severe
/// threshold, so it counts as moderate early. Moderate heat with a forecast
/// well below severe means the phone is cooling down and the status has yet to
/// follow, so it counts as light. Stops are never relaxed,
/// a missing status stays missing, and without a forecast nothing changes.
pub fn level(status: Option<i32>, forecast: Option<f32>) -> Option<i32> {
    status.map(|actual| match forecast {
        Some(h) if h >= 1. => actual.max(2),
        Some(h) if h < CLOSE_TO_SEVERE && actual == 2 => 1,
        _ => actual,
    })
}

/// How far a request should narrow to stay below severe, where it would stop.
/// On SM7635 moderate and severe are one degree apart. Three decode threads
/// kept warming there, two held the temperature for 5% of the decode speed.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord)]
pub enum Pace {
    #[default]
    Full,
    /// Half the threads for decode.
    Decode,
    /// Half the threads for prompts as well.
    All,
}

impl Pace {
    /// Tighten at once, relax only after some cooling. A missing forecast
    /// keeps the current pace.
    pub fn next(self, forecast: Option<f32>) -> Self {
        match forecast {
            None => self,
            Some(h) if h >= 0.99 => Self::All,
            Some(h) if h >= 0.98 => self.max(Self::Decode),
            Some(h) if h >= 0.97 => self.min(Self::Decode),
            Some(_) => Self::Full,
        }
    }

    /// Thread ceiling for a phase of a request allowed `threads` in total.
    pub fn ceiling(self, threads: usize, decode: bool) -> usize {
        if self == Self::All || (decode && self == Self::Decode) {
            threads.div_ceil(2)
        } else {
            threads
        }
    }
}

impl Monitor {
    /// Fresh status adjusted by the forecast, see [`level`].
    pub fn level(&mut self) -> Option<i32> {
        level(self.status(), self.forecast())
    }

    /// Ten-second forecast. Older Android versions and unavailable sensors return None.
    pub fn forecast(&self) -> Option<f32> {
        #[cfg(target_os = "android")]
        {
            let manager = self.manager?;
            // SAFETY: API 31+ function from android/thermal.h, dynamically
            // resolved because this library also supports API 30.
            unsafe {
                let p = NonNull::new(libc::dlsym(
                    libc::RTLD_DEFAULT,
                    c"AThermal_getThermalHeadroom".as_ptr(),
                ))?;
                let get = std::mem::transmute::<
                    *mut c_void,
                    unsafe extern "C" fn(*mut c_void, i32) -> f32,
                >(p.as_ptr());
                let value = get(manager.as_ptr(), 10);
                (value.is_finite() && value >= 0.).then_some(value)
            }
        }
        #[cfg(not(target_os = "android"))]
        None
    }

    /// Returns Android's NONE (0) through SHUTDOWN (6) or None on error.
    #[cfg(target_os = "android")]
    pub fn status(&mut self) -> Option<i32> {
        let manager = self.manager?;
        // SAFETY: the owned handle is live until Drop.
        valid_status(unsafe { AThermal_getCurrentThermalStatus(manager.as_ptr()) })
    }

    #[cfg(not(target_os = "android"))]
    pub fn status(&mut self) -> Option<i32> {
        None
    }
}

#[cfg(target_os = "android")]
impl Drop for Monitor {
    fn drop(&mut self) {
        if let Some(manager) = self.manager.take() {
            // SAFETY: this is the sole owner and release is paired with acquisition.
            unsafe { AThermal_releaseManager(manager.as_ptr()) }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn distinguish_missing_status_from_known_levels() {
        assert_eq!(valid_status(-1), None);
        assert_eq!(valid_status(7), None);
        for level in 0..=6 {
            assert_eq!(valid_status(level), Some(level));
        }
        #[cfg(not(target_os = "android"))]
        assert_eq!(Monitor::default().status(), None);
    }

    #[test]
    fn forecast_never_relaxes_a_stop() {
        assert_eq!(level(None, Some(1.2)), None);
        assert_eq!(level(Some(0), Some(1.)), Some(2));
        assert_eq!(level(Some(3), Some(1.)), Some(3));
        assert_eq!(level(Some(1), None), Some(1));
    }

    #[test]
    fn moderate_heat_keeps_its_width_while_severe_is_far() {
        assert_eq!(level(Some(2), Some(0.9)), Some(1));
        assert_eq!(level(Some(2), Some(0.96)), Some(1));
        assert_eq!(level(Some(2), Some(0.97)), Some(2));
        assert_eq!(level(Some(2), Some(1.1)), Some(2));
        assert_eq!(level(Some(2), None), Some(2));
        for stop in 3..=6 {
            assert_eq!(level(Some(stop), Some(0.1)), Some(stop));
        }
    }

    #[test]
    fn pace_tightens_at_once_and_relaxes_after_cooling() {
        let mut pace = Pace::default();
        for (forecast, want) in [
            (Some(0.975), Pace::Full),
            (Some(0.98), Pace::Decode),
            (Some(0.973), Pace::Decode),
            (None, Pace::Decode),
            (Some(0.99), Pace::All),
            (Some(0.985), Pace::All),
            (Some(0.975), Pace::Decode),
            (Some(0.96), Pace::Full),
            (Some(1.2), Pace::All),
            (None, Pace::All),
        ] {
            pace = pace.next(forecast);
            assert_eq!(pace, want, "{forecast:?}");
        }
        assert_eq!(Pace::Full.ceiling(4, true), 4);
        assert_eq!(Pace::Decode.ceiling(4, true), 2);
        assert_eq!(Pace::Decode.ceiling(4, false), 4);
        assert_eq!(Pace::All.ceiling(4, false), 2);
        assert_eq!(Pace::All.ceiling(1, true), 1);
    }
}
