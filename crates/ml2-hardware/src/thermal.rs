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

impl Monitor {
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
}
