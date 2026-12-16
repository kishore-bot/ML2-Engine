//! Optional Android 13+ performance hints. Link dynamically to retain API 30 support.
#[cfg(target_os = "android")]
mod android {
    use std::{ffi::c_void, ptr::NonNull, time::Duration};
    type Handle = *mut c_void;
    type Report = unsafe extern "C" fn(Handle, i64) -> i32;
    type Close = unsafe extern "C" fn(Handle);
    pub fn tid() -> i32 {
        // SAFETY: gettid has no preconditions.
        unsafe { libc::gettid() }
    }
    pub struct Session {
        raw: NonNull<c_void>,
        report: Report,
        close: Close,
    }
    impl Session {
        pub fn start(workers: &[i32], target: i64) -> Option<Self> {
            if target <= 0 {
                return None;
            }
            let mut ids = workers.to_vec();
            ids.push(tid());
            // SAFETY: resolve only documented C signatures from the linked Android
            // library. Android copies the current process's thread IDs during creation.
            unsafe {
                macro_rules! api {
                    ($name:literal, $ty:ty) => {{
                        let p = NonNull::new(libc::dlsym(libc::RTLD_DEFAULT, $name.as_ptr()))?;
                        std::mem::transmute::<Handle, $ty>(p.as_ptr())
                    }};
                }
                let manager = api!(
                    c"APerformanceHint_getManager",
                    unsafe extern "C" fn() -> Handle
                );
                let create = api!(
                    c"APerformanceHint_createSession",
                    unsafe extern "C" fn(Handle, *const i32, usize, i64) -> Handle
                );
                let report = api!(c"APerformanceHint_reportActualWorkDuration", Report);
                let close = api!(c"APerformanceHint_closeSession", Close);
                let m = NonNull::new(manager())?;
                let raw = NonNull::new(create(m.as_ptr(), ids.as_ptr(), ids.len(), target))?;
                Some(Self { raw, report, close })
            }
        }
        pub fn report(&mut self, duration: Duration) -> bool {
            let nanos = duration.as_nanos().clamp(1, i64::MAX as u128) as i64;
            // SAFETY: this handle is live until the sole owner drops it.
            unsafe { (self.report)(self.raw.as_ptr(), nanos) == 0 }
        }
    }
    impl Drop for Session {
        fn drop(&mut self) {
            // SAFETY: each non-null session is closed exactly once.
            unsafe { (self.close)(self.raw.as_ptr()) }
        }
    }
}
#[cfg(target_os = "android")]
pub use android::*;
#[cfg(not(target_os = "android"))]
pub fn tid() -> i32 {
    0
}
#[cfg(not(target_os = "android"))]
pub struct Session;
#[cfg(not(target_os = "android"))]
impl Session {
    pub fn start(_: &[i32], _: i64) -> Option<Self> {
        None
    }
    pub fn report(&mut self, _: std::time::Duration) -> bool {
        false
    }
}
