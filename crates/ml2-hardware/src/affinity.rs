//! Apply a CPU mask on a thread this process created for inference, or for
//! the length of one scope on a borrowed thread.

/// Restrict the calling thread to the cores `ids`. An empty list changes nothing.
///
/// An error leaves the mask as it was.
#[cfg(any(target_os = "android", target_os = "linux"))]
pub fn restrict_current(ids: &[u32]) -> Result<(), String> {
    if ids.is_empty() {
        return Ok(());
    }
    let bytes = size_of::<libc::cpu_set_t>();
    // Both kernel calls operate on this thread (pid 0). The OS can further narrow its cpuset.
    unsafe {
        let mut allowed: libc::cpu_set_t = std::mem::zeroed();
        if libc::sched_getaffinity(0, bytes, &mut allowed) != 0 {
            return Err(std::io::Error::last_os_error().to_string());
        }
        let mut requested: libc::cpu_set_t = std::mem::zeroed();
        for &id in ids {
            let id = id as usize;
            if id >= bytes * 8 || !libc::CPU_ISSET(id, &allowed) {
                return Err("core outside allowed CPU set".into());
            }
            libc::CPU_SET(id, &mut requested);
        }
        if libc::sched_setaffinity(0, bytes, &requested) != 0 {
            return Err(std::io::Error::last_os_error().to_string());
        }
        let mut actual: libc::cpu_set_t = std::mem::zeroed();
        let read = libc::sched_getaffinity(0, bytes, &mut actual) == 0;
        let kept = read && ids.iter().all(|&id| libc::CPU_ISSET(id as usize, &actual));
        if !kept {
            libc::sched_setaffinity(0, bytes, &allowed);
            return Err("kernel narrowed requested CPU set".into());
        }
    }
    Ok(())
}
#[cfg(not(any(target_os = "android", target_os = "linux")))]
pub fn restrict_current(ids: &[u32]) -> Result<(), String> {
    if ids.is_empty() {
        Ok(())
    } else {
        Err("CPU affinity unavailable".into())
    }
}

/// The calling thread's mask from before [`pin_scoped`]. Dropping it restores
/// that mask, also while unwinding. It cannot move to another thread.
#[must_use]
pub struct Restore {
    #[cfg(any(target_os = "android", target_os = "linux"))]
    set: libc::cpu_set_t,
    _thread: std::marker::PhantomData<*const ()>,
}

/// Restrict the calling thread to one allowed core until the result is dropped.
/// An error leaves the mask as it was.
#[cfg(any(target_os = "android", target_os = "linux"))]
pub fn pin_scoped(id: u32) -> Result<Restore, String> {
    // SAFETY: the kernel fills the zeroed set for this thread (pid 0).
    let set = unsafe {
        let mut set: libc::cpu_set_t = std::mem::zeroed();
        if libc::sched_getaffinity(0, size_of::<libc::cpu_set_t>(), &mut set) != 0 {
            return Err(std::io::Error::last_os_error().to_string());
        }
        set
    };
    let restore = Restore {
        set,
        _thread: Default::default(),
    };
    restrict_current(&[id])?;
    Ok(restore)
}
#[cfg(not(any(target_os = "android", target_os = "linux")))]
pub fn pin_scoped(_id: u32) -> Result<Restore, String> {
    Err("CPU affinity unavailable".into())
}

#[cfg(any(target_os = "android", target_os = "linux"))]
impl Drop for Restore {
    fn drop(&mut self) {
        // Widening is not possible through `restrict_current`. A failure here
        // means the OS has since replaced the cpuset, which already moved us.
        // SAFETY: `set` was filled by the kernel for this same thread.
        unsafe {
            libc::sched_setaffinity(0, size_of::<libc::cpu_set_t>(), &self.set);
        }
    }
}

/// A fresh snapshot for choosing among previously qualified masks. Unknown permits only OS placement.
#[cfg(any(target_os = "android", target_os = "linux"))]
pub fn eligible_cpus() -> Vec<u32> {
    unsafe {
        let mut set: libc::cpu_set_t = std::mem::zeroed();
        let bytes = size_of::<libc::cpu_set_t>();
        if libc::sched_getaffinity(0, bytes, &mut set) != 0 {
            return Vec::new();
        }
        (0..bytes * 8)
            .filter(|&i| libc::CPU_ISSET(i, &set))
            .map(|i| i as u32)
            .collect()
    }
}
#[cfg(not(any(target_os = "android", target_os = "linux")))]
pub fn eligible_cpus() -> Vec<u32> {
    Vec::new()
}

#[cfg(all(test, any(target_os = "android", target_os = "linux")))]
mod tests {
    use super::*;

    #[test]
    fn scoped_pin_restores_the_mask_on_return_and_unwind() {
        std::thread::spawn(|| {
            let before = eligible_cpus();
            let core = before[0];
            let pin = pin_scoped(core).unwrap();
            assert_eq!(eligible_cpus(), [core]);
            drop(pin);
            assert_eq!(eligible_cpus(), before);
            let unwound = std::panic::catch_unwind(|| {
                let _pin = pin_scoped(core).unwrap();
                panic!("unwind");
            });
            assert!(unwound.is_err());
            assert_eq!(eligible_cpus(), before);
            assert!(pin_scoped(u32::MAX).is_err());
            assert_eq!(eligible_cpus(), before);
        })
        .join()
        .unwrap();
    }
}
