//! Apply a CPU mask only on a thread this process created for inference.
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
        if libc::sched_setaffinity(0, bytes, &requested) != 0
            || libc::sched_getaffinity(0, bytes, &mut allowed) != 0
        {
            return Err(std::io::Error::last_os_error().to_string());
        }
        if ids
            .iter()
            .any(|&id| !libc::CPU_ISSET(id as usize, &allowed))
        {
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
