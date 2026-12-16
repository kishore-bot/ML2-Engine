//! Opt-in placement for known Qualcomm SoCs. Use the process mask and
//! measured clock limits. Never assume Linux core numbering or pin the caller.
use std::collections::BTreeMap;

fn property_matches(key: &std::ffi::CStr, check: impl FnOnce(&[u8]) -> bool) -> bool {
    #[cfg(target_os = "android")]
    {
        let mut value = [0u8; 92];
        // SAFETY: Android system properties are NUL-terminated and the
        // destination has PROP_VALUE_MAX bytes. The property name is static.
        let n = unsafe { libc::__system_property_get(key.as_ptr(), value.as_mut_ptr().cast()) };
        if n > 0 && (n as usize) < value.len() {
            return check(&value[..n as usize]);
        }
    }
    let _ = key;
    #[cfg(not(target_os = "android"))]
    let _ = check;
    false
}
fn matches_soc(check: fn(&[u8]) -> bool) -> bool {
    property_matches(c"ro.soc.model", check)
}

/// Public build identity for CPU tuning. No device serial or user identifier.
pub fn tuning_platform() -> Option<Vec<String>> {
    if !cfg!(target_os = "android") {
        let info = std::fs::read_to_string("/proc/cpuinfo").ok()?;
        let mut models: Vec<String> = info
            .lines()
            .filter_map(|s| {
                let (key, value) = s.split_once(':')?;
                matches!(
                    key.trim(),
                    "model name"
                        | "stepping"
                        | "microcode"
                        | "CPU implementer"
                        | "CPU part"
                        | "CPU variant"
                        | "CPU revision"
                        | "Features"
                        | "flags"
                )
                .then(|| format!("{}={}", key.trim(), value.trim()))
            })
            .collect();
        models.sort_unstable();
        return (!models.is_empty()).then_some(models);
    }
    let mut build = Vec::new();
    for key in [
        c"ro.soc.model",
        c"ro.product.model",
        c"ro.build.display.id",
        c"ro.vendor.build.version.incremental",
        c"ro.board.platform",
    ] {
        if !property_matches(key, |v| {
            build.push(String::from_utf8_lossy(v).into_owned());
            true
        }) {
            return None;
        }
    }
    Some(build)
}
/// Only reuse the offline CPU decision for this tested device build.
pub fn measured_cpu_route() -> bool {
    is_sm7635()
        && property_matches(c"ro.product.model", |v| v == b"A059P")
        && property_matches(c"ro.build.display.id", |v| v == b"C5.0-261106-1007")
        && property_matches(c"ro.vendor.build.version.incremental", |v| {
            v == b"2611061007"
        })
}
pub fn detected() -> bool {
    matches_soc(supported)
}
pub fn is_sm7635() -> bool {
    matches_soc(|soc| soc == b"SM7635")
}

fn supported(value: &[u8]) -> bool {
    matches!(
        value,
        b"SM7635"
            | b"SM7675"
            | b"SM7450"
            | b"SM7475"
            | b"SM8450"
            | b"SM8475"
            | b"SM8550"
            | b"SM8650"
            | b"SM8750"
    )
}

pub fn worker_order(eligible: &[u32], clocks: &BTreeMap<u32, u64>, workers: usize) -> Vec<u32> {
    if workers == 0
        || eligible
            .iter()
            .any(|id| clocks.get(id).copied().unwrap_or(0) == 0)
    {
        return Vec::new();
    }
    let mut ids = eligible.to_vec();
    ids.sort_unstable_by_key(|id| (std::cmp::Reverse(clocks[id]), *id));
    ids.dedup();
    if ids.len() <= workers {
        return Vec::new();
    }
    let floor = clocks[&ids[0]] * 4 / 5;
    ids.retain(|id| clocks[id] >= floor);
    // Leave one performance CPU available to the calling thread.
    if ids.len() <= workers {
        return Vec::new();
    }
    ids[1..=workers].to_vec()
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn respects_cpuset_and_width() {
        let clocks = BTreeMap::from([(7, 2500), (6, 2400), (5, 2400), (3, 1800), (1, 1700)]);
        assert!(supported(b"SM7635"));
        assert!(!supported(b"unknown"));
        assert_eq!(worker_order(&[1, 3, 5, 6, 7], &clocks, 2), vec![5, 6]);
        assert!(worker_order(&[1, 3, 5, 6], &clocks, 2).is_empty());
        assert!(worker_order(&[1, 3, 5, 6, 7, 8], &clocks, 2).is_empty());
        assert_eq!(worker_order(&[3, 6, 7], &clocks, 1), vec![6]);
    }
}
