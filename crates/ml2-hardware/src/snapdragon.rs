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

/// The SoC label reported by Android, including any part suffix.
pub fn soc_model() -> Option<String> {
    let mut model = None;
    property_matches(c"ro.soc.model", |value| {
        model = std::str::from_utf8(value).ok().map(str::to_owned);
        model.is_some()
    });
    model
}

/// Marketing name and nominal GPU for a reported Snapdragon mobile part.
/// KGSL still has to identify the actual GPU before any submission.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Platform {
    pub series: u8,
    pub platform: &'static str,
    pub adreno: &'static str,
}

pub fn platform(model: &str) -> Option<Platform> {
    modern_platform(model).or_else(|| legacy_7(model))
}

fn legacy_7(model: &str) -> Option<Platform> {
    let (platform, adreno) = match model {
        "SDM710" => ("710", "616"),
        "SDM712" => ("712", "616"),
        "SM7125" => ("720G", "618"),
        "SM7150" => ("730 / 730G / 732G", "618"),
        "SM7150-AA" => ("730", "618"),
        "SM7150-AB" => ("730G", "618"),
        "SM7150-AC" => ("732G", "618"),
        "SM7225" => ("750G", "619"),
        "SM7250" => ("765 / 765G / 768G", "620"),
        "SM7250-AA" => ("765", "620"),
        "SM7250-AB" => ("765G", "620"),
        "SM7250-AC" => ("768G", "620"),
        "SM7325" => ("778G / 778G+ / 782G", "642L"),
        "SM7325-AE" => ("778G+", "642L"),
        "SM7325-AF" => ("782G", "642L"),
        "SM7350" | "SM7350-AB" => ("780G", "642"),
        _ => return None,
    };
    Some(Platform {
        series: 7,
        platform,
        adreno,
    })
}

fn modern_platform(model: &str) -> Option<Platform> {
    let (series, platform, adreno) = match model {
        "SM7450" | "SM7450-AB" => (7, "7 Gen 1", "644"),
        "SM7475" | "SM7475-AB" => (7, "7+ Gen 2", "725"),
        "SM7435" | "SM7435-AB" => (7, "7s Gen 2", "710"),
        "SM7550" | "SM7550-AB" => (7, "7 Gen 3", "720"),
        "SM7675" | "SM7675-AB" => (7, "7+ Gen 3", "732"),
        "SM7635" => (7, "7s Gen 3 / 7s Gen 4", "810"),
        "SM7635-AC" => (7, "7s Gen 4", "810"),
        "SM7750" | "SM7750-AB" => (7, "7 Gen 4", "722"),
        "SM8450" => (8, "8 Gen 1", "730"),
        "SM8475" => (8, "8+ Gen 1", "730"),
        "SM8425" => (8, "8+ Gen 1 4G", "730"),
        "SM8550" | "SM8550-AB" | "SM8550-AC" => (8, "8 Gen 2", "740"),
        "SM8635" => (8, "8s Gen 3", "735"),
        "SM8650" | "SM8650-AA" | "SM8650-AB" | "SM8650-AC" | "SM8650-Q-AA" | "SM8650-Q-AB" => {
            (8, "8 Gen 3", "750")
        }
        "SM8735" => (8, "8s Gen 4", "825"),
        "SM8750" | "SM8750-AB" | "SM8750-AC" | "SM8750-3-AB" => (8, "8 Elite", "830"),
        "SM8845" => (8, "8 Gen 5", "829"),
        "SM8850" | "SM8850-AC" | "SM8850-5-AC" | "SM8850-1-AD" | "SM8850-1-AB" => {
            (8, "8 Elite Gen 5", "840")
        }
        "SM8950" => (8, "8 Elite Gen 6", "845"),
        "SM8975" => (8, "8 Elite Extreme Gen 6", "850"),
        _ => return None,
    };
    Some(Platform {
        series,
        platform,
        adreno,
    })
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

/// Worker placement is offered on the numbered generations (7 Gen 1, 8 Gen 1
/// and later) only.
fn supported(value: &[u8]) -> bool {
    std::str::from_utf8(value)
        .ok()
        .and_then(modern_platform)
        .is_some()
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
    let floor = super::topology::fast_floor(clocks[&ids[0]]);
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
    fn keeps_ambiguous_family_ids_and_rejects_unknown_suffixes() {
        assert_eq!(platform("SM7635").unwrap().platform, "7s Gen 3 / 7s Gen 4");
        assert_eq!(platform("SM7635-AC").unwrap().platform, "7s Gen 4");
        assert_eq!(platform("SM7675-AB").unwrap().adreno, "732");
        assert_eq!(platform("SM7325-AF").unwrap().platform, "782G");
        assert_eq!(platform("SM8650-Q-AB").unwrap().series, 8);
        assert_eq!(platform("SM8850-5-AC").unwrap().platform, "8 Elite Gen 5");
        assert_eq!(platform("SM8975").unwrap().adreno, "850");
        assert!(platform("SM7635-XYZ").is_none());
        assert!(platform("SM6375").is_none());
        assert!(!supported(b"SM7325-AF"));
        assert!(supported(b"SM7750-AB"));
        assert!(supported(b"SM8950"));
        assert!(!supported(b"SM7635-XYZ"));
    }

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
