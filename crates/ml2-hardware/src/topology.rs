//! Core clusters from the process affinity mask and the kernel's per-core hardware limits.
use std::{collections::BTreeMap, fs, path::Path};

fn allowed(mask: &str, id: u32) -> bool {
    mask.trim().split(',').any(|span| {
        let (lo, hi) = span.split_once('-').unwrap_or((span, span));
        matches!((lo.parse::<u32>(), hi.parse::<u32>()), (Ok(lo), Ok(hi)) if lo <= id && id <= hi)
    })
}

/// Hardware clock limit of each allowed core, in kHz. Empty where unknown.
pub fn eligible_max_khz() -> BTreeMap<u32, u64> {
    let status = fs::read_to_string("/proc/self/status").unwrap_or_default();
    let mask = status
        .lines()
        .find_map(|s| s.strip_prefix("Cpus_allowed_list:"));
    let mut max_khz = BTreeMap::new();
    if let Ok(dirs) = fs::read_dir(Path::new("/sys/devices/system/cpu")) {
        for dir in dirs.flatten() {
            let name = dir.file_name();
            let Some(id) = name
                .to_str()
                .and_then(|n| n.strip_prefix("cpu"))
                .and_then(|n| n.parse::<u32>().ok())
            else {
                continue;
            };
            if !mask.is_some_and(|m| allowed(m, id)) {
                continue;
            }
            let speed = fs::read_to_string(dir.path().join("cpufreq/cpuinfo_max_freq"))
                .ok()
                .and_then(|s| s.trim().parse::<u64>().ok())
                .filter(|speed| *speed > 0);
            if let Some(speed) = speed {
                max_khz.insert(id, speed);
            }
        }
    }
    max_khz
}

/// Cores within a fifth of the highest clock: everything but the efficiency cores.
pub fn fast_cpus(max_khz: &BTreeMap<u32, u64>) -> Vec<u32> {
    let highest = max_khz.values().copied().max().unwrap_or(0);
    max_khz
        .iter()
        .filter(|&(_, &v)| v >= highest - highest / 5)
        .map(|(&id, _)| id)
        .collect()
}

/// The fast cores worker threads may be restricted to. Empty means leave
/// placement to the scheduler: an unknown clock, one cluster, or nothing to
/// intersect with.
pub fn pinnable_fast_cpus(eligible: &[u32], max_khz: &BTreeMap<u32, u64>) -> Vec<u32> {
    if eligible.iter().any(|id| !max_khz.contains_key(id)) {
        return Vec::new();
    }
    let mut fast = fast_cpus(max_khz);
    fast.retain(|id| eligible.contains(id));
    if fast.len() == eligible.len() {
        fast.clear();
    }
    fast
}

/// A distinct fast core for the caller and for each of `threads - 1` workers.
/// The caller gets the fastest, lowest id first, which `worker_order` leaves
/// free. `None` for a single thread, an unknown clock or too few fast cores.
pub fn distinct_fast_cpus(
    eligible: &[u32],
    max_khz: &BTreeMap<u32, u64>,
    threads: usize,
) -> Option<(u32, Vec<u32>)> {
    let workers = super::snapdragon::worker_order(eligible, max_khz, threads.checked_sub(1)?);
    if workers.is_empty() {
        return None;
    }
    let caller = eligible
        .iter()
        .copied()
        .min_by_key(|id| (std::cmp::Reverse(max_khz[id]), *id))?;
    Some((caller, workers))
}

// Some kernels omit the cache size attribute. Only derive a capacity if
// every geometry field is present. A partial description stays unknown.
fn cache_bytes(read: impl Fn(&str) -> Option<String>) -> Option<usize> {
    let bytes = if let Some(size) = read("size") {
        let kib = size.trim().strip_suffix('K')?.parse::<usize>().ok()?;
        kib.checked_mul(1024)?
    } else {
        [
            "coherency_line_size",
            "number_of_sets",
            "ways_of_associativity",
            "physical_line_partition",
        ]
        .into_iter()
        .try_fold(1usize, |total, name| {
            total.checked_mul(read(name)?.trim().parse::<usize>().ok()?)
        })?
    };
    (8192..=524288).contains(&bytes).then_some(bytes)
}

/// Smallest data or unified L1 reported for every CPU in the process mask.
/// A missing entry means the caller must use the portable panel size.
pub fn common_l1_bytes(cpus: &[u32]) -> Option<usize> {
    let mut smallest = None;
    for id in cpus {
        let dir = format!("/sys/devices/system/cpu/cpu{id}/cache");
        let bytes = fs::read_dir(dir).ok()?.flatten().find_map(|index| {
            let read = |key: &str| fs::read_to_string(index.path().join(key)).ok();
            if read("level")?.trim() != "1" || !matches!(read("type")?.trim(), "Data" | "Unified") {
                return None;
            }
            cache_bytes(read)
        })?;
        smallest = Some(smallest.map_or(bytes, |n: usize| n.min(bytes)));
    }
    smallest
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn missing_cache_size_needs_complete_valid_geometry() {
        let geometry = |key: &str| {
            Some(
                match key {
                    "coherency_line_size" | "number_of_sets" => "64",
                    "ways_of_associativity" => "8",
                    "physical_line_partition" => "1",
                    _ => return None,
                }
                .to_owned(),
            )
        };
        assert_eq!(cache_bytes(geometry), Some(32 * 1024));
        assert_eq!(
            cache_bytes(|k| (k == "size").then(|| "64K\n".to_owned())),
            Some(64 * 1024)
        );
        assert_eq!(
            cache_bytes(|k| if k == "coherency_line_size" {
                None
            } else {
                geometry(k)
            }),
            None
        );
        assert_eq!(
            cache_bytes(|k| if k == "number_of_sets" {
                Some(usize::MAX.to_string())
            } else {
                geometry(k)
            }),
            None
        );
        assert_eq!(cache_bytes(|_| None), None);
    }
    #[test]
    fn handles_affinity_holes_and_multiple_clusters() {
        assert!(allowed("0-2,5,7-9", 5));
        assert!(!allowed("0-2,5,7-9", 4));
        assert!(!allowed("oops,7-2", 4));
        let cores = [(0, 1000), (1, 1200), (5, 2400), (7, 2500)].into();
        assert_eq!(fast_cpus(&cores), [5, 7]);
        assert!(fast_cpus(&BTreeMap::new()).is_empty());
        assert_eq!(pinnable_fast_cpus(&[0, 1, 5, 7], &cores), [5, 7]);
        assert_eq!(pinnable_fast_cpus(&[0, 7], &cores), [7]);
        // One cluster, and an allowed core with an unknown clock.
        assert!(pinnable_fast_cpus(&[5, 7], &cores).is_empty());
        assert!(pinnable_fast_cpus(&[0, 2, 7], &cores).is_empty());
    }

    #[test]
    fn every_thread_gets_its_own_fast_core() {
        let mut clocks: BTreeMap<u32, u64> = (0..4).map(|id| (id, 1800)).collect();
        clocks.extend([(4, 2400), (5, 2400), (6, 2400), (7, 2500)]);
        let all: Vec<u32> = (0..8).collect();
        let each = |ids: &[u32], threads| distinct_fast_cpus(ids, &clocks, threads);
        assert_eq!(each(&all, 4), Some((7, vec![4, 5, 6])));
        assert_eq!(each(&all, 2), Some((7, vec![4])));
        assert_eq!(each(&all, 5), None);
        assert_eq!(each(&all, 1), None);
        assert_eq!(each(&all, 0), None);
        // A narrowed cpuset, with only fast cores or without the fastest.
        assert_eq!(each(&[4, 5, 6, 7], 4), Some((7, vec![4, 5, 6])));
        assert_eq!(each(&[0, 4, 6], 2), Some((4, vec![6])));
        assert_eq!(each(&[0, 1, 7], 2), None);
        assert_eq!(each(&[], 2), None);
        // An allowed core with an unknown clock.
        assert_eq!(each(&[4, 5, 9], 2), None);
    }
}
