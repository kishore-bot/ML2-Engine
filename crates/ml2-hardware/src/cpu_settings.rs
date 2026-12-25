//! Typed CPU execution settings, with where each value came from and why. None
//! of them changes an output bit, only speed.
//!
//! [`CpuSettings::default`] is fixed and reads no environment variable.
//! [`CpuSelection::automatic`] is opt-in and looks at hardware, never at device
//! names. Environment variables apply only through
//! [`CpuSelection::with_env_overrides`], the one place that reads them.

use crate::{affinity, topology};
use std::{collections::BTreeMap, ffi::OsString};

/// Threads used unless something else is asked for, and the most that
/// automatic selection asks for. Larger counts are not measured.
const DEFAULT_THREADS: usize = 4;
/// Most fast cores used together. SM7675 has five and decodes 8% faster with
/// all of them than with four, 12% at lowered clocks. More are not measured.
const FAST_THREADS: usize = 5;
const ATTENTION_MIN: usize = 2048;

/// Where worker threads may run. The calling thread is never pinned.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum CoreSet {
    /// Leave placement to the operating system.
    #[default]
    OsPlacement,
    /// Restrict workers to [`topology::pinnable_fast_cpus`]. Where that set is
    /// empty or the kernel refuses it, the OS still places them.
    FastCluster,
}

impl CoreSet {
    /// Stable name for reports.
    pub fn name(self) -> &'static str {
        match self {
            Self::OsPlacement => "os_placement",
            Self::FastCluster => "fast_cluster",
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CpuSettings {
    /// Threads per parallel step, calling thread included. 1 is serial.
    /// Variable: `ML_POOL_THREADS`.
    pub threads: usize,
    /// Variable: `ML_POOL_PIN`, nonzero for [`CoreSet::FastCluster`].
    pub core_set: CoreSet,
    /// Attention runs in parallel once queries times cached positions reaches
    /// this. Variable: `ML_POOL_ATTENTION_MIN`.
    pub attention_min: usize,
    /// Also split the weight rows of single-token projections and the output
    /// head across the workers. Variable: `ML_DECODE_SPLIT`, on only for `1`.
    pub decode_split: bool,
    /// Hand each weight row all its tokens at once. ARM64 with DOTPROD has a
    /// kernel for this with Q4_K and Q6_K. Variable: `ML_KQUANT_MULTI`, on
    /// only for `1`.
    pub multi_token_kernel: bool,
}

impl Default for CpuSettings {
    fn default() -> Self {
        Self {
            threads: std::thread::available_parallelism()
                .map_or(1, |n| n.get().min(DEFAULT_THREADS)),
            core_set: CoreSet::OsPlacement,
            attention_min: ATTENTION_MIN,
            decode_split: false,
            multi_token_kernel: false,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CpuSource {
    Default,
    Automatic,
    Measured,
    Environment,
    Caller,
}

impl CpuSource {
    pub fn name(self) -> &'static str {
        match self {
            Self::Default => "default",
            Self::Automatic => "automatic",
            Self::Measured => "measured",
            Self::Environment => "environment",
            Self::Caller => "caller",
        }
    }
}

/// One requested setting, for telemetry.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CpuChoice {
    pub name: &'static str,
    pub value: String,
    pub source: CpuSource,
    pub reason: String,
}

/// Settings together with why each was chosen. They are requests: a worker that
/// cannot be started or pinned only costs speed.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CpuSelection {
    settings: CpuSettings,
    // Source and reason, in the order of `NAMES`.
    why: [(CpuSource, String); 5],
}

const NAMES: [&str; 5] = [
    "threads",
    "core_set",
    "attention_min",
    "decode_split",
    "multi_token_kernel",
];

/// What automatic selection looks at.
#[derive(Clone, Debug, Default)]
pub struct CpuHardware {
    /// Cores this process may run on. Empty where unknown.
    pub eligible: Vec<u32>,
    /// Hardware clock limit of each core in kHz, where known.
    pub max_khz: BTreeMap<u32, u64>,
    /// Threads the standard library reports as available.
    pub available: usize,
    /// ARM64 DOTPROD, which the multi-token kernel needs.
    pub dotprod: bool,
}

impl CpuHardware {
    pub fn detect() -> Self {
        #[cfg(target_arch = "aarch64")]
        let dotprod = std::arch::is_aarch64_feature_detected!("dotprod");
        #[cfg(not(target_arch = "aarch64"))]
        let dotprod = false;
        let eligible = affinity::eligible_cpus();
        Self {
            max_khz: topology::max_khz(&eligible),
            eligible,
            available: std::thread::available_parallelism().map_or(1, |n| n.get()),
            dotprod,
        }
    }
}

impl From<CpuSettings> for CpuSelection {
    /// Settings the caller chose itself.
    fn from(settings: CpuSettings) -> Self {
        Self {
            settings,
            why: std::array::from_fn(|_| (CpuSource::Caller, "set by the caller".into())),
        }
    }
}

impl Default for CpuSelection {
    fn default() -> Self {
        let why = [
            "available parallelism, at most 4",
            "no pinning",
            "fixed threshold",
            "off until measured on a phone",
            "off until measured on a phone",
        ];
        Self {
            settings: CpuSettings::default(),
            why: why.map(|reason| (CpuSource::Default, reason.into())),
        }
    }
}

impl CpuSelection {
    pub fn settings(&self) -> CpuSettings {
        self.settings
    }

    /// Every setting with its value, source and reason.
    pub fn choices(&self) -> Vec<CpuChoice> {
        let s = self.settings;
        let values = [
            s.threads.to_string(),
            s.core_set.name().into(),
            s.attention_min.to_string(),
            s.decode_split.to_string(),
            s.multi_token_kernel.to_string(),
        ];
        NAMES
            .into_iter()
            .zip(values)
            .zip(&self.why)
            .map(|((name, value), (source, reason))| CpuChoice {
                name,
                value,
                source: *source,
                reason: reason.clone(),
            })
            .collect()
    }

    /// Settings selected from a verified benchmark for the current request.
    pub fn measured(settings: CpuSettings) -> Self {
        Self {
            settings,
            why: std::array::from_fn(|_| {
                (CpuSource::Measured, "matched a verified CPU profile".into())
            }),
        }
    }

    /// Thread count and core set for this machine. Opt-in and not benchmarked.
    /// Decode split and the multi-token kernel stay off.
    pub fn automatic() -> Self {
        Self::automatic_for(&CpuHardware::detect())
    }

    pub fn automatic_for(hardware: &CpuHardware) -> Self {
        let mut out = Self::default();
        let cap = hardware.available.clamp(1, DEFAULT_THREADS);
        let known = !hardware.eligible.is_empty()
            && hardware
                .eligible
                .iter()
                .all(|id| hardware.max_khz.contains_key(id));
        let fast = topology::pinnable_fast_cpus(&hardware.eligible, &hardware.max_khz);
        let (threads, core_set, threads_why, core_why) = if !known {
            (
                cap,
                CoreSet::OsPlacement,
                "core clocks unknown, available parallelism at most 4".to_owned(),
                "core clocks unknown".to_owned(),
            )
        } else if fast.len() >= 2 {
            (
                fast.len().min(hardware.available.clamp(1, FAST_THREADS)),
                CoreSet::FastCluster,
                format!("{} fast cores, at most 5", fast.len()),
                format!("slower cores excluded, fast cores {fast:?}"),
            )
        } else {
            let why = if fast.is_empty() {
                "all eligible cores have similar clocks"
            } else {
                "only one fast core, too few to pin to"
            };
            (
                cap,
                CoreSet::OsPlacement,
                "available parallelism, at most 4".to_owned(),
                why.to_owned(),
            )
        };
        out.settings.threads = threads;
        out.settings.core_set = core_set;
        out.why[0] = (CpuSource::Automatic, threads_why);
        out.why[1] = (CpuSource::Automatic, core_why);
        let kernel = if hardware.dotprod {
            "DOTPROD present, but off until measured on a phone"
        } else {
            "no DOTPROD, so no multi-token kernel on this machine"
        };
        out.why[4] = (CpuSource::Automatic, kernel.into());
        out
    }

    /// Apply the variables named on the [`CpuSettings`] fields. This is the
    /// only place that reads them. Unset variables change nothing.
    pub fn with_env_overrides(self) -> Result<Self, String> {
        self.with_overrides(|name| std::env::var_os(name))
    }

    fn with_overrides(mut self, get: impl Fn(&str) -> Option<OsString>) -> Result<Self, String> {
        let number = |name: &str| {
            get(name)
                .map(|v| {
                    v.to_str()
                        .and_then(|v| v.parse::<usize>().ok())
                        .ok_or_else(|| format!("invalid {name}"))
                })
                .transpose()
        };
        let flag = |name: &str| get(name).map(|v| v == "1");
        let set = [
            ("ML_POOL_THREADS", {
                let v = number("ML_POOL_THREADS")?;
                v.inspect(|&v| self.settings.threads = v).is_some()
            }),
            ("ML_POOL_PIN", {
                let v = number("ML_POOL_PIN")?;
                v.inspect(|&v| {
                    self.settings.core_set = if v == 0 {
                        CoreSet::OsPlacement
                    } else {
                        CoreSet::FastCluster
                    };
                })
                .is_some()
            }),
            ("ML_POOL_ATTENTION_MIN", {
                let v = number("ML_POOL_ATTENTION_MIN")?;
                v.inspect(|&v| self.settings.attention_min = v).is_some()
            }),
            ("ML_DECODE_SPLIT", {
                let v = flag("ML_DECODE_SPLIT");
                v.inspect(|&v| self.settings.decode_split = v).is_some()
            }),
            ("ML_KQUANT_MULTI", {
                let v = flag("ML_KQUANT_MULTI");
                v.inspect(|&v| self.settings.multi_token_kernel = v)
                    .is_some()
            }),
        ];
        for (why, (variable, present)) in self.why.iter_mut().zip(set) {
            if present {
                *why = (CpuSource::Environment, format!("{variable} is set"));
            }
        }
        Ok(self)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn hardware(clocks: &[u64], available: usize) -> CpuHardware {
        CpuHardware {
            eligible: (0..clocks.len() as u32).collect(),
            max_khz: (0..).zip(clocks.iter().copied()).collect(),
            available,
            dotprod: true,
        }
    }

    fn chosen(hardware: &CpuHardware) -> (usize, CoreSet) {
        let s = CpuSelection::automatic_for(hardware).settings();
        assert!(!s.decode_split && !s.multi_token_kernel);
        assert_eq!(s.attention_min, CpuSettings::default().attention_min);
        (s.threads, s.core_set)
    }

    #[test]
    fn automatic_follows_the_clusters_not_the_core_count() {
        use CoreSet::{FastCluster, OsPlacement};
        let four_four = [1800, 1800, 1800, 1800, 2500, 2500, 2500, 2500];
        assert_eq!(chosen(&hardware(&four_four, 8)), (4, FastCluster));
        assert_eq!(
            chosen(&hardware(&[1800, 1800, 2800, 2800], 4)),
            (2, FastCluster)
        );
        let three_five = [1900, 1900, 1900, 2600, 2600, 2600, 2600, 2800];
        assert_eq!(chosen(&hardware(&three_five, 8)), (5, FastCluster));
        assert_eq!(chosen(&hardware(&three_five, 3)), (3, FastCluster));
        let two_six = [2300, 2300, 3000, 3000, 3200, 3200, 3200, 3300];
        assert_eq!(chosen(&hardware(&two_six, 8)), (5, FastCluster));
        // One prime core is too few to pin to.
        assert_eq!(
            chosen(&hardware(&[1800, 1800, 1800, 3000], 4)),
            (4, OsPlacement)
        );
        assert_eq!(chosen(&hardware(&[3000; 8], 8)), (4, OsPlacement));
        assert_eq!(chosen(&hardware(&[3000; 2], 2)), (2, OsPlacement));
        // A missing clock or an unknown affinity mask never pins.
        let mut partial = hardware(&four_four, 8);
        partial.max_khz.remove(&0);
        assert_eq!(chosen(&partial), (4, OsPlacement));
        assert_eq!(chosen(&CpuHardware::default()), (1, OsPlacement));
    }

    #[test]
    fn environment_overrides_only_what_is_set() {
        let none = CpuSelection::default().with_overrides(|_| None).unwrap();
        assert_eq!(none, CpuSelection::default());
        let some = CpuSelection::default()
            .with_overrides(|name| match name {
                "ML_POOL_THREADS" => Some("2".into()),
                "ML_POOL_PIN" => Some("1".into()),
                "ML_DECODE_SPLIT" => Some("1".into()),
                "ML_KQUANT_MULTI" => Some("yes".into()),
                _ => None,
            })
            .unwrap();
        let s = some.settings();
        assert_eq!((s.threads, s.core_set), (2, CoreSet::FastCluster));
        assert!(s.decode_split && !s.multi_token_kernel);
        let sources: Vec<_> = some.choices().iter().map(|c| c.source).collect();
        use CpuSource::{Default as D, Environment as E};
        assert_eq!(sources, [E, E, D, E, E]);
        for name in ["ML_POOL_THREADS", "ML_POOL_PIN", "ML_POOL_ATTENTION_MIN"] {
            let bad = CpuSelection::default().with_overrides(|n| (n == name).then(|| "x".into()));
            assert_eq!(bad, Err(format!("invalid {name}")));
        }
    }
}
