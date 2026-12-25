//! Bounded CPU execution budgets from independent memory and Android thermal samples.
#![forbid(unsafe_code)]

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Budget {
    pub threads: usize,
    pub batch: usize,
}

#[derive(Default, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
enum Level {
    #[default]
    Normal,
    Light,
    Limited,
    Stop,
}

#[derive(Default)]
struct Limit {
    current: Level,
    recovery: Option<Level>,
}

impl Limit {
    // Tighten immediately. Both consecutive samples must justify a relaxation.
    fn update(&mut self, sample: Option<Level>) {
        let prior = self.recovery.take();
        if let Some(next) = sample {
            if next >= self.current {
                self.current = next;
            } else if let Some(previous) = prior {
                self.current = next.max(previous);
            } else {
                self.recovery = Some(next);
            }
        }
    }
}

pub struct Governor {
    base: Budget,
    reserve: u64,
    thermal: Limit,
    memory: Limit,
}

impl Governor {
    /// Active restrictions after hysteresis. A low reading alone need not
    /// clear a restriction from the previous sample.
    pub fn restrictions(&self) -> &'static str {
        match (self.thermal.current, self.memory.current) {
            (Level::Normal, Level::Normal) => "none",
            (Level::Normal, _) => "memory",
            (_, Level::Normal) => "thermal",
            _ => "thermal+memory",
        }
    }

    pub fn new(base: Budget, reserve_bytes: u64) -> Self {
        Self {
            base,
            reserve: reserve_bytes,
            thermal: Limit::default(),
            memory: Limit::default(),
        }
    }

    /// Supply at most one fresh sample per second. Preserve this governor between
    /// requests so missing readings cannot silently reset a previous stop.
    pub fn observe(
        &mut self,
        status: Option<i32>,
        available_bytes: Option<u64>,
    ) -> Result<Budget, &'static str> {
        let Budget { threads, batch } = self.base;
        if threads == 0 || batch == 0 {
            return Err("CPU budgets must be positive");
        }
        self.thermal.update(match status {
            Some(0) => Some(Level::Normal),
            Some(1) => Some(Level::Light),
            Some(2) => Some(Level::Limited),
            Some(3..) => Some(Level::Stop),
            _ => None,
        });
        let was_limited = self.memory.current >= Level::Limited;
        self.memory.update(available_bytes.map(|free| {
            let Some(slack) = free.checked_sub(self.reserve) else {
                return Level::Stop;
            };
            // Leave room for concurrent allocations. Require extra slack on recovery.
            if slack < (128 << 20) || (was_limited && slack < (256 << 20)) {
                Level::Limited
            } else {
                Level::Normal
            }
        }));
        if self.thermal.current == Level::Stop {
            return Err("Android thermal stop");
        }
        if self.memory.current == Level::Stop {
            return Err("memory below reserve");
        }
        let mut budget = match self.thermal.current {
            Level::Limited => Budget {
                threads: (threads - threads.div_ceil(4)).max(1),
                batch: (batch / 2).max(1),
            },
            Level::Light => Budget {
                batch: (batch - batch.div_ceil(4)).max(1),
                threads,
            },
            _ => self.base,
        };
        if self.memory.current == Level::Limited {
            budget.threads = budget.threads.min(threads.div_ceil(2));
            budget.batch = budget.batch.min(batch.div_ceil(4));
        }
        Ok(budget)
    }
}

#[derive(Clone, Copy, Debug, Default)]
pub struct SystemMemory {
    /// Usable RAM reported by the kernel.
    pub total_bytes: Option<u64>,
    /// The kernel's estimate of RAM available for new work.
    pub available_bytes: Option<u64>,
}

/// A snapshot of Linux or Android RAM from /proc/meminfo.
pub fn system_memory() -> SystemMemory {
    #[cfg(any(target_os = "linux", target_os = "android"))]
    {
        std::fs::read_to_string("/proc/meminfo")
            .ok()
            .map_or_else(SystemMemory::default, |text| SystemMemory {
                total_bytes: parse_memory_field(&text, "MemTotal:"),
                available_bytes: parse_memory_field(&text, "MemAvailable:"),
            })
    }
    #[cfg(not(any(target_os = "linux", target_os = "android")))]
    {
        SystemMemory::default()
    }
}

/// Linux MemAvailable is an estimate, not an allocation guarantee.
pub fn available_memory() -> Option<u64> {
    system_memory().available_bytes
}

#[cfg(any(target_os = "linux", target_os = "android", test))]
fn parse_memory_field(text: &str, field: &str) -> Option<u64> {
    let mut parts = text
        .lines()
        .find_map(|s| s.strip_prefix(field))?
        .split_whitespace();
    let kib = parts.next()?.parse::<u64>().ok()?;
    if parts.next()? != "kB" || parts.next().is_some() {
        return None;
    }
    kib.checked_mul(1024)
}

#[cfg(test)]
mod tests {
    use super::*;
    const BASE: Budget = Budget {
        threads: 4,
        batch: 32,
    };
    #[test]
    fn thermal_stop_requires_two_fresh_lower_readings() {
        let mut g = Governor::new(BASE, 0);
        assert!(g.observe(Some(3), None).is_err());
        assert!(g.observe(Some(0), None).is_err());
        assert!(g.observe(Some(-1), None).is_err());
        assert!(g.observe(Some(0), None).is_err());
        assert_eq!(g.observe(Some(2), None).unwrap().threads, 3);
        assert_eq!(g.observe(None, None).unwrap().batch, 16);
    }

    #[test]
    fn memory_and_heat_recover_independently() {
        let mut g = Governor::new(BASE, 512 << 20);
        assert!(g.observe(Some(2), Some(1)).is_err());
        assert_eq!(g.restrictions(), "thermal+memory");
        assert!(g.observe(None, Some(600 << 20)).is_err());
        assert_eq!(
            g.observe(None, Some(700 << 20)).unwrap(),
            Budget {
                threads: 2,
                batch: 8
            }
        );
        assert_eq!(g.observe(None, Some(800 << 20)).unwrap().batch, 8);
        assert_eq!(g.observe(None, Some(800 << 20)).unwrap().batch, 16);
        assert_eq!(g.restrictions(), "thermal");
        g.observe(Some(0), None).unwrap();
        assert_eq!(g.observe(Some(0), None), Ok(BASE));
        assert_eq!(g.restrictions(), "none");
    }

    #[test]
    fn never_exceed_tiny_budget() {
        let base = Budget {
            threads: 1,
            batch: 1,
        };
        assert_eq!(Governor::new(base, 0).observe(Some(2), Some(1)), Ok(base));
        assert!(
            Governor::new(BASE, u64::MAX)
                .observe(None, Some(0))
                .is_err()
        );
    }

    #[test]
    fn parse_memory_field_rejects_invalid_units_and_overflow() {
        assert_eq!(
            parse_memory_field("MemFree: 50 kB\nMemAvailable: 4 kB", "MemAvailable:"),
            Some(4096)
        );
        assert_eq!(
            parse_memory_field("MemTotal: 8 kB\nMemAvailable: 4 kB", "MemTotal:"),
            Some(8192)
        );
        assert_eq!(
            parse_memory_field("MemAvailable: 8 MB", "MemAvailable:"),
            None
        );
        assert_eq!(
            parse_memory_field("MemAvailable: 18446744073709551615 kB", "MemAvailable:"),
            None
        );
    }
}
