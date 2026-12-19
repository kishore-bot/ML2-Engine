//! Device-condition plan: widths and repack budget for the next request.
//!
//! Pure: the caller samples the device and applies the result between requests,
//! never during one. Evidence on the target phone: decode is memory-bandwidth
//! bound, so 3 decode threads match 4. When hot or low on battery we therefore
//! drop to 3 decode threads and keep the fast cores otherwise.
//!
//! Thresholds below are FIRST GUESSES, to be tuned on the phone.
//!
//! | input                          | enter                    | leave                  | effect                              |
//! |--------------------------------|--------------------------|------------------------|-------------------------------------|
//! | thermal status (hot)           | >= 2 (moderate)          | <= 0 (1 keeps state)   | decode <= 3, prefill = threads - 1  |
//! | thermal status severe          | >= 3                     | same as hot            | decode <= 2                         |
//! | battery low (not charging)     | < 20 %, or power saver   | >= 30 % or charging    | decode <= 3, prefill = threads - 1  |
//! | battery critical (not charging)| < 10 %                   | >= 15 % or charging    | decode <= 2, prefill = half         |
//! | memory slack < 128 MiB         | available - reserve      | immediate              | decode <= half                      |
//! | repack budget                  | min(wanted, (slack - 384 MiB) / 2), shrinks first, immediately |                |
//!
//! Hysteresis: a restriction applies at once. A relaxation (more threads, a
//! larger repack budget) waits `HOLD_REQUESTS` requests after the last change,
//! and a larger repack budget also needs `max(64 MiB, 25 %)` of growth.
//! Unknown readings add no restriction. An explicit user setting always wins.

pub const HOLD_REQUESTS: u32 = 3;
const HOT_ENTER: i32 = 2;
const HOT_LEAVE: i32 = 0;
const SEVERE: i32 = 3;
const LOW_ENTER: u8 = 20;
const LOW_LEAVE: u8 = 30;
const CRITICAL_ENTER: u8 = 10;
const CRITICAL_LEAVE: u8 = 15;
const TIGHT_SLACK: u64 = 128 << 20;
const REPACK_HEADROOM: u64 = 384 << 20;
const MIB: u64 = 1 << 20;

/// What the caller could read. `None` means no reading and no restriction.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Device {
    pub thermal_status: Option<i32>,
    pub battery_percent: Option<u8>,
    pub charging: Option<bool>,
    pub power_saver: bool,
    pub available_bytes: Option<u64>,
}

/// Settings the user fixed by hand. They are never overridden.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Explicit {
    pub decode_threads: Option<usize>,
    pub repack_mib: Option<usize>,
    pub pin_each: Option<bool>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Hardware {
    pub threads: usize,
    pub reserve_bytes: u64,
    /// Repack budget wanted when memory allows. Zero means repack is not in use.
    pub repack_wanted_mib: usize,
    pub explicit: Explicit,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Plan {
    pub decode_threads: usize,
    pub prefill_threads: usize,
    /// None leaves the session's budget alone.
    pub repack_mib: Option<usize>,
    /// Only ever the user's explicit value. No adaptive rule has evidence yet.
    pub pin_each: Option<bool>,
    hot: bool,
    /// 0 normal, 1 low, 2 critical.
    battery: u8,
    held: u32,
}

impl Plan {
    /// The fixed behaviour: full width, nothing adaptive.
    pub fn today(hw: &Hardware) -> Self {
        let t = hw.threads.max(1);
        Self {
            decode_threads: hw.explicit.decode_threads.map_or(t, |n| n.clamp(1, t)),
            prefill_threads: t,
            repack_mib: hw.explicit.repack_mib,
            pin_each: hw.explicit.pin_each,
            hot: false,
            battery: 0,
            held: HOLD_REQUESTS,
        }
    }
}

pub fn choose_plan(device: Device, hw: &Hardware, previous: Option<Plan>) -> Plan {
    let t = hw.threads.max(1);
    let prev = previous.unwrap_or_else(|| Plan::today(hw));

    let hot = match device.thermal_status {
        Some(s) if s >= HOT_ENTER => true,
        Some(s) if s <= HOT_LEAVE => false,
        _ => prev.hot,
    };
    let severe = device.thermal_status.is_some_and(|s| s >= SEVERE);
    let mut battery = match (device.charging, device.battery_percent) {
        (Some(true), _) => 0,
        (_, Some(p)) if p < CRITICAL_ENTER => 2,
        (_, Some(p)) if prev.battery == 2 && p < CRITICAL_LEAVE => 2,
        (_, Some(p)) if p < LOW_ENTER => 1,
        (_, Some(p)) if prev.battery >= 1 && p < LOW_LEAVE => 1,
        (_, Some(_)) => 0,
        (_, None) => prev.battery,
    };
    if device.power_saver {
        battery = battery.max(1);
    }

    // Memory caps are hard: they apply on top of any hold.
    let slack = device
        .available_bytes
        .map(|a| a.saturating_sub(hw.reserve_bytes));
    let width_cap = match slack {
        Some(s) if s < TIGHT_SLACK => t.div_ceil(2),
        _ => t,
    };
    let repack_cap = slack.map(|s| (s.saturating_sub(REPACK_HEADROOM) / 2 / MIB) as usize);

    let mut decode = t;
    let mut prefill = t;
    if hot || battery == 1 {
        decode = decode.min(3);
        prefill = (t - 1).max(1);
    }
    if severe || battery == 2 {
        decode = decode.min(2);
        prefill = prefill.min(t.div_ceil(2));
    }
    let mut repack = hw.repack_wanted_mib;
    if let Some(cap) = repack_cap {
        repack = repack.min(cap);
    }

    let may_relax = prev.held >= HOLD_REQUESTS;
    if previous.is_some() {
        if decode > prev.decode_threads && !may_relax {
            decode = prev.decode_threads;
        }
        if prefill > prev.prefill_threads && !may_relax {
            prefill = prev.prefill_threads;
        }
        let old = prev.repack_mib.unwrap_or(0);
        if repack > old && (!may_relax || repack < old + (old / 4).max(64)) {
            repack = old;
        }
    }
    decode = decode.min(width_cap);
    prefill = prefill.min(width_cap);
    if let Some(cap) = repack_cap {
        repack = repack.min(cap);
    }

    if let Some(n) = hw.explicit.decode_threads {
        decode = n.clamp(1, t);
    }
    let repack_mib = match hw.explicit.repack_mib {
        Some(n) => Some(n),
        None if hw.repack_wanted_mib > 0 => Some(repack),
        None => None,
    };
    let same = previous.is_some_and(|p| {
        (p.decode_threads, p.prefill_threads, p.repack_mib) == (decode, prefill, repack_mib)
    });
    Plan {
        decode_threads: decode,
        prefill_threads: prefill,
        repack_mib,
        pin_each: hw.explicit.pin_each,
        hot,
        battery,
        held: if same {
            prev.held.saturating_add(1).min(HOLD_REQUESTS)
        } else {
            0
        },
    }
}

/// Battery percent and charging state from sysfs, when the platform lets us.
pub fn read_battery() -> (Option<u8>, Option<bool>) {
    let dir = "/sys/class/power_supply/battery/";
    let read = |f: &str| std::fs::read_to_string(format!("{dir}{f}")).ok();
    let percent = read("capacity").and_then(|s| s.trim().parse::<u8>().ok());
    // "Not charging" is a connected charger that has paused.
    let charging = read("status").map(|s| matches!(s.trim(), "Charging" | "Full" | "Not charging"));
    (percent, charging)
}

#[cfg(test)]
mod tests {
    use super::*;

    const GIB: u64 = 1 << 30;
    fn hw() -> Hardware {
        Hardware {
            threads: 4,
            reserve_bytes: 512 << 20,
            repack_wanted_mib: 0,
            explicit: Explicit::default(),
        }
    }
    fn dev(thermal: Option<i32>, battery: Option<u8>, charging: bool, mem: Option<u64>) -> Device {
        Device {
            thermal_status: thermal,
            battery_percent: battery,
            charging: Some(charging),
            power_saver: false,
            available_bytes: mem,
        }
    }

    #[test]
    fn default_equals_today() {
        let h = hw();
        let p = choose_plan(Device::default(), &h, None);
        assert_eq!((p.decode_threads, p.prefill_threads), (4, 4));
        assert_eq!((p.repack_mib, p.pin_each), (None, None));
        // Healthy readings change nothing either.
        let p = choose_plan(dev(Some(0), Some(80), false, Some(4 * GIB)), &h, None);
        assert_eq!(
            (p.decode_threads, p.prefill_threads, p.repack_mib),
            (4, 4, None)
        );
    }

    #[test]
    fn condition_table() {
        // (thermal, battery, charging, available, decode, prefill)
        let rows = [
            (Some(0), Some(80), false, Some(4 * GIB), 4, 4),
            (Some(2), Some(80), false, Some(4 * GIB), 3, 3),
            (Some(3), Some(80), false, Some(4 * GIB), 2, 2),
            (Some(0), Some(15), false, Some(4 * GIB), 3, 3),
            (Some(0), Some(15), true, Some(4 * GIB), 4, 4),
            (Some(0), Some(5), false, Some(4 * GIB), 2, 2),
            (Some(0), Some(5), true, Some(4 * GIB), 4, 4),
            (
                Some(0),
                Some(80),
                false,
                Some((512 << 20) + (64 << 20)),
                2,
                2,
            ),
            (None, None, false, None, 4, 4),
        ];
        for (th, b, ch, mem, d, p) in rows {
            let plan = choose_plan(dev(th, b, ch, mem), &hw(), None);
            assert_eq!(
                (plan.decode_threads, plan.prefill_threads),
                (d, p),
                "{th:?} {b:?} {ch} {mem:?}"
            );
        }
    }

    #[test]
    fn hysteresis_holds_and_does_not_flap() {
        let h = hw();
        let hot = dev(Some(2), Some(80), false, Some(4 * GIB));
        let warm = dev(Some(1), Some(80), false, Some(4 * GIB));
        let cool = dev(Some(0), Some(80), false, Some(4 * GIB));
        let mut p = choose_plan(hot, &h, None);
        assert_eq!(p.decode_threads, 3);
        // Status 1 is inside the band: stays hot indefinitely.
        for _ in 0..10 {
            p = choose_plan(warm, &h, Some(p));
            assert_eq!(p.decode_threads, 3);
        }
        // Cool right after a change: relax only after the hold.
        let mut p = choose_plan(hot, &h, None);
        let seen: Vec<_> = (0..5)
            .map(|_| {
                p = choose_plan(cool, &h, Some(p));
                p.decode_threads
            })
            .collect();
        assert_eq!(seen, [3, 3, 3, 4, 4]);
        // Heat returns: restriction is immediate.
        assert_eq!(choose_plan(hot, &h, Some(p)).decode_threads, 3);
        // Battery band: 25 % keeps low once low, 30 % leaves.
        let mut b = choose_plan(dev(Some(0), Some(15), false, None), &h, None);
        b = choose_plan(dev(Some(0), Some(25), false, None), &h, Some(b));
        assert_eq!(b.battery, 1);
        b = choose_plan(dev(Some(0), Some(30), false, None), &h, Some(b));
        assert_eq!(b.battery, 0);
    }

    #[test]
    fn memory_cap_is_hard_and_shrinks_repack_first() {
        let mut h = hw();
        h.repack_wanted_mib = 1024;
        let reserve = h.reserve_bytes;
        let ample = choose_plan(dev(Some(0), None, true, Some(reserve + 4 * GIB)), &h, None);
        assert_eq!(ample.repack_mib, Some(1024));
        let mut prev = ample;
        for slack_mib in [3000u64, 1500, 800, 400, 100, 0] {
            let avail = reserve + (slack_mib << 20);
            let p = choose_plan(dev(Some(0), None, true, Some(avail)), &h, Some(prev));
            let cap = (slack_mib.saturating_sub(384) / 2) as usize;
            assert!(p.repack_mib.unwrap() <= cap.min(1024), "slack {slack_mib}");
            assert!(p.repack_mib.unwrap() as u64 * MIB <= avail - reserve);
            prev = p;
        }
        // Tight memory also halves the width, but repack went first.
        assert_eq!(prev.repack_mib, Some(0));
        assert_eq!(prev.decode_threads, 2);
    }

    #[test]
    fn repack_growth_needs_hold_and_margin() {
        let mut h = hw();
        h.repack_wanted_mib = 1024;
        let reserve = h.reserve_bytes;
        let at = |mib: u64| dev(Some(0), None, true, Some(reserve + (mib << 20)));
        let mut p = choose_plan(at(884), &h, None); // cap 250
        assert_eq!(p.repack_mib, Some(250));
        // Slightly more memory: held and below the margin, so unchanged.
        for _ in 0..6 {
            p = choose_plan(at(900), &h, Some(p));
            assert_eq!(p.repack_mib, Some(250));
        }
        // Much more memory: grows once the hold has passed.
        for _ in 0..HOLD_REQUESTS {
            p = choose_plan(at(3000), &h, Some(p));
        }
        assert!(p.repack_mib.unwrap() > 250);
    }

    #[test]
    fn explicit_settings_win() {
        let mut h = hw();
        h.explicit = Explicit {
            decode_threads: Some(4),
            repack_mib: Some(77),
            pin_each: Some(false),
        };
        let p = choose_plan(dev(Some(3), Some(5), false, Some(512 << 20)), &h, None);
        assert_eq!(
            (p.decode_threads, p.repack_mib, p.pin_each),
            (4, Some(77), Some(false))
        );
        // Out-of-range explicit decode is clamped to the budget.
        h.explicit.decode_threads = Some(9);
        assert_eq!(choose_plan(Device::default(), &h, None).decode_threads, 4);
    }

    #[test]
    fn deterministic_and_within_bounds() {
        let mut h = hw();
        h.repack_wanted_mib = 512;
        for threads in 1..=8 {
            h.threads = threads;
            for th in [None, Some(0), Some(1), Some(2), Some(3)] {
                for b in [None, Some(3), Some(12), Some(25), Some(90)] {
                    for mem in [None, Some(0), Some(600 << 20), Some(3 * GIB)] {
                        let d = dev(th, b, false, mem);
                        let a = choose_plan(d, &h, None);
                        assert_eq!(a, choose_plan(d, &h, None));
                        assert!((1..=threads).contains(&a.decode_threads));
                        assert!((1..=threads).contains(&a.prefill_threads));
                        let n = choose_plan(d, &h, Some(a));
                        assert!((1..=threads).contains(&n.decode_threads));
                    }
                }
            }
        }
    }
}
