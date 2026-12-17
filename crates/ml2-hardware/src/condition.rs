//! Device-condition policy. Pure: the caller samples the inputs. It can only
//! lower the requested width or refuse work. Runtime governors still apply.

/// Android thermal levels run from NONE (0) to SHUTDOWN (6).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Conditions {
    /// None means no reading and adds no restriction.
    pub thermal_status: Option<i32>,
    pub available_bytes: Option<u64>,
    pub power_saver: bool,
}

/// Thread ceiling in `1..=requested`, or the reason to refuse the model.
pub fn decide(
    requested: usize,
    reserve_bytes: u64,
    conditions: Conditions,
) -> Result<usize, &'static str> {
    let requested = requested.max(1);
    let half = requested.div_ceil(2);
    let mut threads = match conditions.thermal_status {
        Some(3..) => return Err("thermal status is severe or worse"),
        Some(2) => (requested - requested.div_ceil(4)).max(1),
        _ => requested,
    };
    if conditions.power_saver {
        threads = threads.min(half);
    }
    if let Some(available) = conditions.available_bytes {
        let Some(slack) = available.checked_sub(reserve_bytes) else {
            return Err("available memory is below the reserve");
        };
        if slack < (128 << 20) {
            threads = threads.min(half);
        }
    }
    Ok(threads)
}

#[cfg(test)]
mod tests {
    use super::*;
    const RESERVE: u64 = 512 << 20;

    fn at(thermal: Option<i32>, available: Option<u64>, power_saver: bool) -> Conditions {
        Conditions {
            thermal_status: thermal,
            available_bytes: available,
            power_saver,
        }
    }

    #[test]
    fn unknown_or_healthy_conditions_keep_the_request() {
        for c in [
            Conditions::default(),
            at(Some(0), Some(u64::MAX), false),
            at(Some(1), Some(RESERVE + (128 << 20)), false),
        ] {
            assert_eq!(decide(4, RESERVE, c), Ok(4));
        }
    }

    #[test]
    fn restrictions_only_lower_the_width() {
        for requested in 1..=64 {
            for power_saver in [false, true] {
                let mut last = requested;
                for thermal in 0..=2 {
                    let n = decide(requested, RESERVE, at(Some(thermal), None, power_saver));
                    let n = n.unwrap();
                    assert!((1..=last).contains(&n));
                    last = n;
                }
            }
        }
        assert_eq!(decide(4, RESERVE, at(Some(2), None, false)), Ok(3));
        assert_eq!(decide(4, RESERVE, at(None, None, true)), Ok(2));
        assert_eq!(decide(4, RESERVE, at(Some(2), Some(RESERVE), true)), Ok(2));
        assert_eq!(decide(4, RESERVE, at(None, Some(RESERVE), false)), Ok(2));
    }

    #[test]
    fn severe_heat_or_memory_below_reserve_refuses() {
        for thermal in 3..=6 {
            assert!(decide(4, RESERVE, at(Some(thermal), None, false)).is_err());
        }
        assert!(decide(4, RESERVE, at(None, Some(RESERVE - 1), false)).is_err());
    }
}
