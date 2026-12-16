//! Process-wide upper bound for explicit ARM kernel dispatch. The CPU must
//! independently advertise each feature. A ceiling can only remove features.
use std::sync::OnceLock;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Capabilities {
    pub requested: &'static str,
    pub neon: bool,
    pub dotprod: bool,
    pub i8mm: bool,
    pub fallback: Option<&'static str>,
}

impl Capabilities {
    fn resolve(value: &str, neon: bool, dotprod: bool, i8mm: bool) -> Self {
        let requested = match value {
            "auto" => "auto",
            "neon" => "neon",
            "dotprod" => "dotprod",
            "i8mm" => "i8mm",
            _ => "invalid",
        };
        let dotprod = neon && dotprod && matches!(requested, "auto" | "dotprod" | "i8mm");
        let i8mm = neon && i8mm && matches!(requested, "auto" | "i8mm");
        let fallback = match requested {
            "invalid" => Some("invalid_arm_isa"),
            "auto" => None,
            _ if !neon => Some("no_neon"),
            "dotprod" if !dotprod => Some("no_dotprod"),
            "i8mm" if !i8mm => Some("no_i8mm"),
            _ => None,
        };
        Self {
            requested,
            neon,
            dotprod,
            i8mm,
            fallback,
        }
    }
}

/// Snapshot ML2_ARM_ISA once at first use. Run each ceiling in a new process.
#[inline]
pub fn capabilities() -> &'static Capabilities {
    static ISA: OnceLock<Capabilities> = OnceLock::new();
    ISA.get_or_init(|| {
        let requested = std::env::var_os("ML2_ARM_ISA").unwrap_or_else(|| "auto".into());
        #[cfg(target_arch = "aarch64")]
        let detected = (
            std::arch::is_aarch64_feature_detected!("neon"),
            std::arch::is_aarch64_feature_detected!("dotprod"),
            std::arch::is_aarch64_feature_detected!("i8mm"),
        );
        #[cfg(not(target_arch = "aarch64"))]
        let detected = (false, false, false);
        Capabilities::resolve(
            requested.to_str().unwrap_or_default(),
            detected.0,
            detected.1,
            detected.2,
        )
    })
}

#[cfg(test)]
mod tests {
    use super::Capabilities;

    #[test]
    fn ceiling_intersects_hardware_features_independently() {
        for bits in 0..8 {
            let neon = bits & 1 != 0;
            let dot = bits & 2 != 0;
            let mm = bits & 4 != 0;
            for mode in ["auto", "neon", "dotprod", "i8mm", "typo"] {
                let isa = Capabilities::resolve(mode, neon, dot, mm);
                assert_eq!(isa.neon, neon);
                assert_eq!(isa.dotprod, neon && dot && !matches!(mode, "neon" | "typo"));
                assert_eq!(isa.i8mm, neon && mm && matches!(mode, "auto" | "i8mm"));
                assert_eq!(
                    isa.fallback.is_some(),
                    match mode {
                        "auto" => false,
                        "neon" => !neon,
                        "dotprod" => !isa.dotprod,
                        "i8mm" => !isa.i8mm,
                        _ => true,
                    }
                );
            }
        }
    }
}
