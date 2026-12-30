//! Process-wide upper bound for explicit ARM kernel dispatch. The CPU must
//! independently advertise each feature. A ceiling can only remove features.
//!
//! Wide-SVE2 and SME2 execution are additionally gated behind
//! `ML2_ARM_EXPERIMENTAL=1` until validated on wide-SVE2 / SME2 silicon or QEMU.
use std::sync::OnceLock;

/// Raw hardware-advertised ARM64 features before applying `ML2_ARM_ISA` or
/// `ML2_ARM_EXPERIMENTAL`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct DetectedFeatures {
    pub neon: bool,
    pub dotprod: bool,
    pub i8mm: bool,
    pub fp16: bool,
    pub bf16: bool,
    pub sve: bool,
    pub sve2: bool,
    pub sme: bool,
    pub sme2: bool,
    pub sve_vl_bytes: usize,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Capabilities {
    pub requested: &'static str,
    pub neon: bool,
    pub dotprod: bool,
    pub i8mm: bool,
    pub fp16: bool,
    pub bf16: bool,
    pub sve: bool,
    pub sve2: bool,
    pub sme: bool,
    pub sme2: bool,
    pub sve_vl_bytes: usize,
    pub experimental_isa: bool,
    pub fallback: Option<&'static str>,
}

impl Capabilities {
    fn resolve(value: &str, detected: DetectedFeatures, experimental_isa: bool) -> Self {
        let requested = match value {
            "auto" => "auto",
            "neon" => "neon",
            "dotprod" => "dotprod",
            "i8mm" => "i8mm",
            "sve2" => "sve2",
            "sme2" => "sme2",
            _ => "invalid",
        };
        let neon = detected.neon;
        let dotprod = neon
            && detected.dotprod
            && matches!(requested, "auto" | "dotprod" | "i8mm" | "sve2" | "sme2");
        let i8mm = neon && detected.i8mm && matches!(requested, "auto" | "i8mm" | "sve2" | "sme2");
        let fp16 = neon && detected.fp16 && requested != "invalid";
        let bf16 = neon && detected.bf16 && requested != "invalid";
        let sve = neon && detected.sve && matches!(requested, "auto" | "sve2" | "sme2");
        let sve2 = sve && detected.sve2 && matches!(requested, "auto" | "sve2" | "sme2");
        let sme = neon && detected.sme && matches!(requested, "auto" | "sme2");
        let sme2 = sme && detected.sme2 && matches!(requested, "auto" | "sme2");
        let sve_vl_bytes = if sve { detected.sve_vl_bytes } else { 0 };
        let fallback = match requested {
            "invalid" => Some("invalid_arm_isa"),
            "auto" => None,
            _ if !neon => Some("no_neon"),
            "dotprod" if !dotprod => Some("no_dotprod"),
            "i8mm" if !i8mm => Some("no_i8mm"),
            "sve2" if !sve2 => Some("no_sve2"),
            "sme2" if !sme2 => Some("no_sme2"),
            _ => None,
        };
        Self {
            requested,
            neon,
            dotprod,
            i8mm,
            fp16,
            bf16,
            sve,
            sve2,
            sme,
            sme2,
            sve_vl_bytes,
            experimental_isa,
            fallback,
        }
    }

    /// True only when experimental ISA dispatch is opted in and hardware
    /// advertises SVE2 wider than 128 bits (16 bytes). 128-bit SVE2 offers no
    /// extra MAC width over NEON+I8MM.
    #[inline]
    pub fn wide_sve2_usable(&self) -> bool {
        self.experimental_isa && self.sve2 && self.sve_vl_bytes > 16
    }

    /// True only when experimental ISA dispatch is opted in and hardware/kernel
    /// advertise SME2.
    #[inline]
    pub fn sme2_usable(&self) -> bool {
        self.experimental_isa && self.sme2
    }
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "sve")]
unsafe fn query_sve_vl_bytes() -> usize {
    let vl: u64;
    // SAFETY: Caller verified `sve` hardware support before calling.
    unsafe {
        std::arch::asm!(
            "cntb {vl}",
            vl = out(reg) vl,
            options(pure, nomem, nostack, preserves_flags),
        );
    }
    vl as usize
}

#[cfg(all(
    target_arch = "aarch64",
    any(target_os = "linux", target_os = "android")
))]
fn detect_sme_hwcap() -> (bool, bool) {
    // From Linux uapi/linux/auxvec.h and arch/arm64/include/uapi/asm/hwcap.h.
    // rustc 1.100.1 gates `is_aarch64_feature_detected!("sme" | "sme2")` behind
    // unstable `stdarch_aarch64_feature_detection` (E0658), so query AT_HWCAP2 directly.
    const AT_HWCAP2: std::ffi::c_ulong = 26;
    const HWCAP2_SME: std::ffi::c_ulong = 1 << 23;
    const HWCAP2_SME2: std::ffi::c_ulong = 1 << 37;
    unsafe extern "C" {
        fn getauxval(kind: std::ffi::c_ulong) -> std::ffi::c_ulong;
    }
    // SAFETY: `getauxval` is provided by libc on Linux and Android and has no preconditions.
    let hwcap2 = unsafe { getauxval(AT_HWCAP2) };
    ((hwcap2 & HWCAP2_SME) != 0, (hwcap2 & HWCAP2_SME2) != 0)
}

#[cfg(not(all(
    target_arch = "aarch64",
    any(target_os = "linux", target_os = "android")
)))]
fn detect_sme_hwcap() -> (bool, bool) {
    (false, false)
}

/// Probe raw ARM64 CPU features without applying `ML2_ARM_ISA` or
/// `ML2_ARM_EXPERIMENTAL`.
pub fn detect_hardware() -> DetectedFeatures {
    #[cfg(target_arch = "aarch64")]
    {
        let sve = std::arch::is_aarch64_feature_detected!("sve");
        let (sme, sme2) = detect_sme_hwcap();
        let sve_vl_bytes = if sve {
            // SAFETY: Guarded by runtime `sve` feature check above.
            unsafe { query_sve_vl_bytes() }
        } else {
            0
        };
        DetectedFeatures {
            neon: std::arch::is_aarch64_feature_detected!("neon"),
            dotprod: std::arch::is_aarch64_feature_detected!("dotprod"),
            i8mm: std::arch::is_aarch64_feature_detected!("i8mm"),
            fp16: std::arch::is_aarch64_feature_detected!("fp16"),
            bf16: std::arch::is_aarch64_feature_detected!("bf16"),
            sve,
            sve2: std::arch::is_aarch64_feature_detected!("sve2"),
            sme,
            sme2,
            sve_vl_bytes,
        }
    }
    #[cfg(not(target_arch = "aarch64"))]
    {
        let _ = detect_sme_hwcap;
        DetectedFeatures::default()
    }
}

/// Snapshot `ML2_ARM_ISA` and `ML2_ARM_EXPERIMENTAL` once at first use. Run
/// each ceiling in a new process.
#[inline]
pub fn capabilities() -> &'static Capabilities {
    static ISA: OnceLock<Capabilities> = OnceLock::new();
    ISA.get_or_init(|| {
        let requested = std::env::var_os("ML2_ARM_ISA").unwrap_or_else(|| "auto".into());
        let experimental_isa = std::env::var_os("ML2_ARM_EXPERIMENTAL").is_some_and(|v| v == "1");
        Capabilities::resolve(
            requested.to_str().unwrap_or_default(),
            detect_hardware(),
            experimental_isa,
        )
    })
}

#[cfg(test)]
mod tests {
    use super::{Capabilities, DetectedFeatures};

    fn full_hw(sve_vl_bytes: usize) -> DetectedFeatures {
        DetectedFeatures {
            neon: true,
            dotprod: true,
            i8mm: true,
            fp16: true,
            bf16: true,
            sve: true,
            sve2: true,
            sme: true,
            sme2: true,
            sve_vl_bytes,
        }
    }

    #[test]
    fn ceiling_intersects_hardware_features_independently() {
        for bits in 0..8 {
            let detected = DetectedFeatures {
                neon: bits & 1 != 0,
                dotprod: bits & 2 != 0,
                i8mm: bits & 4 != 0,
                ..DetectedFeatures::default()
            };
            for mode in ["auto", "neon", "dotprod", "i8mm", "typo"] {
                let isa = Capabilities::resolve(mode, detected, false);
                assert_eq!(isa.neon, detected.neon);
                assert_eq!(
                    isa.dotprod,
                    detected.neon && detected.dotprod && !matches!(mode, "neon" | "typo")
                );
                assert_eq!(
                    isa.i8mm,
                    detected.neon && detected.i8mm && matches!(mode, "auto" | "i8mm")
                );
                assert_eq!(
                    isa.fallback.is_some(),
                    match mode {
                        "auto" => false,
                        "neon" => !detected.neon,
                        "dotprod" => !isa.dotprod,
                        "i8mm" => !isa.i8mm,
                        _ => true,
                    }
                );
                assert!(!isa.wide_sve2_usable());
                assert!(!isa.sme2_usable());
            }
        }
    }

    #[test]
    fn extended_ceilings_and_vl_gating() {
        let hw256 = full_hw(32);
        for (mode, exp_sve, exp_sve2, exp_sme, exp_sme2, exp_vl, exp_fb) in [
            ("auto", true, true, true, true, 32, None),
            ("neon", false, false, false, false, 0, None),
            ("dotprod", false, false, false, false, 0, None),
            ("i8mm", false, false, false, false, 0, None),
            ("sve2", true, true, false, false, 32, None),
            ("sme2", true, true, true, true, 32, None),
            (
                "invalid",
                false,
                false,
                false,
                false,
                0,
                Some("invalid_arm_isa"),
            ),
        ] {
            let isa = Capabilities::resolve(mode, hw256, true);
            assert_eq!(isa.sve, exp_sve, "mode={mode}");
            assert_eq!(isa.sve2, exp_sve2, "mode={mode}");
            assert_eq!(isa.sme, exp_sme, "mode={mode}");
            assert_eq!(isa.sme2, exp_sme2, "mode={mode}");
            assert_eq!(isa.sve_vl_bytes, exp_vl, "mode={mode}");
            assert_eq!(isa.fallback, exp_fb, "mode={mode}");
            assert_eq!(isa.wide_sve2_usable(), exp_sve2, "mode={mode}");
            assert_eq!(isa.sme2_usable(), exp_sme2, "mode={mode}");
            assert_eq!(isa.fp16, mode != "invalid", "mode={mode}");
            assert_eq!(isa.bf16, mode != "invalid", "mode={mode}");
        }
    }

    #[test]
    fn experimental_and_128bit_sve2_are_gated() {
        let hw128 = full_hw(16);
        let isa_128 = Capabilities::resolve("auto", hw128, true);
        assert!(isa_128.sve2);
        assert_eq!(isa_128.sve_vl_bytes, 16);
        assert!(!isa_128.wide_sve2_usable());
        assert!(isa_128.sme2_usable());

        let hw256 = full_hw(32);
        let isa_safe = Capabilities::resolve("auto", hw256, false);
        assert!(isa_safe.sve2);
        assert!(isa_safe.sme2);
        assert!(!isa_safe.experimental_isa);
        assert!(!isa_safe.wide_sve2_usable());
        assert!(!isa_safe.sme2_usable());
    }

    #[test]
    fn missing_sve2_and_sme2_report_expected_fallbacks() {
        let neon_only = DetectedFeatures {
            neon: true,
            ..DetectedFeatures::default()
        };
        assert_eq!(
            Capabilities::resolve("sve2", neon_only, true).fallback,
            Some("no_sve2")
        );
        assert_eq!(
            Capabilities::resolve("sme2", neon_only, true).fallback,
            Some("no_sme2")
        );

        let no_neon = DetectedFeatures {
            sve: true,
            sve2: true,
            sme: true,
            sme2: true,
            sve_vl_bytes: 32,
            ..DetectedFeatures::default()
        };
        let isa = Capabilities::resolve("sve2", no_neon, true);
        assert_eq!(isa.fallback, Some("no_neon"));
        assert!(!isa.sve2);
        assert_eq!(isa.sve_vl_bytes, 0);
        assert!(!isa.wide_sve2_usable());
    }

    #[test]
    fn sme2_requires_sme_and_sve2_requires_sve() {
        let partial = DetectedFeatures {
            neon: true,
            sve: false,
            sve2: true,
            sme: false,
            sme2: true,
            sve_vl_bytes: 64,
            ..DetectedFeatures::default()
        };
        let isa = Capabilities::resolve("auto", partial, true);
        assert!(!isa.sve2);
        assert!(!isa.sme2);
        assert_eq!(isa.sve_vl_bytes, 0);
        assert!(!isa.wide_sve2_usable());
        assert!(!isa.sme2_usable());
    }
}
