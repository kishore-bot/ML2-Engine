//! Cross-vendor mobile SoC and GPU architecture identification.
//!
//! Covers Qualcomm Snapdragon (delegating to [`crate::snapdragon`]), Google
//! Pixel Tensor, MediaTek Dimensity/Helio, and Samsung Exynos. Use this only
//! as metadata and backend-selection hints; the actual GPU driver (KGSL or
//! Vulkan) must still verify device identity before any submission.

/// Mobile SoC silicon vendor.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SocVendor {
    Qualcomm,
    GoogleTensor,
    MediaTek,
    SamsungExynos,
}

impl SocVendor {
    /// Human-readable vendor name.
    pub const fn name(self) -> &'static str {
        match self {
            Self::Qualcomm => "Qualcomm",
            Self::GoogleTensor => "Google Tensor",
            Self::MediaTek => "MediaTek",
            Self::SamsungExynos => "Samsung Exynos",
        }
    }
}

/// Mobile GPU architecture family.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum GpuArch {
    Adreno,
    Mali,
    Immortalis,
    PowerVr,
    Xclipse,
}

impl GpuArch {
    /// Human-readable GPU architecture name.
    pub const fn name(self) -> &'static str {
        match self {
            Self::Adreno => "Adreno",
            Self::Mali => "Mali",
            Self::Immortalis => "Immortalis",
            Self::PowerVr => "PowerVR",
            Self::Xclipse => "Xclipse",
        }
    }

    /// PCI/Vulkan vendor ID associated with this GPU architecture.
    pub const fn vulkan_vendor_id(self) -> u32 {
        match self {
            Self::Adreno => 0x5143,
            Self::Mali | Self::Immortalis => 0x13B5,
            Self::PowerVr => 0x1010,
            Self::Xclipse => 0x1002,
        }
    }

    /// Recommended compute backend name for this GPU architecture.
    pub const fn recommended_backend(self) -> &'static str {
        match self {
            Self::Adreno => "kgsl",
            Self::Mali | Self::Immortalis | Self::PowerVr | Self::Xclipse => "vulkan",
        }
    }
}

/// Identified mobile SoC platform and its nominal GPU.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SocPlatform {
    pub vendor: SocVendor,
    pub name: &'static str,
    pub gpu_arch: GpuArch,
    pub gpu_name: &'static str,
}

/// Identifies a mobile SoC from a reported model string (e.g. `ro.soc.model`).
///
/// Matching trims surrounding whitespace and is ASCII case-insensitive.
pub fn identify(model: &str) -> Option<SocPlatform> {
    let trimmed = model.trim();
    if trimmed.is_empty() {
        return None;
    }
    if let Some(p) = crate::snapdragon::platform(trimmed)
        .or_else(|| crate::snapdragon::platform(&trimmed.to_ascii_uppercase()))
    {
        return Some(SocPlatform {
            vendor: SocVendor::Qualcomm,
            name: p.platform,
            gpu_arch: GpuArch::Adreno,
            gpu_name: adreno_gpu_name(p.adreno),
        });
    }
    let lower = trimmed.to_ascii_lowercase();
    identify_tensor(&lower)
        .or_else(|| identify_mediatek(&lower))
        .or_else(|| identify_exynos(&lower))
}

/// Reads the device's `ro.soc.model` property on Android and identifies it.
pub fn detect() -> Option<(String, SocPlatform)> {
    let model = crate::snapdragon::soc_model()?;
    let platform = identify(&model)?;
    Some((model, platform))
}

fn adreno_gpu_name(adreno: &str) -> &'static str {
    match adreno {
        "616" => "Adreno 616",
        "618" => "Adreno 618",
        "619" => "Adreno 619",
        "620" => "Adreno 620",
        "642" => "Adreno 642",
        "642L" => "Adreno 642L",
        "644" => "Adreno 644",
        "710" => "Adreno 710",
        "720" => "Adreno 720",
        "722" => "Adreno 722",
        "725" => "Adreno 725",
        "730" => "Adreno 730",
        "732" => "Adreno 732",
        "735" => "Adreno 735",
        "740" => "Adreno 740",
        "750" => "Adreno 750",
        "810" => "Adreno 810",
        "825" => "Adreno 825",
        "829" => "Adreno 829",
        "830" => "Adreno 830",
        "840" => "Adreno 840",
        "845" => "Adreno 845",
        "850" => "Adreno 850",
        _ => "Adreno",
    }
}

fn identify_tensor(lower: &str) -> Option<SocPlatform> {
    let (name, gpu_arch, gpu_name) = match lower {
        "gs101" | "tensor g1" => ("Tensor G1", GpuArch::Mali, "Mali-G78"),
        "gs201" | "tensor g2" => ("Tensor G2", GpuArch::Mali, "Mali-G710"),
        "zuma" | "tensor g3" => ("Tensor G3", GpuArch::Mali, "Mali-G715"),
        "zumapro" | "tensor g4" => ("Tensor G4", GpuArch::Mali, "Mali-G715 MC7"),
        "laguna" | "tensor g5" => ("Tensor G5", GpuArch::PowerVr, "PowerVR DXT-48-1536"),
        _ => return None,
    };
    Some(SocPlatform {
        vendor: SocVendor::GoogleTensor,
        name,
        gpu_arch,
        gpu_name,
    })
}

fn identify_mediatek(lower: &str) -> Option<SocPlatform> {
    let (name, gpu_arch, gpu_name) = match lower {
        "mt6991" => (
            "Dimensity 9400",
            GpuArch::Immortalis,
            "Immortalis-G925 MC12",
        ),
        "mt6989" => (
            "Dimensity 9300",
            GpuArch::Immortalis,
            "Immortalis-G720 MC12",
        ),
        "mt6985" => (
            "Dimensity 9200",
            GpuArch::Immortalis,
            "Immortalis-G715 MC11",
        ),
        "mt6983" => ("Dimensity 9000", GpuArch::Mali, "Mali-G710 MC10"),
        "mt6897" => ("Dimensity 8300", GpuArch::Mali, "Mali-G615 MC6"),
        "mt6896" => ("Dimensity 8200", GpuArch::Mali, "Mali-G610 MC6"),
        "mt6895" => ("Dimensity 8100", GpuArch::Mali, "Mali-G610 MC6"),
        "mt6893" => ("Dimensity 1200/1300", GpuArch::Mali, "Mali-G77 MC9"),
        "mt6878" => ("Dimensity 7300", GpuArch::Mali, "Mali-G615 MC2"),
        "mt6877" => ("Dimensity 900/1080/7050", GpuArch::Mali, "Mali-G68 MC4"),
        "mt6855" => (
            "Dimensity 930/7020",
            GpuArch::PowerVr,
            "PowerVR IMG BXM-8-256",
        ),
        "mt6789" => ("Helio G99", GpuArch::Mali, "Mali-G57 MC2"),
        _ => return None,
    };
    Some(SocPlatform {
        vendor: SocVendor::MediaTek,
        name,
        gpu_arch,
        gpu_name,
    })
}

fn identify_exynos(lower: &str) -> Option<SocPlatform> {
    let (name, gpu_arch, gpu_name) = match lower {
        "s5e9955" | "exynos 2500" => ("Exynos 2500", GpuArch::Xclipse, "Xclipse 950"),
        "s5e9945" | "exynos 2400" => ("Exynos 2400", GpuArch::Xclipse, "Xclipse 940"),
        "s5e9925" | "exynos 2200" => ("Exynos 2200", GpuArch::Xclipse, "Xclipse 920"),
        "s5e8855" | "exynos 1580" => ("Exynos 1580", GpuArch::Xclipse, "Xclipse 540"),
        "s5e8845" | "exynos 1480" => ("Exynos 1480", GpuArch::Xclipse, "Xclipse 530"),
        "s5e9840" | "exynos 2100" => ("Exynos 2100", GpuArch::Mali, "Mali-G78 MP14"),
        "s5e8835" | "exynos 1380" => ("Exynos 1380", GpuArch::Mali, "Mali-G68 MP5"),
        "s5e8825" | "exynos 1280" => ("Exynos 1280", GpuArch::Mali, "Mali-G68 MP4"),
        _ => return None,
    };
    Some(SocPlatform {
        vendor: SocVendor::SamsungExynos,
        name,
        gpu_arch,
        gpu_name,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn vendor_and_gpu_metadata() {
        assert_eq!(SocVendor::Qualcomm.name(), "Qualcomm");
        assert_eq!(SocVendor::GoogleTensor.name(), "Google Tensor");
        assert_eq!(SocVendor::MediaTek.name(), "MediaTek");
        assert_eq!(SocVendor::SamsungExynos.name(), "Samsung Exynos");

        assert_eq!(GpuArch::Adreno.name(), "Adreno");
        assert_eq!(GpuArch::Mali.name(), "Mali");
        assert_eq!(GpuArch::Immortalis.name(), "Immortalis");
        assert_eq!(GpuArch::PowerVr.name(), "PowerVR");
        assert_eq!(GpuArch::Xclipse.name(), "Xclipse");

        assert_eq!(GpuArch::Adreno.vulkan_vendor_id(), 0x5143);
        assert_eq!(GpuArch::Mali.vulkan_vendor_id(), 0x13B5);
        assert_eq!(GpuArch::Immortalis.vulkan_vendor_id(), 0x13B5);
        assert_eq!(GpuArch::PowerVr.vulkan_vendor_id(), 0x1010);
        assert_eq!(GpuArch::Xclipse.vulkan_vendor_id(), 0x1002);

        assert_eq!(GpuArch::Adreno.recommended_backend(), "kgsl");
        assert_eq!(GpuArch::Mali.recommended_backend(), "vulkan");
        assert_eq!(GpuArch::Immortalis.recommended_backend(), "vulkan");
        assert_eq!(GpuArch::PowerVr.recommended_backend(), "vulkan");
        assert_eq!(GpuArch::Xclipse.recommended_backend(), "vulkan");
    }

    #[test]
    fn identifies_qualcomm_snapdragon() {
        let p = identify("SM7675-AB").unwrap();
        assert_eq!(p.vendor, SocVendor::Qualcomm);
        assert_eq!(p.name, "7+ Gen 3");
        assert_eq!(p.gpu_arch, GpuArch::Adreno);
        assert_eq!(p.gpu_name, "Adreno 732");

        assert_eq!(identify("  sm8750-ab  ").unwrap().gpu_name, "Adreno 830");
        assert_eq!(identify("sm7325-af").unwrap().gpu_name, "Adreno 642L");
        assert_eq!(identify("SM8975").unwrap().gpu_name, "Adreno 850");
        assert_eq!(identify("SDM710").unwrap().gpu_name, "Adreno 616");
    }

    #[test]
    fn identifies_google_tensor() {
        let cases = [
            ("gs101", "Tensor G1", GpuArch::Mali, "Mali-G78"),
            ("Tensor G1", "Tensor G1", GpuArch::Mali, "Mali-G78"),
            ("GS201", "Tensor G2", GpuArch::Mali, "Mali-G710"),
            ("tensor g2", "Tensor G2", GpuArch::Mali, "Mali-G710"),
            ("zuma", "Tensor G3", GpuArch::Mali, "Mali-G715"),
            ("  Tensor G3  ", "Tensor G3", GpuArch::Mali, "Mali-G715"),
            ("zumapro", "Tensor G4", GpuArch::Mali, "Mali-G715 MC7"),
            ("TENSOR G4", "Tensor G4", GpuArch::Mali, "Mali-G715 MC7"),
            (
                "laguna",
                "Tensor G5",
                GpuArch::PowerVr,
                "PowerVR DXT-48-1536",
            ),
            (
                "Tensor G5",
                "Tensor G5",
                GpuArch::PowerVr,
                "PowerVR DXT-48-1536",
            ),
        ];
        for (input, name, gpu_arch, gpu_name) in cases {
            let p = identify(input).unwrap();
            assert_eq!(p.vendor, SocVendor::GoogleTensor, "input: {input}");
            assert_eq!(p.name, name, "input: {input}");
            assert_eq!(p.gpu_arch, gpu_arch, "input: {input}");
            assert_eq!(p.gpu_name, gpu_name, "input: {input}");
        }
    }

    #[test]
    fn identifies_mediatek() {
        let cases = [
            (
                "MT6991",
                "Dimensity 9400",
                GpuArch::Immortalis,
                "Immortalis-G925 MC12",
            ),
            (
                "mt6989",
                "Dimensity 9300",
                GpuArch::Immortalis,
                "Immortalis-G720 MC12",
            ),
            (
                "  Mt6985\t",
                "Dimensity 9200",
                GpuArch::Immortalis,
                "Immortalis-G715 MC11",
            ),
            ("MT6983", "Dimensity 9000", GpuArch::Mali, "Mali-G710 MC10"),
            ("MT6897", "Dimensity 8300", GpuArch::Mali, "Mali-G615 MC6"),
            ("MT6896", "Dimensity 8200", GpuArch::Mali, "Mali-G610 MC6"),
            ("MT6895", "Dimensity 8100", GpuArch::Mali, "Mali-G610 MC6"),
            (
                "MT6893",
                "Dimensity 1200/1300",
                GpuArch::Mali,
                "Mali-G77 MC9",
            ),
            ("MT6878", "Dimensity 7300", GpuArch::Mali, "Mali-G615 MC2"),
            (
                "MT6877",
                "Dimensity 900/1080/7050",
                GpuArch::Mali,
                "Mali-G68 MC4",
            ),
            (
                "MT6855",
                "Dimensity 930/7020",
                GpuArch::PowerVr,
                "PowerVR IMG BXM-8-256",
            ),
            ("mt6789", "Helio G99", GpuArch::Mali, "Mali-G57 MC2"),
        ];
        for (input, name, gpu_arch, gpu_name) in cases {
            let p = identify(input).unwrap();
            assert_eq!(p.vendor, SocVendor::MediaTek, "input: {input}");
            assert_eq!(p.name, name, "input: {input}");
            assert_eq!(p.gpu_arch, gpu_arch, "input: {input}");
            assert_eq!(p.gpu_name, gpu_name, "input: {input}");
        }
    }

    #[test]
    fn identifies_samsung_exynos() {
        let cases = [
            ("s5e9955", "Exynos 2500", GpuArch::Xclipse, "Xclipse 950"),
            (
                "Exynos 2500",
                "Exynos 2500",
                GpuArch::Xclipse,
                "Xclipse 950",
            ),
            ("S5E9945", "Exynos 2400", GpuArch::Xclipse, "Xclipse 940"),
            (
                "  exynos 2400 ",
                "Exynos 2400",
                GpuArch::Xclipse,
                "Xclipse 940",
            ),
            ("s5e9925", "Exynos 2200", GpuArch::Xclipse, "Xclipse 920"),
            (
                "Exynos 2200",
                "Exynos 2200",
                GpuArch::Xclipse,
                "Xclipse 920",
            ),
            ("s5e8855", "Exynos 1580", GpuArch::Xclipse, "Xclipse 540"),
            (
                "Exynos 1580",
                "Exynos 1580",
                GpuArch::Xclipse,
                "Xclipse 540",
            ),
            ("s5e8845", "Exynos 1480", GpuArch::Xclipse, "Xclipse 530"),
            (
                "EXYNOS 1480",
                "Exynos 1480",
                GpuArch::Xclipse,
                "Xclipse 530",
            ),
            ("s5e9840", "Exynos 2100", GpuArch::Mali, "Mali-G78 MP14"),
            ("Exynos 2100", "Exynos 2100", GpuArch::Mali, "Mali-G78 MP14"),
            ("s5e8835", "Exynos 1380", GpuArch::Mali, "Mali-G68 MP5"),
            ("Exynos 1380", "Exynos 1380", GpuArch::Mali, "Mali-G68 MP5"),
            ("s5e8825", "Exynos 1280", GpuArch::Mali, "Mali-G68 MP4"),
            ("Exynos 1280", "Exynos 1280", GpuArch::Mali, "Mali-G68 MP4"),
        ];
        for (input, name, gpu_arch, gpu_name) in cases {
            let p = identify(input).unwrap();
            assert_eq!(p.vendor, SocVendor::SamsungExynos, "input: {input}");
            assert_eq!(p.name, name, "input: {input}");
            assert_eq!(p.gpu_arch, gpu_arch, "input: {input}");
            assert_eq!(p.gpu_name, gpu_name, "input: {input}");
        }
    }

    #[test]
    fn rejects_unknown_and_blank_models() {
        assert!(identify("").is_none());
        assert!(identify("   \t\n ").is_none());
        assert!(identify("unknown").is_none());
        assert!(identify("SM6375").is_none());
        assert!(identify("MT9999").is_none());
        assert!(identify("s5e0000").is_none());
        assert!(identify("tensor g99").is_none());
    }

    #[test]
    fn detect_returns_none_off_android() {
        if !cfg!(target_os = "android") {
            assert!(detect().is_none());
        }
    }
}
