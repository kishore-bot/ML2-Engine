//! Read-only, cross-vendor Android GPU device node discovery.
//!
//! This module contains zero `unsafe` code and never issues undocumented or
//! proprietary ioctls. Only Qualcomm Adreno KGSL has a direct ioctl path in
//! this crate; Mali/Immortalis, PowerVR, and DRM/Xclipse nodes are reported
//! for discovery only and directed to the Vulkan compute path.

use std::io;

/// Known mobile GPU vendors by official PCI / Khronos Vulkan vendor ID.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GpuVendor {
    Qualcomm,
    ArmMali,
    PowerVr,
    AmdXclipse,
    Other(u32),
}

impl GpuVendor {
    pub const QUALCOMM_ID: u32 = 0x5143;
    pub const ARM_MALI_ID: u32 = 0x13B5;
    pub const POWERVR_ID: u32 = 0x1010;
    pub const AMD_XCLIPSE_ID: u32 = 0x1002;

    /// Map a PCI / Khronos Vulkan `vendorID` to a [`GpuVendor`].
    pub const fn from_vendor_id(id: u32) -> Self {
        match id {
            Self::QUALCOMM_ID => Self::Qualcomm,
            Self::ARM_MALI_ID => Self::ArmMali,
            Self::POWERVR_ID => Self::PowerVr,
            Self::AMD_XCLIPSE_ID => Self::AmdXclipse,
            other => Self::Other(other),
        }
    }

    /// Return the official PCI / Khronos Vulkan `vendorID`.
    pub const fn vendor_id(self) -> u32 {
        match self {
            Self::Qualcomm => Self::QUALCOMM_ID,
            Self::ArmMali => Self::ARM_MALI_ID,
            Self::PowerVr => Self::POWERVR_ID,
            Self::AmdXclipse => Self::AMD_XCLIPSE_ID,
            Self::Other(id) => id,
        }
    }

    /// Stable machine-readable vendor name.
    pub const fn name(self) -> &'static str {
        match self {
            Self::Qualcomm => "qualcomm_adreno",
            Self::ArmMali => "arm_mali",
            Self::PowerVr => "imagination_powervr",
            Self::AmdXclipse => "amd_xclipse",
            Self::Other(_) => "other",
        }
    }
}

/// Access outcome for a vendor GPU character device node.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum NodeStatus {
    UnsupportedPlatform,
    Missing,
    Denied,
    OpenFailed,
    Present,
}

impl NodeStatus {
    /// Stable name for diagnostic reports.
    pub const fn name(self) -> &'static str {
        match self {
            Self::UnsupportedPlatform => "unsupported_platform",
            Self::Missing => "missing",
            Self::Denied => "denied",
            Self::OpenFailed => "open_failed",
            Self::Present => "present",
        }
    }
}

/// Discovery result for a single GPU vendor device node.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct VendorProbe {
    pub vendor: GpuVendor,
    pub device_node: &'static str,
    pub status: NodeStatus,
    pub model_label: Option<String>,
    pub os_error: Option<i32>,
    pub direct_ioctl_supported: bool,
    pub recommended_backend: &'static str,
    pub note: &'static str,
}

struct NodeSpec {
    vendor: GpuVendor,
    device_node: &'static str,
    #[cfg(all(target_os = "android", target_arch = "aarch64"))]
    sysfs_label: Option<&'static str>,
    direct_ioctl_supported: bool,
    recommended_backend: &'static str,
    note: &'static str,
}

const KNOWN_NODES: [NodeSpec; 4] = [
    NodeSpec {
        vendor: GpuVendor::Qualcomm,
        device_node: "/dev/kgsl-3d0",
        #[cfg(all(target_os = "android", target_arch = "aarch64"))]
        sysfs_label: Some("/sys/class/kgsl/kgsl-3d0/gpu_model"),
        direct_ioctl_supported: true,
        recommended_backend: "kgsl",
        note: "Qualcomm Adreno KGSL character device; direct ioctl path is implemented in device::kgsl for qualified chips.",
    },
    NodeSpec {
        vendor: GpuVendor::ArmMali,
        device_node: "/dev/mali0",
        #[cfg(all(target_os = "android", target_arch = "aarch64"))]
        sysfs_label: Some("/sys/class/misc/mali0/device/gpuinfo"),
        direct_ioctl_supported: false,
        recommended_backend: "vulkan",
        note: "Stock Android Mali CSF/kbase has no stable public raw-ioctl ABI or ISA documentation, and SELinux often restricts /dev/mali0; use Vulkan compute.",
    },
    NodeSpec {
        vendor: GpuVendor::PowerVr,
        device_node: "/dev/pvrsrvkm",
        #[cfg(all(target_os = "android", target_arch = "aarch64"))]
        sysfs_label: None,
        direct_ioctl_supported: false,
        recommended_backend: "vulkan",
        note: "Imagination PowerVR (e.g. Pixel 10 Tensor G5) uses proprietary pvrsrvkm bridge ioctls without a stable public raw-ioctl ABI; use Vulkan compute.",
    },
    NodeSpec {
        vendor: GpuVendor::AmdXclipse,
        device_node: "/dev/dri/renderD128",
        #[cfg(all(target_os = "android", target_arch = "aarch64"))]
        sysfs_label: None,
        direct_ioctl_supported: false,
        recommended_backend: "vulkan",
        note: "DRM render node covering Samsung Exynos Xclipse (AMD RDNA) and upstream DRM GPUs; direct vendor ioctls are not used here — use Vulkan compute.",
    },
];

/// Strictly sanitize a sysfs model label: valid UTF-8, trimmed, 1..=96 bytes,
/// containing only ASCII graphic bytes and spaces.
pub fn sanitize_label(label: &[u8]) -> Option<String> {
    std::str::from_utf8(label)
        .ok()
        .map(str::trim)
        .filter(|s| {
            !s.is_empty() && s.len() <= 96 && s.bytes().all(|b| b == b' ' || b.is_ascii_graphic())
        })
        .map(str::to_owned)
}

fn vendor_metadata(vendor: GpuVendor) -> (bool, &'static str, &'static str) {
    if let Some(spec) = KNOWN_NODES.iter().find(|s| s.vendor == vendor) {
        (
            spec.direct_ioctl_supported,
            spec.recommended_backend,
            spec.note,
        )
    } else {
        (
            false,
            "vulkan",
            "Unknown GPU vendor; direct ioctls are not supported — use Vulkan compute.",
        )
    }
}

/// Pure classification helper for a device node open result and optional sysfs label.
pub fn classify_node(
    vendor: GpuVendor,
    device_node: &'static str,
    result: io::Result<()>,
    label: &[u8],
) -> VendorProbe {
    let model_label = sanitize_label(label);
    let os_error = result.as_ref().err().and_then(io::Error::raw_os_error);
    let status = match result.as_ref().err().map(io::Error::kind) {
        None => NodeStatus::Present,
        Some(io::ErrorKind::NotFound) => NodeStatus::Missing,
        Some(io::ErrorKind::PermissionDenied) => NodeStatus::Denied,
        Some(_) => NodeStatus::OpenFailed,
    };
    let (direct_ioctl_supported, recommended_backend, note) = vendor_metadata(vendor);
    VendorProbe {
        vendor,
        device_node,
        status,
        model_label,
        os_error,
        direct_ioctl_supported,
        recommended_backend,
        note,
    }
}

/// Probe all known Android GPU vendor device nodes without issuing any ioctl.
///
/// On non-Android ARM64 platforms every entry is returned with
/// [`NodeStatus::UnsupportedPlatform`].
#[cfg(all(target_os = "android", target_arch = "aarch64"))]
pub fn probe_all() -> Vec<VendorProbe> {
    use std::{fs::File, io::Read, os::unix::fs::FileTypeExt};

    KNOWN_NODES
        .iter()
        .map(|spec| {
            let result = File::open(spec.device_node).and_then(|file| {
                if file.metadata()?.file_type().is_char_device() {
                    Ok(())
                } else {
                    Err(io::Error::other("unexpected GPU node file type"))
                }
            });
            let mut label = Vec::new();
            if let Some(sysfs_path) = spec.sysfs_label {
                let read = File::open(sysfs_path).and_then(|f| f.take(98).read_to_end(&mut label));
                if !matches!(read, Ok(1..=97)) {
                    label.clear();
                }
            }
            classify_node(spec.vendor, spec.device_node, result, &label)
        })
        .collect()
}

/// Probe all known Android GPU vendor device nodes without issuing any ioctl.
///
/// On non-Android ARM64 platforms every entry is returned with
/// [`NodeStatus::UnsupportedPlatform`].
#[cfg(not(all(target_os = "android", target_arch = "aarch64")))]
pub fn probe_all() -> Vec<VendorProbe> {
    KNOWN_NODES
        .iter()
        .map(|spec| VendorProbe {
            vendor: spec.vendor,
            device_node: spec.device_node,
            status: NodeStatus::UnsupportedPlatform,
            model_label: None,
            os_error: None,
            direct_ioctl_supported: spec.direct_ioctl_supported,
            recommended_backend: spec.recommended_backend,
            note: spec.note,
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn maps_official_khronos_vendor_ids() {
        let cases = [
            (0x5143, GpuVendor::Qualcomm, "qualcomm_adreno"),
            (0x13B5, GpuVendor::ArmMali, "arm_mali"),
            (0x1010, GpuVendor::PowerVr, "imagination_powervr"),
            (0x1002, GpuVendor::AmdXclipse, "amd_xclipse"),
            (0x8086, GpuVendor::Other(0x8086), "other"),
        ];
        for (id, vendor, name) in cases {
            assert_eq!(GpuVendor::from_vendor_id(id), vendor);
            assert_eq!(vendor.vendor_id(), id);
            assert_eq!(vendor.name(), name);
        }
    }

    #[test]
    fn sanitizes_model_labels_strictly() {
        assert_eq!(
            sanitize_label(b"  Mali-G720-Immortalis MC12\n").as_deref(),
            Some("Mali-G720-Immortalis MC12")
        );
        assert_eq!(sanitize_label(b""), None);
        assert_eq!(sanitize_label(b"   \n\t "), None);
        assert_eq!(sanitize_label(b"bad\0label"), None);
        assert_eq!(sanitize_label(b"bad\tlabel"), None);
        assert_eq!(sanitize_label(&[0xFF, 0xFE]), None);
        assert_eq!(sanitize_label(&[b'x'; 96]).map(|s| s.len()), Some(96));
        assert_eq!(sanitize_label(&[b'x'; 97]), None);
        // Leading/trailing whitespace trimmed before length check.
        assert_eq!(
            sanitize_label(b"  Adreno (TM) 732  \n").as_deref(),
            Some("Adreno (TM) 732")
        );
    }

    #[test]
    fn classifies_node_errors_and_metadata() {
        let present = classify_node(
            GpuVendor::ArmMali,
            "/dev/mali0",
            Ok(()),
            b"Mali-G925-Immortalis MC12\n",
        );
        assert_eq!(present.status, NodeStatus::Present);
        assert_eq!(present.status.name(), "present");
        assert_eq!(present.os_error, None);
        assert_eq!(
            present.model_label.as_deref(),
            Some("Mali-G925-Immortalis MC12")
        );
        assert!(!present.direct_ioctl_supported);
        assert_eq!(present.recommended_backend, "vulkan");

        let denied = classify_node(
            GpuVendor::PowerVr,
            "/dev/pvrsrvkm",
            Err(io::Error::from_raw_os_error(13)),
            b"ignored\0bad",
        );
        assert_eq!(denied.os_error, Some(13));
        assert_eq!(denied.model_label, None);
        assert!(!denied.direct_ioctl_supported);
        assert_eq!(denied.recommended_backend, "vulkan");

        for (kind, expected, expected_name) in [
            (io::ErrorKind::NotFound, NodeStatus::Missing, "missing"),
            (
                io::ErrorKind::PermissionDenied,
                NodeStatus::Denied,
                "denied",
            ),
            (io::ErrorKind::Other, NodeStatus::OpenFailed, "open_failed"),
        ] {
            let p = classify_node(
                GpuVendor::AmdXclipse,
                "/dev/dri/renderD128",
                Err(kind.into()),
                b"Xclipse 940",
            );
            assert_eq!(p.status, expected);
            assert_eq!(p.status.name(), expected_name);
            assert!(!p.direct_ioctl_supported);
            assert_eq!(p.recommended_backend, "vulkan");
        }

        let kgsl = classify_node(
            GpuVendor::Qualcomm,
            "/dev/kgsl-3d0",
            Err(io::ErrorKind::NotFound.into()),
            b"",
        );
        assert!(kgsl.direct_ioctl_supported);
        assert_eq!(kgsl.recommended_backend, "kgsl");

        let other = classify_node(
            GpuVendor::Other(0xDEAD),
            "/dev/unknown0",
            Err(io::ErrorKind::NotFound.into()),
            b"",
        );
        assert!(!other.direct_ioctl_supported);
        assert_eq!(other.recommended_backend, "vulkan");
    }

    #[test]
    fn probe_all_reports_all_four_vendor_nodes() {
        let probes = probe_all();
        assert_eq!(probes.len(), 4);
        assert_eq!(probes[0].vendor, GpuVendor::Qualcomm);
        assert_eq!(probes[0].device_node, "/dev/kgsl-3d0");
        assert!(probes[0].direct_ioctl_supported);
        assert_eq!(probes[0].recommended_backend, "kgsl");

        assert_eq!(probes[1].vendor, GpuVendor::ArmMali);
        assert_eq!(probes[1].device_node, "/dev/mali0");
        assert!(!probes[1].direct_ioctl_supported);
        assert_eq!(probes[1].recommended_backend, "vulkan");

        assert_eq!(probes[2].vendor, GpuVendor::PowerVr);
        assert_eq!(probes[2].device_node, "/dev/pvrsrvkm");
        assert!(!probes[2].direct_ioctl_supported);
        assert_eq!(probes[2].recommended_backend, "vulkan");

        assert_eq!(probes[3].vendor, GpuVendor::AmdXclipse);
        assert_eq!(probes[3].device_node, "/dev/dri/renderD128");
        assert!(!probes[3].direct_ioctl_supported);
        assert_eq!(probes[3].recommended_backend, "vulkan");

        if !(cfg!(target_os = "android") && cfg!(target_arch = "aarch64")) {
            for probe in &probes {
                assert_eq!(probe.status, NodeStatus::UnsupportedPlatform);
                assert_eq!(probe.status.name(), "unsupported_platform");
                assert_eq!(probe.os_error, None);
                assert_eq!(probe.model_label, None);
            }
        }
    }
}
