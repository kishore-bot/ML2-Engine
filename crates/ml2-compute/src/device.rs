//! Read-only discovery for the calling process. Never submit commands or change routing.
#[cfg(any(test, all(target_os = "android", target_arch = "aarch64")))]
use std::io;

#[cfg(any(test, all(target_os = "android", target_arch = "aarch64")))]
mod kgsl;

/// Independent GETPROPERTY results. Errors are positive errno values or -1
/// for malformed data. Neither property qualifies the instruction set.
#[derive(Debug, PartialEq, Eq)]
pub struct Identity {
    pub info: Result<DeviceInfo, i32>,
    /// Driver major/minor and device major/minor. KGSL freezes its driver version.
    pub compatibility: Result<[u32; 4], i32>,
}

#[derive(Debug, PartialEq, Eq)]
pub struct DeviceInfo {
    pub device_id: u32,
    pub chip_id: u32,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u32)]
pub enum Access {
    UnsupportedPlatform = 1,
    Missing = 2,
    Denied = 3,
    OpenFailed = 4,
    /// The device node opened, but no interface version or instruction set is verified.
    Unverified = 5,
}

#[derive(Debug, PartialEq, Eq)]
pub struct Probe {
    pub access: Access,
    pub os_error: Option<i32>,
    /// A public model label is not a verified hardware revision.
    pub model_label: Option<String>,
    /// Absent unless the calling process opened a KGSL character device.
    pub identity: Option<Identity>,
}

#[cfg(any(test, all(target_os = "android", target_arch = "aarch64")))]
fn classify(result: io::Result<Identity>, label: &[u8]) -> Probe {
    let model_label = std::str::from_utf8(label)
        .ok()
        .map(str::trim)
        .filter(|s| {
            !s.is_empty() && s.len() <= 96 && s.bytes().all(|b| b == b' ' || b.is_ascii_graphic())
        })
        .map(str::to_owned);
    let access = match result.as_ref().err().map(io::Error::kind) {
        None => Access::Unverified,
        Some(io::ErrorKind::NotFound) => Access::Missing,
        Some(io::ErrorKind::PermissionDenied) => Access::Denied,
        Some(_) => Access::OpenFailed,
    };
    Probe {
        access,
        os_error: result.as_ref().err().and_then(io::Error::raw_os_error),
        model_label,
        identity: result.ok(),
    }
}

#[cfg(all(target_os = "android", target_arch = "aarch64"))]
pub fn probe() -> Probe {
    use std::{fs::File, io::Read, os::unix::fs::FileTypeExt};
    let node = File::open("/dev/kgsl-3d0").and_then(|file| {
        if file.metadata()?.file_type().is_char_device() {
            Ok(kgsl::read(&file))
        } else {
            Err(io::Error::other("unexpected KGSL file type"))
        }
    });
    let mut label = Vec::new();
    let read = File::open("/sys/class/kgsl/kgsl-3d0/gpu_model")
        .and_then(|f| f.take(98).read_to_end(&mut label));
    if !matches!(read, Ok(1..=97)) {
        label.clear();
    }
    classify(node, &label)
}

#[cfg(not(all(target_os = "android", target_arch = "aarch64")))]
pub fn probe() -> Probe {
    Probe {
        access: Access::UnsupportedPlatform,
        os_error: None,
        model_label: None,
        identity: None,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn opening_a_node_never_qualifies_gpu_execution() {
        let p = classify(
            Ok(Identity {
                info: Err(13),
                compatibility: Err(13),
            }),
            b"Adreno (TM) 810\n",
        );
        assert_eq!(p.model_label.as_deref(), Some("Adreno (TM) 810"));
        assert_eq!(p.access, Access::Unverified);
        assert!(p.identity.is_some());
        for (kind, expected) in [
            (io::ErrorKind::NotFound, Access::Missing),
            (io::ErrorKind::PermissionDenied, Access::Denied),
            (io::ErrorKind::Other, Access::OpenFailed),
        ] {
            let p = classify(Err(kind.into()), b"invalid\0model");
            assert_eq!(p.access, expected);
            assert_eq!(p.model_label, None);
            assert!(p.identity.is_none());
        }
        assert_eq!(
            classify(Err(io::ErrorKind::NotFound.into()), &[b'a'; 97]).model_label,
            None
        );
    }
}
