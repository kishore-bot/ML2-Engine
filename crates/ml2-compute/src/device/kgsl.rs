//! Fixed-size metadata queries only. See docs/ADRENO_RUNTIME.md for the pinned UAPI.
use super::{DeviceInfo, Identity};

const DEVICE_INFO: u32 = 1;
const VERSION: u32 = 8;

fn query(mut get: impl FnMut(u32, &mut [u32]) -> Result<(), i32>) -> Identity {
    // LP64 kgsl_devinfo is 40 bytes. Only its first two words identify the chip.
    let mut words = [0; 10];
    let info = get(DEVICE_INFO, &mut words).and_then(|()| {
        let [device_id, chip_id, ..] = words;
        if matches!(device_id, 0 | u32::MAX) || matches!(chip_id, 0 | u32::MAX) {
            return Err(-1);
        }
        Ok(DeviceInfo { device_id, chip_id })
    });
    let mut version = [0; 4];
    let compatibility = get(VERSION, &mut version).and_then(|()| {
        if version[0] == 0 || version[2] == 0 || version.contains(&u32::MAX) {
            return Err(-1);
        }
        Ok(version)
    });
    Identity {
        info,
        compatibility,
    }
}

#[cfg(all(target_os = "android", target_arch = "aarch64"))]
#[allow(unsafe_code)]
pub(super) fn read(file: &std::fs::File) -> Identity {
    use std::{ffi::c_int, io, os::fd::AsRawFd};

    #[repr(C)]
    struct Property {
        kind: u32,
        padding: u32,
        value: *mut u32,
        sizebytes: usize,
    }
    const _: () = assert!(size_of::<Property>() == 24);
    // Android arm64 _IOWR(0x09, 0x02, struct kgsl_device_getproperty).
    const GET_PROPERTY: c_int = 0xc0180902u32 as c_int;
    unsafe extern "C" {
        fn ioctl(fd: c_int, request: c_int, ...) -> c_int;
    }

    query(|kind, output| {
        let mut property = Property {
            kind,
            padding: 0,
            value: output.as_mut_ptr(),
            sizebytes: size_of_val(output),
        };
        // SAFETY: the verified character file, request and writable byte range
        // live through the synchronous copy. Both property IDs have fixed sizes.
        let rc = unsafe { ioctl(file.as_raw_fd(), GET_PROPERTY, &raw mut property) };
        match rc {
            0 => Ok(()),
            -1 => Err(io::Error::last_os_error()
                .raw_os_error()
                .filter(|e| *e > 0)
                .unwrap_or(-1)),
            _ => Err(-1),
        }
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn reports_raw_chip_even_when_version_query_is_denied() {
        let mut calls = vec![];
        let result = query(|kind, data| {
            calls.push((kind, size_of_val(data)));
            if kind == VERSION {
                return Err(13);
            }
            data[..2].copy_from_slice(&[1, 0x12345678]);
            Ok(())
        });
        assert_eq!(calls, [(1, 40), (8, 16)]);
        assert_eq!(result.info.unwrap().chip_id, 0x12345678);
        assert_eq!(result.compatibility, Err(13));
    }

    #[test]
    fn compatibility_version_cannot_substitute_for_chip_identity() {
        let result = query(|kind, data| {
            if kind == DEVICE_INFO {
                data[..2].copy_from_slice(&[1, 2]);
                return Err(22);
            }
            data.copy_from_slice(&[3, 14, 3, 1]);
            Ok(())
        });
        assert_eq!(result.info, Err(22));
        assert_eq!(result.compatibility, Ok([3, 14, 3, 1]));
        let empty = query(|_, _| Ok(()));
        assert_eq!(empty.info, Err(-1));
        assert_eq!(empty.compatibility, Err(-1));
    }
}
