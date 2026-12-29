//! Read-only discovery and a separate, explicit KGSL submission diagnostic.
pub mod vendors;
pub mod vulkan;

#[cfg(any(test, all(target_os = "android", target_arch = "aarch64")))]
use std::io;

#[cfg(any(test, all(target_os = "android", target_arch = "aarch64")))]
mod kgsl;
#[cfg(any(test, all(target_os = "android", target_arch = "aarch64")))]
mod submission;
#[cfg(all(feature = "smol", target_os = "android", target_arch = "aarch64"))]
pub(crate) use submission::run_smol;

// Mesa lists this ID as FD735. The device driver calls it Adreno 732.
const ADRENO_732: u32 = 0x4303_0b00;
const KGSL_COMPATIBILITY: [u32; 2] = [3, 14];

/// Failure stage for the fixed command-processor diagnostic. Stable C ABI values.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u32)]
pub enum Stage {
    UnsupportedPlatform = 1,
    Open,
    Identity,
    Allocate,
    Map,
    Context,
    Submit,
    Wait,
    Readback,
    Cleanup,
}

#[derive(Debug, PartialEq, Eq)]
pub struct SubmissionError {
    pub stage: Stage,
    /// Positive OS error, or zero for a local check.
    pub errno: i32,
}

/// Verified command processor write. Carries no shader or model qualification.
#[derive(Debug, PartialEq, Eq)]
pub struct Submission {
    pub chip_id: u32,
    pub timestamp: u32,
}

/// Fixed, generated shader tests only. The caller cannot provide commands,
/// addresses, machine code or dimensions. No model backend is enabled.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ShaderCheck {
    Vector,
    VectorTail,
    VectorGroups,
    Residual,
    Tail,
    Gate,
    MatVec,
    RmsNorm,
    Softmax,
    Attention,
}

/// How the weights of eight interleaved rows are stored.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RowFormat {
    /// Q4_0 blocks, `Ref32` in ml2-tensor.
    Q4_0,
    /// Q8_0 blocks, `Ref32` in ml2-tensor.
    Q8,
    /// Their top four bits, `HeadScreen` in ml2-tensor.
    Q8Top,
    /// Q4_K blocks, `Q4kRef` in ml2-tensor.
    Q4K,
    /// Q6_K blocks, `Q6kRef` in ml2-tensor.
    Q6K,
    /// Their top four bits, `HeadScreen` in ml2-tensor.
    Q6Top,
}

impl RowFormat {
    /// Columns of a block.
    pub const fn block_cols(self) -> usize {
        match self {
            Self::Q4_0 | Self::Q8 | Self::Q8Top => 32,
            Self::Q4K | Self::Q6K | Self::Q6Top => 256,
        }
    }

    /// Bytes of a block of one row.
    pub const fn block_bytes(self) -> usize {
        match self {
            Self::Q4_0 => 18,
            Self::Q8 => 34,
            Self::Q8Top => 18,
            Self::Q4K => 144,
            Self::Q6K => 210,
            Self::Q6Top => 148,
        }
    }

    /// Rows of one work group.
    pub const fn group_rows(self) -> usize {
        match self {
            // A lane computes two rows, whose weights share their bytes.
            Self::Q4K => 128,
            _ => 64,
        }
    }

    /// Whether both read the same form of an activation.
    pub fn shares_input(self, other: Self) -> bool {
        let small = |f| matches!(f, Self::Q4_0 | Self::Q8);
        let k = |f| matches!(f, Self::Q4K | Self::Q6K);
        self == other || small(self) && small(other) || k(self) && k(other)
    }
}

/// One block of an activation.
#[derive(Debug, Clone, Copy)]
pub enum Activation<'a> {
    /// For `Q4_0`, `Q8`, and `Q8Top`.
    Small { values: &'a [u8; 32], scale: f32 },
    /// For the other formats, with the sums of 32 and of 16 adjacent values.
    K {
        values: &'a [i8; 256],
        scale: f32,
        sums: &'a [i32; 8],
        halves: &'a [i16; 16],
    },
}

/// Rows of an eight-row interleaved matrix: whole work groups from byte
/// `offset` of the weights on.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RowPart {
    pub format: RowFormat,
    pub offset: u64,
    pub rows: u32,
    pub cols: u32,
}

/// A GPU that computes part of the rows of a model beside the CPU, with the
/// same bits.
pub struct RowGpu {
    #[cfg(all(target_os = "android", target_arch = "aarch64"))]
    rows: submission::Rows,
}

#[cfg(all(target_os = "android", target_arch = "aarch64"))]
impl RowGpu {
    /// The GPU reads `weights` where they are. They must not change while this
    /// value exists.
    pub fn open(weights: &[u8]) -> Result<Self, SubmissionError> {
        submission::Rows::open(weights).map(|rows| Self { rows })
    }

    /// Whether this was tested on this chip. The others are known from the
    /// tables of Mesa and the KGSL driver, and the caller should check them.
    pub fn tested(&self) -> bool {
        self.rows.tested
    }

    /// A generated token begins. Jobs are only accepted until `end`. False if
    /// another session, of this program or another, has the GPU until its `end`.
    pub fn start(&mut self) -> bool {
        self.rows.start()
    }

    /// The token is over, complete or not. True if the GPU computed its part of
    /// every job.
    pub fn end(&mut self) -> bool {
        self.rows.end()
    }

    /// Start one job: the products of all parts with one activation, given
    /// block by block. False if the caller has to compute it.
    pub fn begin<'a>(
        &mut self,
        parts: &[RowPart],
        x: impl ExactSizeIterator<Item = Activation<'a>>,
    ) -> bool {
        self.rows.begin(parts, x)
    }

    /// Scores of the started job, part after part, or None if the GPU failed.
    pub fn finish(&mut self) -> Option<&[f32]> {
        self.rows.finish()
    }

    /// The first `rows` scores of the job that `finish` returned last.
    pub fn scores(&self, rows: usize) -> &[f32] {
        self.rows.scores(rows)
    }

    /// The next tokens have other jobs than those before.
    pub fn relearn(&mut self) {
        self.rows.relearn();
    }

    /// False after `stop` and after too many errors.
    pub fn usable(&self) -> bool {
        self.rows.usable()
    }

    /// Do not use the GPU any more.
    pub fn stop(&mut self) {
        self.rows.stop();
    }
}

#[cfg(not(all(target_os = "android", target_arch = "aarch64")))]
impl RowGpu {
    pub fn open(_: &[u8]) -> Result<Self, SubmissionError> {
        Err(SubmissionError {
            stage: Stage::UnsupportedPlatform,
            errno: 0,
        })
    }

    pub fn tested(&self) -> bool {
        false
    }

    pub fn start(&mut self) -> bool {
        false
    }

    pub fn end(&mut self) -> bool {
        false
    }

    pub fn begin<'a>(
        &mut self,
        _: &[RowPart],
        _: impl ExactSizeIterator<Item = Activation<'a>>,
    ) -> bool {
        false
    }

    pub fn finish(&mut self) -> Option<&[f32]> {
        None
    }

    pub fn scores(&self, _: usize) -> &[f32] {
        &[]
    }

    pub fn relearn(&mut self) {}

    pub fn usable(&self) -> bool {
        false
    }

    pub fn stop(&mut self) {}
}

pub fn check_shader(kernel: ShaderCheck) -> Result<Submission, SubmissionError> {
    #[cfg(all(target_os = "android", target_arch = "aarch64"))]
    return submission::check(Some(kernel));
    #[cfg(not(all(target_os = "android", target_arch = "aarch64")))]
    {
        let _ = kernel;
        Err(SubmissionError {
            stage: Stage::UnsupportedPlatform,
            errno: 0,
        })
    }
}

/// Explicit, synchronous diagnostic. Call off the UI thread. Does not change
/// routing, accept user command streams, execute shaders or fall back to CPU.
pub fn check_submission() -> Result<Submission, SubmissionError> {
    #[cfg(all(target_os = "android", target_arch = "aarch64"))]
    return submission::check(None);
    #[cfg(not(all(target_os = "android", target_arch = "aarch64")))]
    Err(SubmissionError {
        stage: Stage::UnsupportedPlatform,
        errno: 0,
    })
}

/// Independent GETPROPERTY results. Errors are positive errno values or -1
/// for malformed data. Neither property qualifies the instruction set.
#[derive(Debug, PartialEq, Eq)]
pub struct Identity {
    pub info: Result<DeviceInfo, i32>,
    /// Driver major/minor and device major/minor. KGSL freezes its driver version.
    pub compatibility: Result<[u32; 4], i32>,
}

impl Identity {
    /// Whether the GPU rows were tested on this chip and driver version.
    /// The submission path separately opens KGSL and verifies the results.
    pub fn matches_q8_rows(&self) -> bool {
        self.info
            .as_ref()
            .is_ok_and(|info| info.chip_id == ADRENO_732)
            && self
                .compatibility
                .as_ref()
                .is_ok_and(|version| version[..2] == KGSL_COMPATIBILITY)
    }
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

impl Access {
    /// Stable name for reports.
    pub fn name(self) -> &'static str {
        match self {
            Self::UnsupportedPlatform => "unsupported_platform",
            Self::Missing => "missing",
            Self::Denied => "denied",
            Self::OpenFailed => "open_failed",
            Self::Unverified => "opened",
        }
    }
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
    fn q8_rows_requires_the_qualified_chip_and_kgsl_interface() {
        let mut identity = Identity {
            info: Ok(DeviceInfo {
                device_id: 1,
                chip_id: ADRENO_732,
            }),
            compatibility: Ok([3, 14, 3, 1]),
        };
        assert!(identity.matches_q8_rows());
        identity.compatibility = Ok([3, 13, 3, 1]);
        assert!(!identity.matches_q8_rows());
        identity.compatibility = Ok([3, 14, 3, 1]);
        identity.info.as_mut().unwrap().chip_id = 0x4401_0000;
        assert!(!identity.matches_q8_rows());
        identity.info = Err(13);
        assert!(!identity.matches_q8_rows());
    }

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
