//! A single fixed command-processor diagnostic for the SM7635 KGSL UAPI.
//! No caller-provided addresses, command bytes, or shader execution.
use super::{Identity, Stage, Submission, SubmissionError};
#[cfg(all(target_os = "android", target_arch = "aarch64"))]
#[allow(unsafe_code)]
mod android;
#[cfg(all(target_os = "android", target_arch = "aarch64"))]
pub(super) use android::check;

type Result<T> = std::result::Result<T, SubmissionError>;
const ADRENO_810: u32 = 0x4401_0000;
const READ_ONLY: u32 = 1 << 24;
const GUARD: u32 = 0xa55a_9669;
const MARKER: u32 = 0x324c_4d21;
const WAIT_MS: u32 = 2000;

fn error(stage: Stage, errno: i32) -> SubmissionError {
    SubmissionError {
        stage,
        errno: errno.max(0),
    }
}

#[repr(C)]
#[derive(Default, Clone, Copy)]
struct Allocation {
    id: u32,
    flags: u32,
    size: u64,
    map_size: u64,
    gpu: u64,
    reserved: [u64; 2],
}

impl Allocation {
    fn offset(&self, page: u64, flags: u32) -> Result<i64> {
        // One write-combined page per buffer. Never map a CPU-selected GPU VA,
        // a cached allocation requiring explicit sync, or a driver guard as data.
        if !matches!(page, 4096 | 16384 | 65536)
            || self.id == 0
            || self.size != page
            || !self.gpu.is_multiple_of(page)
            || self.gpu == 0
            || self.gpu.checked_add(page).is_none()
            || !matches!(self.map_size, n if n == page || n == 2 * page)
            || self.flags & (READ_ONLY | (3 << 26) | (1 << 28) | (1 << 3)) != flags
        {
            return Err(error(Stage::Allocate, 0));
        }
        Ok(i64::from(self.id) * page as i64)
    }
}

// PM4 type 7, CP_MEM_WRITE, three payload dwords. Count 3 has even
// parity, opcode 0x3d odd. Only the middle dword of the result is writable
// by this packet. There is no command that targets the instruction buffer.
fn marker(gpu: u64) -> [u32; 4] {
    let address = gpu + 4;
    [0x703d_8003, address as u32, (address >> 32) as u32, MARKER]
}

trait Driver {
    type Map;
    fn identity(&self) -> Identity;
    fn page(&self) -> u64;
    fn allocate(&self, flags: u32) -> Result<Allocation>;
    fn map(&self, a: Allocation, offset: i64) -> Result<Self::Map>;
    fn write(&self, map: &mut Self::Map, words: [u32; 4]);
    fn read(&self, map: &Self::Map) -> [u32; 4];
    fn create(&self) -> Result<u32>;
    fn submit(&self, context: u32, ib: Allocation, out: Allocation) -> Result<u32>;
    fn wait(&self, context: u32, timestamp: u32, timeout_ms: u32) -> Result<()>;
    fn destroy(&self, context: u32) -> Result<()>;
    fn unmap(&self, map: Self::Map) -> Result<()>;
    fn free(&self, id: u32) -> Result<()>;
}

// Cleanup runs even on failure. Preserve the first failure and never publish
// a verified result if the kernel refused cleanup.
fn finish<T>(result: Result<T>, cleanup: Result<()>) -> Result<T> {
    result.and_then(|value| cleanup.map(|()| value))
}

fn mapped<D: Driver, T>(
    d: &D,
    flags: u32,
    f: impl FnOnce(Allocation, &mut D::Map) -> Result<T>,
) -> Result<T> {
    let a = d.allocate(flags)?;
    let result = a.offset(d.page(), flags).and_then(|offset| {
        let mut map = d.map(a, offset)?;
        finish(f(a, &mut map), d.unmap(map))
    });
    if a.id == 0 {
        return result;
    }
    finish(result, d.free(a.id))
}

fn run(d: &impl Driver) -> Result<Submission> {
    let identity = d.identity();
    let info = identity.info.map_err(|e| error(Stage::Identity, e))?;
    let version = identity
        .compatibility
        .map_err(|e| error(Stage::Identity, e))?;
    if info.chip_id != ADRENO_810 || version[..2] != [3, 14] {
        return Err(error(Stage::Identity, 0));
    }
    mapped(d, 0, |out, data| {
        mapped(d, READ_ONLY, |ib, code| {
            if out.gpu == ib.gpu || out.id == ib.id {
                return Err(error(Stage::Allocate, 0));
            }
            d.write(data, [GUARD, !MARKER, GUARD, GUARD]);
            d.write(code, marker(out.gpu));
            let ctx = d.create()?;
            if ctx == 0 {
                return Err(error(Stage::Context, 0));
            }
            let result = d.submit(ctx, ib, out).and_then(|timestamp| {
                if timestamp == 0 {
                    return Err(error(Stage::Submit, 0));
                }
                d.wait(ctx, timestamp, WAIT_MS)?;
                if d.read(data) != [GUARD, MARKER, GUARD, GUARD] {
                    return Err(error(Stage::Readback, 0));
                }
                Ok(Submission {
                    chip_id: info.chip_id,
                    timestamp,
                })
            });
            // Detach the context before either buffer can be released, even on
            // a timeout or an ambiguous submission error. Never resubmit.
            finish(result, d.destroy(ctx))
        })
    })
}

#[cfg(test)]
mod tests;
