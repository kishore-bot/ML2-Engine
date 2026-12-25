//! Fixed KGSL diagnostics for known chips. No caller-supplied command buffers.
use super::{Identity, ShaderCheck, Stage, Submission, SubmissionError};
#[cfg(all(target_os = "android", target_arch = "aarch64"))]
#[allow(unsafe_code)]
mod android;
mod rows;
mod shader;
#[cfg(all(target_os = "android", target_arch = "aarch64"))]
pub(super) use android::{check, rows::Rows};
#[cfg(all(feature = "smol", target_os = "android", target_arch = "aarch64"))]
pub(crate) use android::resident::run_smol;

type Result<T> = std::result::Result<T, SubmissionError>;
const ADRENO_810: u32 = 0x4401_0000;
// Mesa lists this ID as a second generation A7xx part, FD735. The driver
// calls it Adreno 732.
const ADRENO_732: u32 = 0x4303_0b00;
const READ_ONLY: u32 = 1 << 24;
const GUARD: u32 = 0xa55a_9669;
const MARKER: u32 = 0x324c_4d21;
const WAIT_MS: u32 = 2000;
const CONTEXT_FLAGS: u32 = 0x52; // NO_GMEM_ALLOC | PREAMBLE | PER_CONTEXT_TS

/// The instructions used here are the same on both generations. The state
/// around a dispatch is not.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Generation {
    A7xx,
    A8xx,
}

/// The chips every shader check has passed on. A related ID is not enough:
/// a wrong register can hang the GPU for the whole device.
fn generation(chip_id: u32) -> Option<Generation> {
    match chip_id {
        ADRENO_732 => Some(Generation::A7xx),
        ADRENO_810 => Some(Generation::A8xx),
        _ => None,
    }
}

/// The chip ID and its generation, if this chip and driver version are known.
fn admit(identity: Identity) -> Result<(u32, Generation)> {
    let info = identity.info.map_err(|e| error(Stage::Identity, e))?;
    let version = identity
        .compatibility
        .map_err(|e| error(Stage::Identity, e))?;
    match generation(info.chip_id) {
        Some(generation) if version[..2] == [3, 14] => Ok((info.chip_id, generation)),
        _ => Err(error(Stage::Identity, 0)),
    }
}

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
    fn offset(&self, page: u64, flags: u32, size: u64) -> Result<i64> {
        // One write-combined allocation per buffer. Never map a CPU-selected GPU VA,
        // a cached allocation requiring explicit sync, or a driver guard as data.
        if !matches!(page, 4096 | 16384 | 65536)
            || self.id == 0
            || !size.is_multiple_of(page)
            || size == 0
            || size > 560 * 1024 * 1024
            || self.size != size
            || !self.gpu.is_multiple_of(page)
            || self.gpu == 0
            || self.gpu.checked_add(size).is_none()
            || !matches!(self.map_size, n if n == size || n == size + page)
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
    fn allocate(&self, flags: u32, size: u64) -> Result<Allocation>;
    fn map(&self, a: Allocation, offset: i64) -> Result<Self::Map>;
    fn write(&self, map: &mut Self::Map, words: &[u32]);
    fn read(&self, map: &Self::Map, words: &mut [u32]);
    fn create(&self) -> Result<(u32, u32)>;
    fn submit(&self, context: u32, ib: Allocation, out: Allocation, bytes: u64) -> Result<u32>;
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
    size: u64,
    live: Option<Allocation>,
    f: impl FnOnce(Allocation, &mut D::Map) -> Result<T>,
) -> Result<T> {
    let a = d.allocate(flags, size)?;
    // A repeated ID belongs to the outer scope. Never map or free it twice.
    if live.is_some_and(|other| other.id == a.id) {
        return Err(error(Stage::Allocate, 0));
    }
    let result = a.offset(d.page(), flags, size).and_then(|offset| {
        if live.is_some_and(|other| other.gpu < a.gpu + a.size && a.gpu < other.gpu + other.size) {
            return Err(error(Stage::Allocate, 0));
        }
        let mut map = d.map(a, offset)?;
        finish(f(a, &mut map), d.unmap(map))
    });
    if a.id == 0 {
        return result;
    }
    finish(result, d.free(a.id))
}

fn run(d: &impl Driver, kernel: Option<ShaderCheck>) -> Result<Submission> {
    let (chip_id, generation) = admit(d.identity())?;
    mapped(d, 0, d.page(), None, |out, data| {
        mapped(d, READ_ONLY, d.page(), Some(out), |ib, code| {
            let test = kernel
                .map(|k| shader::prepare(generation, k, ib, out))
                .transpose()?;
            let bytes = if let Some(t) = &test {
                d.write(data, &t.input);
                d.write(code, &t.code);
                t.command_bytes
            } else {
                d.write(data, &[GUARD, !MARKER, GUARD, GUARD]);
                d.write(code, &marker(out.gpu));
                16
            };
            let (ctx, flags) = d.create()?;
            if ctx == 0 {
                return Err(error(Stage::Context, 0));
            }
            if flags & CONTEXT_FLAGS != CONTEXT_FLAGS {
                return finish(Err(error(Stage::Context, 0)), d.destroy(ctx));
            }
            let result = d.submit(ctx, ib, out, bytes).and_then(|timestamp| {
                if timestamp == 0 {
                    return Err(error(Stage::Submit, 0));
                }
                d.wait(ctx, timestamp, WAIT_MS)?;
                if let Some(t) = &test {
                    let mut values = vec![0; t.input.len()];
                    d.read(data, &mut values);
                    t.validate(&values)?;
                } else {
                    let mut words = [0; 4];
                    d.read(data, &mut words);
                    if words != [GUARD, MARKER, GUARD, GUARD] {
                        return Err(error(Stage::Readback, 0));
                    }
                }
                Ok(Submission { chip_id, timestamp })
            });
            // Detach the context before either buffer can be released, even on
            // a timeout or an ambiguous submission error. Never resubmit.
            finish(result, d.destroy(ctx))
        })
    })
}

#[cfg(test)]
mod tests;
