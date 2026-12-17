//! Synchronous, single-request SM7635 compute session. Upload once, then
//! publish one immutable command batch per layer or output-head panel.
use super::*;
use crate::kernel::a8xx::inference::smol::{bind, build};
use crate::smol::Kind;
use std::collections::HashMap;

#[derive(Clone, Copy)]
struct Compiled {
    offset: u64,
    units: u32,
    groups: u32,
    constants: [u32; 12],
}
use crate::smol::{GUARD as CANARY, Model, Op, Run, Span};

const IB_BYTES: u64 = 256 * 1024;
const CODE_START: usize = 32 * 1024;

impl Mapping {
    fn upload(&mut self, src: &[f32]) {
        assert!(size_of_val(src) <= self.len);
        // SAFETY: the private mapping is large enough and no GPU submission
        // has occurred. No CPU reference aliases this device allocation.
        unsafe {
            ptr::copy_nonoverlapping(src.as_ptr(), self.base.as_ptr().cast(), src.len());
        }
    }
    fn word(&self, i: usize) -> u32 {
        assert!(i < self.len / 4);
        // SAFETY: bounded read after timestamp completion and a system barrier.
        unsafe { self.base.as_ptr().add(i).read_volatile() }
    }
}

struct Session<'a> {
    driver: &'a Kgsl,
    ctx: u32,
    ib: Allocation,
    out: Allocation,
    code: &'a mut Mapping,
    data: &'a Mapping,
    len: usize,
    words: Vec<u32>,
    images: HashMap<(Kind, usize, usize, usize), Compiled>,
    next: usize,
}
impl Session<'_> {
    fn batch(&mut self, ops: &[Op], read: Option<Span>) -> Result<Vec<f32>> {
        let invalid = || error(Stage::Submit, 0);
        if ops.is_empty() || ops.len() > 64 {
            return Err(invalid());
        }
        self.words.clear();
        for &op in ops {
            // Only the shape affects instructions. Addresses change on each
            // layer, and must pass the full bounds checks even on a cache hit.
            let key = (op.kind, op.a.len, op.b.len, op.out.len);
            let entry = if let Some(e) = self.images.get(&key) {
                *e
            } else {
                let d = build(op, self.out.gpu, self.len).map_err(|_| invalid())?;
                let bytes = d.image.bytes();
                if bytes.is_empty()
                    || !bytes.len().is_multiple_of(128)
                    || self.next + bytes.len() > IB_BYTES as usize
                    || !(1..=4096).contains(&d.groups)
                {
                    return Err(invalid());
                }
                let e = Compiled {
                    offset: self.next as u64,
                    units: (bytes.len() / 128) as u32,
                    groups: d.groups,
                    constants: d.constants,
                };
                // SAFETY: the reserved shader region follows the command
                // region, is bounded by IB_BYTES and each image is written once.
                unsafe {
                    ptr::copy_nonoverlapping(
                        bytes.as_ptr(),
                        self.code.base.as_ptr().cast::<u8>().add(self.next),
                        bytes.len(),
                    );
                }
                self.images.insert(key, e);
                self.next += bytes.len();
                e
            };
            let mut constants = entry.constants;
            bind(op, self.out.gpu, self.len, &mut constants).map_err(|_| invalid())?;
            self.words.extend(shader::commands(
                self.ib.gpu + entry.offset,
                entry.units,
                constants,
                entry.groups,
            ));
        }
        let cursor = self.words.len();
        if cursor * 4 > CODE_START {
            return Err(invalid());
        }
        // SAFETY: bounded by the verified IB size. The preceding submission
        // completed before the command storage can be reused.
        unsafe {
            ptr::copy_nonoverlapping(
                self.words.as_ptr(),
                self.code.base.as_ptr(),
                self.words.len(),
            );
        }
        let ts = self
            .driver
            .submit(self.ctx, self.ib, self.out, (cursor * 4) as u64)?;
        if ts == 0 {
            return Err(invalid());
        }
        self.driver.wait(self.ctx, ts, WAIT_MS)?;
        // SAFETY: order all GPU writes before CPU observations of WC memory.
        unsafe {
            std::arch::asm!("dsb sy", options(nostack, preserves_flags));
        }
        if let Some(s) = read {
            if s.end() > self.len {
                return Err(error(Stage::Readback, 0));
            }
            let values: Vec<_> = (s.start..s.end())
                .map(|i| f32::from_bits(self.data.word(i)))
                .collect();
            if values.iter().any(|v| !v.is_finite()) {
                return Err(error(Stage::Readback, 0));
            }
            Ok(values)
        } else {
            Ok(Vec::new())
        }
    }
}
pub(crate) fn run_smol(
    model: &mut Model,
    prompt: &[usize],
    limit: usize,
    trace: bool,
) -> std::result::Result<Run, String> {
    let d = open().map_err(|e| format!("{e:?}"))?;
    let identity = d.identity();
    if !matches!(identity.info,Ok(i) if i.chip_id==ADRENO_810)
        || !matches!(identity.compatibility, Ok([3, 14, _, _]))
    {
        return Err("unsupported Adreno identity".into());
    }
    let size = (model.bytes() as u64).next_multiple_of(d.page);
    if size > 560 * 1024 * 1024 || size == 0 {
        return Err("arena exceeds budget".into());
    }
    mapped(&d, 0, size, None, |out, data| {
        mapped(&d, READ_ONLY, IB_BYTES, Some(out), |ib, code| {
            let len = model.memory.len();
            data.upload(&model.memory);
            if !trace {
                // Only --verify needs host weights after the device upload.
                drop(std::mem::take(&mut model.memory));
            }
            let (ctx, flags) = d.create()?;
            if ctx == 0 {
                return Err(error(Stage::Context, 0));
            }
            if flags & CONTEXT_FLAGS != CONTEXT_FLAGS {
                return finish(Err(error(Stage::Context, 0)), d.destroy(ctx));
            }
            let mut session = Session {
                driver: &d,
                ctx,
                ib,
                out,
                code,
                data,
                len,
                words: Vec::new(),
                images: HashMap::new(),
                next: CODE_START,
            };
            let result = model.infer(prompt, limit, trace, |ops, read| {
                session.batch(ops, read).map_err(|e| format!("{e:?}"))
            });
            let outcome = if result.is_ok() && model.guards.iter().any(|&i| data.word(i) != CANARY)
            {
                Err(error(Stage::Readback, 0))
            } else {
                Ok(result)
            };
            finish(outcome, d.destroy(ctx))
        })
    })
    .map_err(|e| format!("{e:?}"))?
}
