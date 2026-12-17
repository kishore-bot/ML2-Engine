//! Fixed-size FP32 SmolLM2 kernels. All address arithmetic is a bounded
//! multiple of the workgroup or invocation ID. No device loops or pointers
//! from tensor contents are used.
use super::*;
use crate::smol::{Kind, LANES, Op};
const EXTRA: u64 = 21;

impl Code {
    fn fetch(&mut self, dst: u64, base: u64, offset: u64, bytes: u64) {
        debug_assert!(bytes < 256);
        self.0.push(
            GLOBAL | (dst << 32) | (bytes << 41) | (1 << 22) | (base << 14) | (offset << 1) | 1,
        );
    }
    fn row_dot(&mut self, k: usize) {
        self.op(SUB, SUM, INDEX, INDEX);
        for i in 0..k as u32 {
            self.read(X, i);
            self.read(W, i);
            self.op(MUL_F, X, X, W);
            self.op(ADD_F, SUM, SUM, X);
        }
    }
}

pub(crate) fn bind(op: Op, gpu: u64, arena: usize, c: &mut [u32; 12]) -> Result<(), LayoutError> {
    if !op.valid(arena)
        || arena > MAX_ELEMENTS as usize
        || !gpu.is_multiple_of(4)
        || gpu == 0
        || gpu.checked_add(4 * arena as u64).is_none()
    {
        return Err(LayoutError::Bounds);
    }
    for (i, s) in [(0, op.a), (2, op.b), (4, op.out), (8, op.aux)] {
        if s.len != 0 {
            let base = gpu + 4 * s.start as u64;
            c[i] = base as u32;
            c[i + 1] = (base >> 32) as u32;
        }
    }
    Ok(())
}

pub(crate) fn build(op: Op, gpu: u64, arena: usize) -> Result<RowDispatch, LayoutError> {
    let mut c = [0; 12];
    let mut groups = op.out.len.div_ceil(64);
    c[6] = op.out.len as u32;
    c[7] = (1f32 / 576.).to_bits();
    c[10] = (-1f32).to_bits();
    c[11] = std::f32::consts::LOG2_E.to_bits();
    bind(op, gpu, arena, &mut c)?;
    let mut p = Code(prologue());
    match op.kind {
        Kind::Dot(width) => {
            // One group per row. Each active lane covers strided
            // elements. The final partials use a compact [row, tile] layout.
            let k = LANES;
            groups = op.out.len / k;
            c[6] = k as u32;
            p.0[0] = alu(SUB, GROUP_BASE, LOCAL_X, LOCAL_X);
            p.stride(ROW, GROUP_X, width * 4);
            p.op(ADD, ROW, ROW, OFFSET);
            p.stride(ZERO, INDEX, 4);
            p.stride(EXTRA, GROUP_X, k * 4);
            p.op(ADD, EXTRA, EXTRA, OFFSET);
            // Adjacent lanes read adjacent columns of a GGUF row. Advance
            // both cursors by the number of live lanes for each iteration.
            c[7] = (k * 4) as u32;
            p.op(SUB, SUM, INDEX, INDEX);
            for i in 0..width / k {
                if i != 0 {
                    p.op(ADD, ROW, ROW, 0x1007);
                    p.op(ADD, ZERO, ZERO, 0x1007);
                }
                p.read(X, 0);
                p.read(W, 0);
                p.op(MUL_F, X, X, W);
                p.op(ADD_F, SUM, SUM, X);
            }
            p.write(SUM, EXTRA, 0);
        }
        Kind::Reduce(k) => {
            p.stride(ROW, INDEX, k * 4);
            p.op(SUB, SUM, INDEX, INDEX);
            for i in 0..k {
                p.read(X, i as u32);
                p.op(ADD_F, SUM, SUM, X);
            }
            p.write(SUM, OFFSET, 0);
        }
        Kind::Norm => {
            // The squared norm is the result of projecting x against itself.
            p.op(SUB, ZERO, INDEX, INDEX);
            p.fetch(SUM, 8, ZERO, 0);
            p.fetch(X, 0, OFFSET, 0);
            p.fetch(W, 2, OFFSET, 0);
            p.op(MUL_F, SUM, SUM, 0x1007);
            // c2.xy holds a pointer, so epsilon lives in the
            // unused constant slot c2.z for this program.
            c[10] = 1e-5f32.to_bits();
            p.op(ADD_F, SUM, SUM, 0x100a);
            p.special(RSQ, SUM);
            p.op(MUL_F, X, X, SUM);
            p.op(MUL_F, X, X, W);
            p.write(X, OFFSET, 0);
        }
        Kind::Rope => {
            c[6] /= 2;
            groups = (c[6] as usize).div_ceil(64);
            p.stride(ROW, INDEX, 8);
            p.fetch(X, 0, ROW, 0);
            p.fetch(W, 0, ROW, 4);
            p.fetch(SUM, 2, ROW, 0);
            p.fetch(EXTRA, 2, ROW, 4);
            p.op(MUL_F, 18, X, SUM);
            p.op(MUL_F, 19, W, EXTRA);
            p.op(MUL_F, 19, 19, 0x100a);
            p.op(ADD_F, 18, 18, 19);
            p.op(MUL_F, X, X, EXTRA);
            p.op(MUL_F, W, W, SUM);
            p.op(ADD_F, X, X, W);
            p.write(18, ROW, 0);
            p.write(X, ROW, 1);
        }
        Kind::SiluGate | Kind::Add => {
            p.fetch(X, 0, OFFSET, 0);
            p.fetch(W, 2, OFFSET, 0);
            if op.kind == Kind::Add {
                p.op(ADD_F, X, X, W);
            } else {
                c[7] = (-std::f32::consts::LOG2_E).to_bits();
                c[8] = 1f32.to_bits();
                p.op(MUL_F, SUM, X, 0x1007);
                p.special(EXP2, SUM);
                p.op(ADD_F, SUM, SUM, 0x1008);
                p.special(RCP, SUM);
                p.op(MUL_F, X, X, SUM);
                p.op(MUL_F, X, X, W);
            }
            p.write(X, OFFSET, 0);
        }
        Kind::Scores => {
            let n = op.out.len / 3;
            groups = 3;
            c[6] = n as u32;
            p.0[0] = alu(SUB, GROUP_BASE, LOCAL_X, LOCAL_X);
            p.stride(ROW, INDEX, 256);
            p.stride(ZERO, GROUP_X, 256);
            p.stride(EXTRA, GROUP_X, n * 4);
            p.op(ADD, OFFSET, OFFSET, EXTRA);
            p.row_dot(64);
            c[9] = 0.125f32.to_bits();
            p.op(MUL_F, SUM, SUM, 0x1009);
            p.write(SUM, OFFSET, 0);
        }
        Kind::Softmax => {
            c[6] = 3;
            return Ok(RowDispatch {
                image: program(Inference::Softmax, (op.out.len / 3) as u32),
                groups: 1,
                constants: c,
            });
        }
        Kind::Values => {
            p.stride(ZERO, GROUP_X, op.b.len / 3 * 4);
            p.stride(ROW, LOCAL_X, 4);
            p.op(SUB, SUM, INDEX, INDEX);
            // V is position-major with 192 channels. Advance one time
            // step per probability without materializing a transpose.
            c[7] = 192 * 4;
            for i in 0..op.b.len / 3 {
                if i != 0 {
                    p.op(ADD, ROW, ROW, 0x1007);
                }
                p.fetch(X, 0, ROW, 0);
                p.read(W, i as u32);
                p.op(MUL_F, X, X, W);
                p.op(ADD_F, SUM, SUM, X);
            }
            p.write(SUM, OFFSET, 0);
        }
    }
    Ok(RowDispatch {
        image: finish(p.0),
        groups: groups as u32,
        constants: c,
    })
}
