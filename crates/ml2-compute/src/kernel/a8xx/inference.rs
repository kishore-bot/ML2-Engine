//! Experimental FP32 row programs. One invocation owns one complete row.
//! All memory references are generated from checked shapes and fixed bases.
use super::*;
#[cfg(all(
    feature = "smol",
    any(test, all(target_os = "android", target_arch = "aarch64"))
))]
pub(crate) mod smol;

#[derive(Clone, Copy, Debug)]
pub enum Inference {
    /// Left [rows,width], right [width], output [rows].
    MatVec { scale: f32 },
    /// Left [rows,width], right [width], output [rows,width].
    RmsNorm { epsilon: f32 },
    /// Stable row softmax over visible positions. No second input.
    Softmax,
}

#[derive(Debug)]
pub struct RowDispatch {
    pub image: Image,
    pub groups: u32,
    pub constants: [u32; 12],
}

impl Inference {
    /// Row widths up to 128. Only a single row may have a non-power-of-two
    /// width. For causal attention pass only the visible prefix to softmax.
    pub fn emit_a8xx(
        self,
        rows: u32,
        width: u32,
        left: Range<u64>,
        right: Option<Range<u64>>,
        output: Range<u64>,
    ) -> Result<RowDispatch, LayoutError> {
        if rows == 0
            || !(1..=128).contains(&width)
            || (rows != 1 && !width.is_power_of_two())
            || rows > MAX_ELEMENTS / width
        {
            return Err(LayoutError::Length);
        }
        let (scale, epsilon) = match self {
            Self::MatVec { scale } if scale.is_finite() => (scale, 0.),
            Self::RmsNorm { epsilon } if epsilon.is_finite() && epsilon > 0. => (1., epsilon),
            Self::Softmax => (1., 0.),
            _ => return Err(LayoutError::Bounds),
        };
        let count = u64::from(rows * width);
        let mut constants = [0; 12];
        let mut bind = |slot: usize, r: Range<u64>, n: u64| {
            if !r.start.is_multiple_of(4) {
                return Err(LayoutError::Unaligned);
            }
            if r.start == 0 || r.end.saturating_sub(r.start) < 4 * n {
                return Err(LayoutError::Bounds);
            }
            constants[slot] = r.start as u32;
            constants[slot + 1] = (r.start >> 32) as u32;
            Ok(r.start..r.start + 4 * n)
        };
        let out = bind(
            4,
            output,
            if matches!(self, Self::MatVec { .. }) {
                u64::from(rows)
            } else {
                count
            },
        )?;
        let overlap = |r: Range<u64>| r.start < out.end && out.start < r.end;
        if overlap(bind(0, left, count)?) {
            return Err(LayoutError::Overlap);
        }
        match (self, right) {
            (Self::Softmax, None) => (),
            (Self::Softmax, Some(_)) | (_, None) => return Err(LayoutError::Bounds),
            (_, Some(r)) => {
                if overlap(bind(2, r, width.into())?) {
                    return Err(LayoutError::Overlap);
                }
            }
        }
        constants[6..].copy_from_slice(&[
            rows,
            (1. / width as f32).to_bits(),
            epsilon.to_bits(),
            scale.to_bits(),
            (-1f32).to_bits(),
            std::f32::consts::LOG2_E.to_bits(),
        ]);
        Ok(RowDispatch {
            image: program(self, width),
            groups: rows.div_ceil(GROUP_SIZE),
            constants,
        })
    }
}

const ROW: u64 = 11;
const ZERO: u64 = 12;
const X: u64 = 15;
const W: u64 = 16;
const SUM: u64 = 17;
const NEG_MAX: u64 = 18;
const MAX_F: u64 = 2;
const RCP: u64 = 0;
const RSQ: u64 = 1;
const EXP2: u64 = 3;

struct Code(Vec<u64>);
const TMP: u64 = 20;
impl Code {
    fn stride(&mut self, reg: u64, src: u64, step: usize) {
        // Shift and add fixed strides. Caller reserves TMP for this sequence.
        let mut bits = step;
        self.op(SHL, reg, src, IMMEDIATE | u64::from(bits.trailing_zeros()));
        bits &= bits - 1;
        while bits != 0 {
            self.op(SHL, TMP, src, IMMEDIATE | u64::from(bits.trailing_zeros()));
            self.op(ADD, reg, reg, TMP);
            bits &= bits - 1;
        }
    }

    fn op(&mut self, op: u64, dst: u64, a: u64, b: u64) {
        self.0.extend([alu(op, dst, a, b) | SY | SS, NON_ALU_DELAY]);
    }
    fn special(&mut self, op: u64, dst: u64) {
        let word = (4 << 61) | (op << 53) | (1 << 52) | (dst << 32) | dst;
        self.0.extend([word | SY | SS, NON_ALU_DELAY]);
    }
    fn read(&mut self, dst: u64, column: u32) {
        let (base, reg) = if dst == X { (0u64, ROW) } else { (2, ZERO) };
        let offset = reg + 2 * u64::from(column / 64);
        let bytes = u64::from(column % 64) * 4;
        self.0.push(
            GLOBAL | (dst << 32) | (bytes << 41) | (1 << 22) | (base << 14) | (offset << 1) | 1,
        );
    }
    fn write(&mut self, src: u64, reg: u64, column: u32) {
        let offset = reg + 2 * u64::from(column / 64);
        let bytes = u64::from(column % 64) * 4;
        self.0.extend([
            GLOBAL
                | (3 << 54)
                | (1 << 52)
                | (4 << 41)
                | (1 << 40)
                | (offset << 32)
                | (bytes << 14)
                | (src << 1),
            SY | SS,
        ]);
    }
    fn exponential(&mut self, column: u32) {
        self.read(X, column);
        self.op(ADD_F, X, X, NEG_MAX);
        self.op(MUL_F, X, X, 0x100b);
        self.special(EXP2, X);
    }
}

fn program(kernel: Inference, width: u32) -> Image {
    let mut code = Code(prologue());
    code.op(SUB, ZERO, INDEX, INDEX);
    code.stride(ROW, INDEX, width as usize * 4);
    if width > 64 {
        code.op(ADD, ROW + 2, ROW, IMMEDIATE | 256);
        code.op(ADD, ZERO + 2, ZERO, IMMEDIATE | 256);
    }
    if matches!(kernel, Inference::Softmax) {
        code.read(X, 0);
        code.op(MAX_F, NEG_MAX, X, X);
        for i in 1..width {
            code.read(X, i);
            code.op(MAX_F, NEG_MAX, NEG_MAX, X);
        }
        code.op(MUL_F, NEG_MAX, NEG_MAX, 0x100a);
    }
    code.op(ADD, SUM, ZERO, ZERO);
    for i in 0..width {
        match kernel {
            Inference::MatVec { .. } => {
                code.read(X, i);
                code.read(W, i);
                code.op(MUL_F, X, X, W);
            }
            Inference::RmsNorm { .. } => {
                code.read(X, i);
                code.op(MUL_F, X, X, X);
            }
            Inference::Softmax => code.exponential(i),
        }
        code.op(ADD_F, SUM, SUM, X);
    }
    match kernel {
        Inference::MatVec { .. } => {
            code.op(MUL_F, SUM, SUM, 0x1009);
            code.write(SUM, OFFSET, 0);
        }
        Inference::RmsNorm { .. } => {
            code.op(MUL_F, SUM, SUM, 0x1007);
            code.op(ADD_F, SUM, SUM, 0x1008);
            code.special(RSQ, SUM);
            for i in 0..width {
                code.read(X, i);
                code.read(W, i);
                code.op(MUL_F, X, X, SUM);
                code.op(MUL_F, X, X, W);
                code.write(X, ROW, i);
            }
        }
        Inference::Softmax => {
            code.special(RCP, SUM);
            for i in 0..width {
                code.exponential(i);
                code.op(MUL_F, X, X, SUM);
                code.write(X, ROW, i);
            }
        }
    }
    finish(code.0)
}
