//! Row products with the bits of the CPU kernels.
//!
//! One lane owns one row of an eight-row interleaved matrix, or two in Q4_K,
//! and adds its blocks in order. The programs for Q4_K and Q6_K are in `k`.
//! The CPU adds each block with one fused multiply-add. These GPUs have none,
//! so a program computes the product and the sum with their exact errors and
//! rounds once at the end (Boldo and Melquiond, "Emulation of FMA and correctly
//! rounded sums").
use super::*;
use crate::device::{Activation, RowFormat};
mod k;

/// Slots after the block addresses, see `Head::words`.
const OUT: usize = 0;
const LANES: usize = 2;
const STRIDE: usize = 3;
const SPLIT: usize = 5;
const XF0: usize = 6;
const SPILL: usize = 7;
const X0F: usize = 9;
const X03: usize = 10;
const X0C: usize = 11;
const X30: usize = 12;
const XC0: usize = 13;
const X3C: usize = 14;
const FIXED: usize = 16;
/// Blocks whose weights are loaded and computed together.
const BATCH: usize = 2;

const MUL_U24: u64 = 48;
const ADD_S: u64 = 17;
const MIN_U: u64 = 22;
const AND: u64 = 28;
const OR: u64 = 29;
const XOR: u64 = 31;
const SHR: u64 = 55;
const ASHR: u64 = 56;
/// Negates a float source of `alu`.
const NEG: u64 = 1 << 14;

const ROW: u64 = 4;
const SCALE_ROW: u64 = 5;
const TMP: u64 = 6;
const ZERO: u64 = 7;
const ACC: u64 = 11;
const SCALE: u64 = 12;
const BANK: u64 = 16;
const WORK: u64 = BANK + 8 * BATCH as u64;

/// What a program depends on.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct Shape {
    pub format: RowFormat,
    pub blocks: usize,
    /// Starts from the sums of the slice before.
    pub resume: bool,
    /// Writes scores, not sums for the next slice.
    pub last: bool,
    /// Cycles after which an ALU instruction can read the result of another.
    pub lag: usize,
}

/// Single-pointer header constants for small formats (`Q4_0`, `Q8`, `Q8Top`).
const S_WEIGHTS: usize = 0;
const S_OUT: usize = 2;
const S_LANES: usize = 4;
const S_STRIDE: usize = 5;
const S_X80: usize = 6;
const S_SPLIT: usize = 7;
const S_XF0: usize = 8;
const S_X0F: usize = 9;
const S_X88: usize = 10;
const S_HEADER_WORDS: usize = 16;

/// Blocks of one program. A wider matrix runs in slices that continue from the
/// stored sums of the one before. The activation of a full slice has to end on
/// 16 constants.
pub(crate) const fn max_blocks(format: RowFormat) -> usize {
    match format {
        // Single-pointer 16-word header leaves 1008 constant words -> 96 * 10 = 960.
        // Qwen3 1.7B ffn_down (192 blocks) drops from 3 slices to 2.
        RowFormat::Q4_0 | RowFormat::Q8 | RowFormat::Q8Top => 96,
        RowFormat::Q4K | RowFormat::Q6K | RowFormat::Q6Top => 10,
    }
}

const fn is_small(format: RowFormat) -> bool {
    matches!(format, RowFormat::Q4_0 | RowFormat::Q8 | RowFormat::Q8Top)
}

/// Constants of one activation block.
pub(crate) const fn block_len(format: RowFormat) -> usize {
    match format {
        // 32 activations, scale, bias.
        RowFormat::Q4_0 | RowFormat::Q8 | RowFormat::Q8Top => 10,
        RowFormat::Q4K | RowFormat::Q6K | RowFormat::Q6Top => k::BLOCK_WORDS,
    }
}

/// Vec4 registers of a program.
pub(crate) const fn registers(format: RowFormat) -> u32 {
    match format {
        RowFormat::Q4_0 | RowFormat::Q8 | RowFormat::Q8Top => {
            ((WORK + 8 * BATCH as u64) / 4) as u32
        }
        RowFormat::Q4K | RowFormat::Q6K | RowFormat::Q6Top => k::REGISTERS,
    }
}

/// Constant words before the activations. State loads start on 16 words.
pub(crate) const fn head_words(format: RowFormat, blocks: usize) -> usize {
    if is_small(format) {
        S_HEADER_WORDS
    } else {
        (2 * blocks + FIXED).next_multiple_of(16)
    }
}

/// Addresses and size of one launch.
pub(crate) struct Head {
    /// First byte of the first block.
    pub weights: u64,
    pub out: u64,
    /// Room for a second sum per row between slices.
    pub spill: u64,
    pub lanes: u32,
    /// Bytes of one row.
    pub stride: usize,
}

impl Head {
    pub fn words(&self, shape: Shape) -> Vec<u32> {
        let total = head_words(shape.format, shape.blocks);
        let mut c = Vec::with_capacity(total);
        let halves = |a: u64| [a as u32, (a >> 32) as u32];
        if is_small(shape.format) {
            c.extend(halves(self.weights));
            c.extend(halves(self.out));
            c.extend([
                self.lanes,
                8 * self.stride as u32,
                0x8080_8080,
                0xffff_f000,
                0xf0f0_f0f0,
                0x0f0f_0f0f,
                0x8888_8888,
            ]);
            c.resize(total, 0);
            return c;
        }
        for b in 0..shape.blocks {
            c.extend(halves(
                self.weights + (8 * shape.format.block_bytes() * b) as u64,
            ));
        }
        c.extend(halves(self.out));
        c.extend([
            self.lanes,
            8 * self.stride as u32,
            0x8080_8080,
            0xffff_f000,
            0xf0f0_f0f0,
        ]);
        c.extend(halves(self.spill));
        c.extend([0x0f0f_0f0f, 0x0303_0303, 0x0c0c_0c0c]);
        c.extend([0x3030_3030, 0xc0c0_c0c0, 0x3c3c_3c3c, 0x8888_8888]);
        c.resize(total, 0);
        c
    }
}

/// Appends the constants of one activation block.
pub(crate) fn block_words(format: RowFormat, x: Activation, out: &mut Vec<u32>) {
    let (values, scale) = match x {
        Activation::Small { values, scale } => (values, scale),
        Activation::K { .. } => return k::block_words(format, x, out),
    };
    let words = values.as_chunks::<4>().0;
    let sum: i32 = values.iter().map(|&v| i32::from(v as i8)).sum();
    // The dot product takes unsigned weights, w + 128. The first pass wants
    // twice the centered weight, 2 * w + 15 with w a multiple of 16.
    let (scale, bias) = match format {
        RowFormat::Q8Top => (scale * 0.5, 15 - 2 * 128),
        _ => (scale, -128),
    };
    out.extend(words.iter().map(|&w| u32::from_le_bytes(w)));
    out.extend([scale.to_bits(), (bias * sum) as u32]);
}

struct Op {
    word: u64,
    reads: Vec<u64>,
    writes: u64,
}

/// ALU instructions of one batch, before scheduling.
#[derive(Default)]
struct Batch(Vec<Op>);

impl Batch {
    fn alu(&mut self, op: u64, dst: u64, a: u64, b: u64) {
        let gpr = |v: u64| (v & !NEG < 192).then_some(v & !NEG);
        let reads = [gpr(a), gpr(b)].into_iter().flatten().collect();
        self.word(alu(op, dst, a, b), reads, dst);
    }

    fn word(&mut self, word: u64, reads: Vec<u64>, writes: u64) {
        self.0.push(Op {
            word,
            reads,
            writes,
        });
    }

    /// dst = dot(signed bytes of constant x, unsigned bytes of w) + acc
    fn dot(&mut self, dst: u64, x: u64, w: u64, acc: u64) {
        let word = (3 << 61) | (13 << 55) | (1 << 46) | (3 << 13);
        let word = word | (dst << 32) | (w << 47) | (acc << 16) | x;
        self.word(word, vec![w, acc], dst);
    }

    /// dst = a * b + c on integers, with a and b in 24 bits.
    fn mad24(&mut self, dst: u64, a: u64, b: u64, c: u64) {
        let word = (3 << 61) | (5 << 55) | (dst << 32) | (b << 47) | (c << 16) | a;
        self.word(word, vec![a, b, c], dst);
    }

    /// dst = a * b + c, rounded twice. `negate` subtracts c.
    fn mad(&mut self, dst: u64, a: u64, b: u64, c: u64, negate: bool) {
        let word = (3 << 61) | (7 << 55) | (u64::from(negate) << 31);
        let word = word | (dst << 32) | (b << 47) | (c << 16) | a;
        self.word(word, vec![a, b, c], dst);
    }

    /// F32 from the I32 register `src`, or from F16 in the low half of it.
    fn float(&mut self, dst: u64, src: u64, half: bool) {
        let (kind, reg) = if half { (0, 2 * src) } else { (5, src) };
        // Large integers round to even, as on the CPU.
        let round = if half { 0 } else { 1 << 55 };
        let word = (1 << 61) | round | (kind << 50) | (1 << 46) | (dst << 32) | reg;
        self.word(word, vec![src], dst);
    }

    /// s = a + b and its exact error e. Uses two temporaries.
    fn two_sum(&mut self, [s, e]: [u64; 2], a: u64, b: u64, [t, u]: [u64; 2]) {
        self.alu(ADD_F, s, a, b);
        self.alu(ADD_F, e, s, a | NEG);
        self.alu(ADD_F, t, s, e | NEG);
        self.alu(ADD_F, u, b, e | NEG);
        self.alu(ADD_F, t, a, t | NEG);
        self.alu(ADD_F, e, u, t);
    }

    /// acc += f * d with one rounding. `w` are eight and `v` seven free
    /// registers, of which v[3] may be f and v[4] d. `mask` keeps 12 bits of
    /// a significand, so every partial product of two floats is exact.
    fn fused(&mut self, acc: u64, f: u64, d: u64, mask: u64, w: [u64; 8], v: [u64; 8]) {
        let [p, sh, dh, sl, dl, e, tl, z] = w;
        self.alu(MUL_F, p, f, d);
        self.alu(AND, sh, f, mask);
        self.alu(AND, dh, d, mask);
        self.alu(ADD_F, sl, f, sh | NEG);
        self.alu(ADD_F, dl, d, dh | NEG);
        self.mad(e, dh, sh, p, true);
        for (a, b) in [(dh, sl), (dl, sh), (dl, sl)] {
            self.mad(e, a, b, e, false);
        }
        let (th, vl, vh, err) = (v[5], v[6], v[7], sl);
        self.two_sum([th, tl], acc, e, [v[0], v[1]]);
        self.two_sum([vh, vl], p, th, [v[2], v[3]]);
        self.two_sum([z, err], tl, vl, [v[0], v[1]]);
        // Round z to odd: toward zero, then set the last bit if inexact.
        let (inexact, away) = (v[2], v[3]);
        self.alu(SHL, inexact, err, IMMEDIATE | 1);
        self.alu(MIN_U, inexact, inexact, IMMEDIATE | 1);
        self.alu(XOR, away, z, err);
        self.alu(SHR, away, away, IMMEDIATE | 31);
        self.alu(AND, away, away, inexact);
        self.alu(SUB, z, z, away);
        self.alu(OR, z, z, inexact);
        self.alu(ADD_F, acc, vh, z);
    }

    /// Longest path first. An ALU result can be read `lag` cycles later.
    fn schedule(self, lag: usize, code: &mut Vec<u64>) {
        let ops = self.0;
        let mut after: Vec<Vec<(usize, usize)>> = vec![vec![]; ops.len()];
        let mut height = vec![1usize; ops.len()];
        for (i, q) in ops.iter().enumerate() {
            for (j, p) in ops[..i].iter().enumerate() {
                if q.reads.contains(&p.writes) {
                    after[i].push((j, lag));
                } else if p.writes == q.writes || p.reads.contains(&q.writes) {
                    after[i].push((j, 1));
                }
            }
        }
        for i in (0..ops.len()).rev() {
            for &(j, lag) in &after[i] {
                height[j] = height[j].max(height[i] + lag);
            }
        }
        let mut at = vec![None; ops.len()];
        let (mut cycle, mut idle, mut left) = (0, 0, ops.len());
        while left > 0 {
            let ready = |i: &usize| {
                at[*i].is_none()
                    && after[*i]
                        .iter()
                        .all(|&(j, lag)| at[j].is_some_and(|t: usize| t + lag <= cycle))
            };
            let next = (0..ops.len())
                .filter(ready)
                .max_by_key(|&i| (height[i], ops.len() - i));
            if let Some(i) = next {
                if idle > 0 {
                    code.push((idle - 1) << 40);
                    idle = 0;
                }
                code.push(ops[i].word);
                at[i] = Some(cycle);
                left -= 1;
            } else {
                idle += 1;
            }
            cycle += 1;
        }
        code.push(ALU_DELAY);
    }
}

/// Load `size` values of an IR3 type from constant address `base` + register.
fn load(kind: u64, size: u64, dst: u64, base: u64, offset: u64, bytes: u64) -> u64 {
    (6 << 61)
        | (kind << 49)
        | (size << 24)
        | (3 << 22)
        | (1 << 13)
        | (dst << 32)
        | (bytes << 41)
        | (base << 14)
        | (offset << 1)
        | 1
}

/// Store a register `bytes` after constant address `base` + register.
fn store_word(src: u64, base: usize, offset: u64, bytes: u64) -> u64 {
    GLOBAL
        | (3 << 54)
        | (1 << 52)
        | ((base as u64) << 41)
        | (1 << 40)
        | (offset << 32)
        | (bytes << 14)
        | (src << 1)
}

pub(crate) fn program(shape: Shape) -> Image {
    assert!((1..=max_blocks(shape.format)).contains(&shape.blocks));
    match shape.format {
        RowFormat::Q4_0 | RowFormat::Q8 | RowFormat::Q8Top => small(shape),
        RowFormat::Q4K => k::q4(shape),
        RowFormat::Q6K => k::q6(shape),
        RowFormat::Q6Top => k::q6_top(shape),
    }
}

/// Q4_0, Q8_0, or the top bits of Q8_0. Every slice writes its sums where the
/// scores go. Uses a single 64-bit weights base pointer (`c[S_WEIGHTS]`) and
/// advances `ROW` / `SCALE_ROW` across blocks, allowing 96 blocks per slice.
fn small(shape: Shape) -> Image {
    let Shape { format, blocks, .. } = shape;
    let c = |i: usize| 0x1000 | i as u64;
    let block_step = 8 * format.block_bytes() as u64;
    // Four columns of a row lie together, eight without the low bits.
    let q4 = format == RowFormat::Q4_0;
    let top = format == RowFormat::Q8Top;
    let (row_shift, row_step) = if top { (2, 32) } else { (3, 64) };
    let mut code = prologue();
    code[4] = alu(CMP, PREDICATE, INDEX, c(S_LANES)) | GE;
    for (op, dst, a, b) in [
        (SHR, ROW, INDEX, IMMEDIATE | 3),
        (AND, TMP, INDEX, IMMEDIATE | 7),
        (MUL_U24, ROW, ROW, c(S_STRIDE)),
        (SHL, SCALE_ROW, TMP, IMMEDIATE | 1),
        (SHL, TMP, TMP, IMMEDIATE | row_shift),
        (ADD, SCALE_ROW, SCALE_ROW, ROW),
        (ADD, ROW, ROW, TMP),
        (ADD, ROW, ROW, IMMEDIATE | 16),
        (SUB, ZERO, INDEX, INDEX),
        (SUB, ACC, INDEX, INDEX),
    ] {
        code.extend([alu(op, dst, a, b), NON_ALU_DELAY]);
    }
    if shape.resume {
        code.push(load(3, 1, ACC, S_OUT as u64, OFFSET, 0));
    }
    // For Q4_0 and Q8Top, `block_step` is 144 bytes, so both blocks of a
    // batch fit inside the 0..=255 immediate byte offset of `load`.
    let q8_full = format == RowFormat::Q8;
    for first in (0..blocks).step_by(BATCH) {
        let count = BATCH.min(blocks - first);
        for j in 0..count as u64 {
            let near_base = if q8_full {
                if j > 0 {
                    // The loads before may not have read `ROW` yet. Without SS
                    // the Adreno 732 computed wrong rows.
                    code.extend([
                        alu(ADD, ROW, ROW, IMMEDIATE | block_step) | SS,
                        NON_ALU_DELAY,
                        alu(ADD, SCALE_ROW, SCALE_ROW, IMMEDIATE | block_step),
                        NON_ALU_DELAY,
                    ]);
                }
                0
            } else {
                block_step * j
            };
            if q4 {
                for k in 0..2 {
                    code.push(load(
                        3,
                        2,
                        BANK + 8 * j + 4 + 2 * k,
                        S_WEIGHTS as u64,
                        ROW,
                        near_base + row_step * k,
                    ));
                }
            } else {
                for k in 0..4 {
                    let (size, dst) = if top { (1, 4 + k) } else { (2, 2 * k) };
                    code.push(load(
                        3,
                        size,
                        BANK + 8 * j + dst,
                        S_WEIGHTS as u64,
                        ROW,
                        near_base + row_step * k,
                    ));
                }
            }
            code.push(load(
                0,
                1,
                2 * (SCALE + j),
                S_WEIGHTS as u64,
                SCALE_ROW,
                near_base,
            ));
        }
        code.push(SY);
        let mut batch = Batch::default();
        // Advance block offsets at the start of the batch so the adds execute
        // in parallel with the dot products and software FMA.
        if first + count < blocks {
            let advance = if q8_full {
                block_step
            } else {
                block_step * count as u64
            };
            batch.alu(ADD, ROW, ROW, IMMEDIATE | advance);
            batch.alu(ADD, SCALE_ROW, SCALE_ROW, IMMEDIATE | advance);
        }
        for j in 0..count {
            let w: [u64; 8] = std::array::from_fn(|i| BANK + (8 * j + i) as u64);
            let v: [u64; 8] = std::array::from_fn(|i| WORK + (8 * j + i) as u64);
            let x = head_words(format, blocks) + block_len(format) * (first + j);
            if q4 {
                // Each byte of Wide4 is (file_byte ^ 0x88), packing low nibbles
                // for columns 0..16 and high nibbles for columns 16..32. XORing
                // 0x88 restores unsigned file nibbles (value + 8) in [0, 15].
                for k in 0..4 {
                    batch.alu(XOR, w[4 + k], w[4 + k], c(S_X88));
                    batch.alu(AND, w[k], w[4 + k], c(S_X0F));
                    batch.alu(SHR, w[4 + k], w[4 + k], IMMEDIATE | 4);
                    batch.alu(AND, w[4 + k], w[4 + k], c(S_X0F));
                }
            } else if top {
                // The low nibbles are columns 0 to 16, the high ones the rest.
                for k in 0..4 {
                    batch.alu(SHL, w[k], w[4 + k], IMMEDIATE | 4);
                    batch.alu(AND, w[k], w[k], c(S_XF0));
                    batch.alu(AND, w[4 + k], w[4 + k], c(S_XF0));
                }
            }
            // Three sums, so that dot products need not wait for each other.
            for (k, &w) in w.iter().enumerate() {
                if !q4 {
                    batch.alu(XOR, w, w, c(S_X80));
                }
                let sum = v[k % 3];
                batch.dot(sum, c(x + k), w, if k < 3 { ZERO } else { sum });
            }
            let (f, d) = (v[3], v[4]);
            batch.float(d, SCALE + j as u64, true);
            batch.alu(MUL_F, d, d, c(x + 8));
            batch.alu(ADD_S, v[1], v[1], v[2]);
            batch.alu(ADD_S, v[0], v[0], v[1]);
            if q4 {
                // The shared Q8 bias is -128 * sum(x); shifting right by 4
                // yields exact -8 * sum(x) for the (value + 8) nibbles.
                batch.alu(ADD_S, v[5], ZERO, c(x + 9));
                batch.alu(ASHR, v[5], v[5], IMMEDIATE | 4);
                batch.alu(ADD_S, v[0], v[0], v[5]);
            } else {
                if top {
                    batch.alu(SHL, v[0], v[0], IMMEDIATE | 1);
                }
                batch.alu(ADD_S, v[0], v[0], c(x + 9));
            }
            batch.float(f, v[0], false);
            batch.fused(ACC, f, d, c(S_SPLIT), w, v);
        }
        batch.schedule(shape.lag, &mut code);
    }
    code.extend([NON_ALU_DELAY, store_word(ACC, S_OUT, OFFSET, 0), SY | SS]);
    finish(code)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// `Batch::fused` in Rust, one operation per instruction.
    fn emulate(acc: f32, f: f32, d: f32) -> f32 {
        let two_sum = |a: f32, b: f32| {
            let s = a + b;
            let e = s - a;
            (s, (b - e) + (a - (s - e)))
        };
        let high = |v: f32| f32::from_bits(v.to_bits() & 0xffff_f000);
        let p = f * d;
        let (sh, dh) = (high(f), high(d));
        let (sl, dl) = (f - sh, d - dh);
        let e = dl * sl + (dl * sh + (dh * sl + (dh * sh - p)));
        let (th, tl) = two_sum(acc, e);
        let (vh, vl) = two_sum(p, th);
        let (z, err) = two_sum(tl, vl);
        let inexact = (err.to_bits() << 1).min(1);
        let away = (z.to_bits() ^ err.to_bits()) >> 31 & inexact;
        vh + f32::from_bits((z.to_bits() - away) | inexact)
    }

    #[test]
    fn emulated_sum_has_the_bits_of_a_fused_one() {
        let mut state = 0x9e37_79b9_7f4a_7c15u64;
        let mut random = || {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            state
        };
        // An F16 scale, also subnormal: 11 bits times a power of two.
        let scale = |v: u64| (v % 2048) as f32 * 2f32.powi((v >> 11) as i32 % 30 - 24);
        let mut twice = 0;
        for _ in 0..4000 {
            let mut acc = 0f32;
            for _ in 0..80 {
                let (a, b) = (random(), random());
                let d = scale(a) * scale(b) * if b >> 63 == 1 { -1. } else { 1. };
                // The largest sum of the first pass, 2^20 + 15 * 2^12, or any
                // float as in the K formats.
                let mut f = ((a >> 32) as i64 % 1_110_017) as f32;
                let d = if b >> 59 & 1 == 0 {
                    d
                } else {
                    f = ((a >> 32) as i32) as f32;
                    d * (1. + (b >> 20 & 0x7f_ffff) as f32 * f32::EPSILON)
                };
                if b >> 60 & 7 == 0 && d != 0. {
                    // Nearly cancel the sum.
                    f = (-acc / d).clamp(-1_110_016., 1_110_016.).trunc();
                }
                let want = f.mul_add(d, acc);
                assert_eq!(emulate(acc, f, d), want, "{acc:e} {f:e} {d:e}");
                twice += u32::from(want != acc + f * d);
                acc = want;
            }
        }
        assert!(twice > 1000);
    }

    #[test]
    fn programs_fit_the_constant_file_and_name_only_reserved_registers() {
        for format in [
            RowFormat::Q4_0,
            RowFormat::Q8,
            RowFormat::Q8Top,
            RowFormat::Q4K,
            RowFormat::Q6K,
            RowFormat::Q6Top,
        ] {
            let most = max_blocks(format);
            assert!((most * block_len(format)).is_multiple_of(16));
            assert!(registers(format) <= 13);
            for (blocks, lag) in [(1, 3), (2, 4), (3, 3), (most / 2, 4), (most, 3), (most, 4)] {
                let words = head_words(format, blocks) + block_len(format) * blocks;
                assert!(words <= 1024 && head_words(format, blocks).is_multiple_of(16));
                // Loads and stores name one of the first 256 constants.
                assert!(is_small(format) || 2 * blocks + SPILL + 1 < 256);
                for (resume, last) in [(false, false), (false, true), (true, false), (true, true)] {
                    let shape = Shape {
                        format,
                        blocks,
                        resume,
                        last,
                        lag,
                    };
                    let head = Head {
                        weights: 1 << 40,
                        out: 1 << 41,
                        spill: 1 << 42,
                        lanes: 64,
                        stride: 34,
                    };
                    assert_eq!(head.words(shape).len(), head_words(format, blocks));
                    let image = program(shape);
                    assert!(image.bytes().len().is_multiple_of(128));
                    let per_column = image.instruction_count() / (blocks * format.block_cols());
                    assert!(per_column <= 5);
                    for &word in image.bytes().as_chunks::<8>().0 {
                        let word = u64::from_le_bytes(word);
                        let target = word >> 32 & 255;
                        // ALU results and loads stay inside the reserved registers.
                        if matches!(word >> 61, 1..=3) && target != PREDICATE {
                            assert!(target < 4 * u64::from(registers(format)));
                        }
                    }
                }
            }
        }
    }
}
