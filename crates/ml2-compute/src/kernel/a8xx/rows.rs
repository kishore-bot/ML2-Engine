//! Q8_0 row products with the bits of the CPU kernels.
//!
//! One lane owns one row of an eight-row interleaved matrix (`Ref32` in
//! ml2-tensor) and adds its 32-column blocks in order. The CPU adds each block
//! with one fused multiply-add. These GPUs have none, so the program computes
//! the product and the sum with their exact errors and rounds once at the end
//! (Boldo and Melquiond, "Emulation of FMA and correctly rounded sums").
use super::*;
use crate::device::RowFormat;

/// Columns of one program, in 32-column blocks. A wider matrix runs in slices
/// that continue from the stored sums of the one before.
pub(crate) const MAX_BLOCKS: usize = 80;
/// Constant words per block: 32 activations, scale, bias.
pub(crate) const BLOCK_WORDS: usize = 10;
/// Constants after the block addresses.
const FIXED: usize = 7;
/// Blocks whose weights are loaded and computed together.
const BATCH: usize = 2;

const MUL_U24: u64 = 48;
const ADD_S: u64 = 17;
const MIN_U: u64 = 22;
const AND: u64 = 28;
const OR: u64 = 29;
const XOR: u64 = 31;
const SHR: u64 = 55;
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
/// Vec4 registers the programs use.
pub(crate) const REGISTERS: u32 = ((WORK + 8 * BATCH as u64) / 4) as u32;

/// Constant words before the activations. State loads start on 16 words.
pub(crate) const fn head_words(blocks: usize) -> usize {
    (2 * blocks + FIXED).next_multiple_of(16)
}

/// Addresses and shape of one dispatch over `blocks` blocks from `weights` on,
/// the first byte of its first block. `stride` is the byte length of one row.
pub(crate) fn head(
    format: RowFormat,
    blocks: usize,
    weights: u64,
    out: u64,
    rows: u32,
    stride: usize,
) -> Vec<u32> {
    let mut c = Vec::with_capacity(head_words(blocks));
    for b in 0..blocks {
        let a = weights + (8 * format.block_bytes() * b) as u64;
        c.extend([a as u32, (a >> 32) as u32]);
    }
    c.extend([
        out as u32,
        (out >> 32) as u32,
        rows,
        8 * stride as u32,
        0x8080_8080,
        0xffff_f000,
        0xf0f0_f0f0,
    ]);
    c.resize(head_words(blocks), 0);
    c
}

/// The constants of one activation block.
pub(crate) fn block_words(
    format: RowFormat,
    values: &[u8; 32],
    scale: f32,
) -> [u32; BLOCK_WORDS] {
    let words = values.as_chunks::<4>().0;
    let sum: i32 = values.iter().map(|&v| i32::from(v as i8)).sum();
    // The dot product takes unsigned weights, w + 128. The first pass wants
    // twice the centered weight, 2 * w + 15 with w a multiple of 16.
    let (scale, bias) = match format {
        RowFormat::Q8 => (scale, -128),
        RowFormat::Q8Top => (scale * 0.5, 15 - 2 * 128),
    };
    std::array::from_fn(|i| match i {
        0..8 => u32::from_le_bytes(words[i]),
        8 => scale.to_bits(),
        _ => (bias * sum) as u32,
    })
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

    /// dst = a * b + c, rounded twice. `negate` subtracts c.
    fn mad(&mut self, dst: u64, a: u64, b: u64, c: u64, negate: bool) {
        let word = (3 << 61) | (7 << 55) | (u64::from(negate) << 31);
        let word = word | (dst << 32) | (b << 47) | (c << 16) | a;
        self.word(word, vec![a, b, c], dst);
    }

    /// F32 from the I32 register `src`, or from F16 in the low half of it.
    fn float(&mut self, dst: u64, src: u64, half: bool) {
        let (kind, reg) = if half { (0, 2 * src) } else { (5, src) };
        let word = (1 << 61) | (kind << 50) | (1 << 46) | (dst << 32) | reg;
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

    /// ACC += f * d with one rounding. `w` are eight and `v` seven free
    /// registers, of which v[3] may be f and v[4] d. `mask` keeps 12 bits of
    /// a significand. The block sum has at most 21 bits and the scale 22, so
    /// every partial product is exact.
    fn fused(&mut self, f: u64, d: u64, mask: u64, w: [u64; 8], v: [u64; 8]) {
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
        self.two_sum([th, tl], ACC, e, [v[0], v[1]]);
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
        self.alu(ADD_F, ACC, vh, z);
    }

    /// Longest path first. An ALU result can be read three cycles later.
    fn schedule(self, code: &mut Vec<u64>) {
        let ops = self.0;
        let mut after: Vec<Vec<(usize, usize)>> = vec![vec![]; ops.len()];
        let mut height = vec![1usize; ops.len()];
        for (i, q) in ops.iter().enumerate() {
            for (j, p) in ops[..i].iter().enumerate() {
                if q.reads.contains(&p.writes) {
                    after[i].push((j, 3));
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

/// The program for `blocks` blocks. `resume` starts from the sums already in
/// the output.
pub(crate) fn program(format: RowFormat, blocks: usize, resume: bool) -> Image {
    assert!((1..=MAX_BLOCKS).contains(&blocks));
    let c = |i: usize| 0x1000 | i as u64;
    let fixed = 2 * blocks;
    // Four columns of a row lie together, eight without the low bits.
    let (row_shift, row_step) = match format {
        RowFormat::Q8 => (3, 64),
        RowFormat::Q8Top => (2, 32),
    };
    let mut code = prologue();
    code[4] = alu(CMP, PREDICATE, INDEX, c(fixed + 2)) | GE;
    for (op, dst, a, b) in [
        (SHR, ROW, INDEX, IMMEDIATE | 3),
        (AND, TMP, INDEX, IMMEDIATE | 7),
        (MUL_U24, ROW, ROW, c(fixed + 3)),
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
    if resume {
        code.push(load(3, 1, ACC, fixed as u64, OFFSET, 0));
    }
    for first in (0..blocks).step_by(BATCH) {
        let count = BATCH.min(blocks - first);
        for j in 0..count as u64 {
            let base = 2 * (first as u64 + j);
            for k in 0..4 {
                let (size, dst) = match format {
                    RowFormat::Q8 => (2, 2 * k),
                    RowFormat::Q8Top => (1, 4 + k),
                };
                code.push(load(3, size, BANK + 8 * j + dst, base, ROW, row_step * k));
            }
            code.push(load(0, 1, 2 * (SCALE + j), base, SCALE_ROW, 0));
        }
        code.push(SY);
        let mut batch = Batch::default();
        for j in 0..count {
            let w: [u64; 8] = std::array::from_fn(|i| BANK + (8 * j + i) as u64);
            let v: [u64; 8] = std::array::from_fn(|i| WORK + (8 * j + i) as u64);
            let x = head_words(blocks) + BLOCK_WORDS * (first + j);
            if format == RowFormat::Q8Top {
                // The low nibbles are columns 0 to 16, the high ones the rest.
                for k in 0..4 {
                    batch.alu(SHL, w[k], w[4 + k], IMMEDIATE | 4);
                    batch.alu(AND, w[k], w[k], c(fixed + 6));
                    batch.alu(AND, w[4 + k], w[4 + k], c(fixed + 6));
                }
            }
            // Three sums, so that dot products need not wait for each other.
            for (k, &w) in w.iter().enumerate() {
                batch.alu(XOR, w, w, c(fixed + 4));
                let sum = v[k % 3];
                batch.dot(sum, c(x + k), w, if k < 3 { ZERO } else { sum });
            }
            let (f, d) = (v[3], v[4]);
            batch.float(d, SCALE + j as u64, true);
            batch.alu(MUL_F, d, d, c(x + 8));
            batch.alu(ADD_S, v[1], v[1], v[2]);
            batch.alu(ADD_S, v[0], v[0], v[1]);
            if format == RowFormat::Q8Top {
                batch.alu(SHL, v[0], v[0], IMMEDIATE | 1);
            }
            batch.alu(ADD_S, v[0], v[0], c(x + 9));
            batch.float(f, v[0], false);
            batch.fused(f, d, c(fixed + 5), w, v);
        }
        batch.schedule(&mut code);
    }
    code.extend([
        NON_ALU_DELAY,
        GLOBAL
            | (3 << 54)
            | (1 << 52)
            | ((fixed as u64) << 41)
            | (1 << 40)
            | (OFFSET << 32)
            | (ACC << 1),
        SY | SS,
    ]);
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
                // The largest sum of the first pass, 2^20 + 15 * 2^12.
                let mut f = ((a >> 32) as i64 % 1_110_017) as f32;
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
        for blocks in [1, 2, 3, 48, 80] {
            let words = head_words(blocks) + BLOCK_WORDS * blocks;
            assert!(words <= 1024 && head_words(blocks).is_multiple_of(16));
            for format in [RowFormat::Q8, RowFormat::Q8Top] {
                assert_eq!(
                    head(format, blocks, 1 << 40, 1 << 41, 64, 34).len(),
                    head_words(blocks)
                );
                for resume in [false, true] {
                    let image = program(format, blocks, resume);
                    assert!(image.bytes().len().is_multiple_of(128));
                    assert!(image.instruction_count() < 115 * blocks + 60);
                }
            }
        }
        const { assert!(REGISTERS <= 12) };
    }

    #[test]
    fn block_constants_hold_the_bias_of_unsigned_weights() {
        let values = std::array::from_fn(|i| (i as i8 - 20) as u8);
        let words = block_words(RowFormat::Q8, &values, 0.5);
        assert_eq!(words[0], u32::from_le_bytes([236, 237, 238, 239]));
        assert_eq!(words[8], 0.5f32.to_bits());
        let sum: i32 = (0..32).map(|i| i - 20).sum();
        assert_eq!(words[9] as i32, -128 * sum);
        // The estimate of a weight w is 16 * (w >> 4) + 7.5.
        let top = block_words(RowFormat::Q8Top, &values, 0.5);
        assert_eq!((top[8], &top[..8]), (0.25f32.to_bits(), &words[..8]));
        let weight = |i: i32| (37 * i % 256 - 128) >> 4 << 4;
        let shifted: i32 = (0..32).map(|i| (weight(i) + 128) * (i - 20)).sum();
        let want: i32 = (0..32).map(|i| (2 * weight(i) + 15) * (i - 20)).sum();
        assert_eq!(2 * shifted + top[9] as i32, want);
    }
}
