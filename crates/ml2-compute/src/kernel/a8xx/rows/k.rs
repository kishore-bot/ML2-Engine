//! Programs for the Q4_K and Q6_K blocks of 256 columns (`Wide`, `Wide6` and
//! `Coarse` in ml2-tensor). The integer sums of a block are exact, and its float steps are
//! those of the ARM kernels.
use super::*;

/// Constants of one activation block, a multiple of 8 so that ten blocks end
/// on 16: the values, then the slots below.
pub(super) const BLOCK_WORDS: usize = 88;
/// The scale, and a sixteenth of it for sums over high nibbles.
const X_SCALE: usize = 64;
const X_SCALE16: usize = 65;
/// Sums of 32 values as `low + 128 * high`, in signed bytes.
const X_LOW: usize = 66;
const X_HIGH: usize = 68;
/// What centers each sum of 16 products with Q6_K weights.
const X_BIAS: usize = 70;

const ASHR: u64 = 56;

/// Four registers after the 16 of `BANK`, and 16 more.
const AUX: u64 = BANK + 16;
const WORK: u64 = AUX + 4;
pub(super) const REGISTERS: u32 = ((WORK + 16) / 4) as u32;

const WORD: u64 = 3;
const HALF: u64 = 0;

pub(super) fn block_words(format: RowFormat, x: Activation, out: &mut Vec<u32>) {
    let Activation::K {
        values,
        scale,
        sums,
        halves,
    } = x
    else {
        return;
    };
    let first = out.len();
    // The first pass wants twice the centered weight, 8 * w - 61 with w the
    // top four bits.
    let (scale, bias) = match format {
        RowFormat::Q6Top => (scale * 0.5, -61),
        _ => (scale, -32),
    };
    let word = |v: &[i32]| v.iter().rev().fold(0, |w, &v| w << 8 | (v as u32 & 255));
    out.extend(
        values
            .as_chunks::<4>()
            .0
            .iter()
            .map(|v| u32::from_le_bytes(v.map(|v| v as u8))),
    );
    out.extend([scale.to_bits(), (scale / 16.).to_bits()]);
    let (low, high) = (sums.map(|s| s & 127), sums.map(|s| s >> 7));
    out.extend([word(&low[..4]), word(&low[4..])]);
    out.extend([word(&high[..4]), word(&high[4..])]);
    out.extend(halves.iter().map(|&h| (bias * i32::from(h)) as u32));
    out.resize(first + BLOCK_WORDS, 0);
}

/// Eight registers from `first` on.
fn eight(first: u64) -> [u64; 8] {
    std::array::from_fn(|i| first + i as u64)
}

fn begin(shape: Shape) -> Vec<u64> {
    let mut code = prologue();
    let lanes = 0x1000 | (2 * shape.blocks + LANES) as u64;
    code[4] = alu(CMP, PREDICATE, INDEX, lanes) | GE;
    code
}

/// Rows r and r + 4 of a group share their bytes, so one lane computes both.
pub(super) fn q4(shape: Shape) -> Image {
    // The first registers held the local IDs, which `INDEX` replaced.
    const SCORE: [u64; 2] = [0, 1];
    const OFFSETS: [u64; 2] = [2, 3];
    const SHIFT: u64 = 4;
    const ROW: u64 = 5;
    const HALVES: u64 = 6;
    const TOTAL: [u64; 2] = [8, 11];
    // The offsets of a load end at 255.
    const BASE: [u64; 5] = [9, 12, 13, 14, 15];
    /// Where the weights of a block start.
    const WEIGHTS: u64 = 128;
    let blocks = shape.blocks;
    let fixed = 2 * blocks;
    let c = |i: usize| 0x1000 | i as u64;
    let imm = |v: u64| IMMEDIATE | v;

    let mut code = begin(shape);
    let mut batch = Batch::default();
    let [group, row, twice, four] = [WORK, WORK + 1, WORK + 2, WORK + 3];
    batch.alu(SHR, group, INDEX, imm(2));
    batch.alu(AND, row, INDEX, imm(3));
    batch.alu(SUB, ZERO, INDEX, INDEX);
    batch.alu(MUL_U24, ROW, group, c(fixed + STRIDE));
    batch.alu(SHL, twice, row, imm(1));
    batch.alu(ADD, HALVES, ROW, twice);
    batch.alu(SHL, SHIFT, row, imm(3));
    batch.alu(SHL, OFFSET, group, imm(5));
    batch.alu(SHL, four, row, imm(2));
    batch.alu(ADD, OFFSET, OFFSET, four);
    batch.alu(ADD, BASE[0], ROW, SHIFT);
    for i in 1..BASE.len() {
        batch.alu(ADD, BASE[i], BASE[i - 1], imm(256));
    }
    if !shape.resume {
        for r in SCORE.into_iter().chain(OFFSETS) {
            batch.alu(ADD, r, ZERO, ZERO);
        }
    }
    batch.schedule(shape.lag, &mut code);
    code.push(NON_ALU_DELAY);
    if shape.resume {
        for i in 0..2 {
            let (out, spill) = ((fixed + OUT) as u64, (fixed + SPILL) as u64);
            code.push(load(WORD, 1, SCORE[i], out, OFFSET, 16 * i as u64));
            code.push(load(WORD, 1, OFFSETS[i], spill, OFFSET, 16 * i as u64));
        }
        code.push(SY);
    }
    for b in 0..blocks {
        let base = 2 * b as u64;
        let x = head_words(shape.format, blocks) + BLOCK_WORDS * b;
        // Two groups of 32 columns at a time.
        for first in (0..8).step_by(2) {
            for i in 0..2u64 {
                let g = first as u64 + i;
                for chunk in 0..4 {
                    let at = WEIGHTS + 128 * g + 32 * chunk;
                    let (far, near) = (BASE[(at / 256) as usize], at % 256);
                    code.push(load(WORD, 2, BANK + 8 * i + 2 * chunk, base, far, near));
                }
                code.push(load(WORD, 2, AUX + 2 * i, base, ROW, 32 + 8 * g));
            }
            code.push(SY);
            let mut batch = Batch::default();
            for i in 0..2 {
                // Over whole bytes, then over their high nibbles, times 16.
                let [both, high] = [WORK + 2 * i as u64, WORK + 2 * i as u64 + 1];
                for word in 0..8 {
                    let w = BANK + (8 * i + word) as u64;
                    let value = c(x + 8 * (first + i) + word);
                    let [a, b] = if word == 0 { [ZERO; 2] } else { [both, high] };
                    batch.dot(both, value, w, a);
                    batch.alu(AND, w, w, c(fixed + XF0));
                    batch.dot(high, value, w, b);
                }
                batch.alu(SUB, both, both, high);
                for (half, sum) in [both, high].into_iter().enumerate() {
                    let scale = AUX + (2 * i + half) as u64;
                    batch.alu(SHR, scale, scale, SHIFT);
                    batch.alu(AND, scale, scale, imm(63));
                    let total = TOTAL[half];
                    let before = if first + i == 0 { ZERO } else { total };
                    batch.mad24(total, sum, scale, before);
                }
            }
            batch.schedule(shape.lag, &mut code);
        }
        // The top bits of the scales of both rows are the low ones of their
        // minimums, and one byte holds the rest of both.
        for (i, near) in [32, 64, 96].into_iter().enumerate() {
            code.push(load(WORD, 2, BANK + 2 * i as u64, base, BASE[0], near));
        }
        for i in 0..4 {
            code.push(load(HALF, 1, 2 * (AUX + i), base, HALVES, 8 * i));
        }
        code.push(SY);
        let mut batch = Batch::default();
        for i in 0..2 {
            let [lower, upper, rest, t] = [BANK + i, BANK + 2 + i, BANK + 4 + i, WORK + i];
            for bits in [lower, upper] {
                batch.alu(SHR, bits, bits, imm(6));
                batch.alu(AND, bits, bits, c(fixed + X03));
            }
            batch.alu(AND, t, rest, c(fixed + X0F));
            batch.alu(SHL, t, t, imm(2));
            batch.alu(OR, lower, lower, t);
            batch.alu(SHR, rest, rest, imm(2));
            batch.alu(AND, rest, rest, c(fixed + X3C));
            batch.alu(OR, upper, upper, rest);
        }
        let (va, vb) = (eight(WORK + 8), eight(WORK));
        let (wa, wb) = (eight(BANK + 8), eight(BANK));
        batch.float(va[4], AUX, true);
        batch.float(vb[4], AUX + 2, true);
        // Its register is free now, and keeps the second minimum.
        let kept = AUX;
        for (bytes, sum, high) in [(BANK, vb[2], vb[5]), (BANK + 2, kept, vb[6])] {
            batch.dot(sum, c(x + X_LOW), bytes, ZERO);
            batch.dot(sum, c(x + X_LOW + 1), bytes + 1, sum);
            batch.dot(high, c(x + X_HIGH), bytes, ZERO);
            batch.dot(high, c(x + X_HIGH + 1), bytes + 1, high);
            batch.alu(SHL, high, high, imm(7));
            batch.alu(ADD_S, sum, sum, high);
        }
        let split = c(fixed + SPLIT);
        for i in 0..2 {
            if i == 1 {
                batch.float(va[4], AUX + 1, true);
                batch.float(vb[4], AUX + 3, true);
            }
            batch.float(va[3], TOTAL[i], false);
            batch.float(vb[3], [vb[2], kept][i], false);
            batch.alu(MUL_F, va[4], va[4], c(x + [X_SCALE, X_SCALE16][i]));
            batch.alu(MUL_F, vb[4], vb[4], c(x + X_SCALE));
            batch.fused(SCORE[i], va[3], va[4], split, wa, va);
            batch.fused(OFFSETS[i], vb[3], vb[4], split, wb, vb);
        }
        batch.schedule(shape.lag, &mut code);
    }
    if shape.last {
        let mut batch = Batch::default();
        for i in 0..2 {
            batch.alu(ADD_F, SCORE[i], SCORE[i], OFFSETS[i] | NEG);
        }
        batch.schedule(shape.lag, &mut code);
    }
    code.push(NON_ALU_DELAY);
    for i in 0..2 {
        code.push(store_word(SCORE[i], fixed + OUT, OFFSET, 16 * i as u64));
        if !shape.last {
            code.push(store_word(OFFSETS[i], fixed + SPILL, OFFSET, 16 * i as u64));
        }
    }
    code.push(SY | SS);
    finish(code)
}

/// Every slice writes its sums where the scores go.
pub(super) fn q6(shape: Shape) -> Image {
    const SCORE: u64 = ACC;
    const TOTAL: u64 = 3;
    const SCALES: u64 = 4;
    const HALVES: u64 = 5;
    const SHIFT: u64 = 6;
    const BASE: [u64; 6] = [0, 1, 2, 8, 12, 13];
    /// Where the low nibbles of a block start. The two high bits follow 1,024
    /// bytes later.
    const WEIGHTS: u64 = 144;
    let blocks = shape.blocks;
    let fixed = 2 * blocks;
    let c = |i: usize| 0x1000 | i as u64;
    let imm = |v: u64| IMMEDIATE | v;

    let mut code = begin(shape);
    let mut batch = Batch::default();
    let [group, row, start, twice] = [WORK, WORK + 1, WORK + 2, WORK + 3];
    let [half, byte, eighth] = [WORK + 4, WORK + 5, WORK + 6];
    batch.alu(SHR, group, INDEX, imm(3));
    batch.alu(AND, row, INDEX, imm(7));
    batch.alu(SUB, ZERO, INDEX, INDEX);
    batch.alu(MUL_U24, start, group, c(fixed + STRIDE));
    batch.alu(SHL, twice, row, imm(1));
    batch.alu(ADD, HALVES, start, twice);
    batch.alu(AND, half, row, imm(4));
    batch.alu(ADD, SCALES, start, half);
    // Moves the scale of this row to the top byte of its word.
    batch.alu(AND, byte, row, imm(3));
    batch.alu(SHL, byte, byte, imm(3));
    batch.alu(XOR, SHIFT, byte, imm(24));
    batch.alu(SHL, eighth, row, imm(3));
    batch.alu(ADD, eighth, eighth, start);
    batch.alu(ADD, BASE[0], eighth, imm(WEIGHTS));
    for i in 1..BASE.len() {
        batch.alu(ADD, BASE[i], BASE[i - 1], imm(256));
    }
    if !shape.resume {
        batch.alu(ADD, SCORE, ZERO, ZERO);
    }
    batch.schedule(shape.lag, &mut code);
    code.push(NON_ALU_DELAY);
    if shape.resume {
        code.push(load(WORD, 1, SCORE, (fixed + OUT) as u64, OFFSET, 0));
        code.push(SY);
    }
    let far = |at: u64| (BASE[(at / 256) as usize], at % 256);
    for b in 0..blocks {
        let base = 2 * b as u64;
        let x = head_words(shape.format, blocks) + BLOCK_WORDS * b;
        // Half of each group of 32 columns in half a block at a time.
        for (tile, half) in [(0, 0), (0, 1), (1, 0), (1, 1)] {
            let (first, end) = (tile + half == 0, tile + half == 2);
            for i in 0..2 {
                let chunk = 2 * half + i;
                for which in 0..2 {
                    let (reg, near) = far(512 * tile + 128 * chunk + 64 * which);
                    code.push(load(WORD, 2, BANK + 4 * which + 2 * i, base, reg, near));
                }
                let (reg, near) = far(1024 + 256 * tile + 64 * chunk);
                code.push(load(WORD, 2, BANK + 8 + 2 * i, base, reg, near));
            }
            for g in 0..4 {
                let sub = 2 * (4 * tile + g) + half;
                code.push(load(WORD, 1, BANK + 12 + g, base, SCALES, 16 + 8 * sub));
            }
            if end {
                code.push(load(HALF, 1, 2 * (AUX + 3), base, HALVES, 0));
            }
            code.push(SY);
            let mut batch = Batch::default();
            let mut free = eight(WORK + 8).into_iter().chain(AUX..AUX + 3).cycle();
            let sums = |g: u64| [WORK + 2 * g, WORK + 2 * g + 1];
            for i in 0..4 {
                for g in 0..4 {
                    let [low, high] = sums(g);
                    let column = 8 * (4 * tile + g) + 4 * half + i;
                    let value = c(x + column as usize);
                    let nibble = [X0F, X0F, XF0, XF0][g as usize];
                    let pair = [X03, X0C, X30, XC0][g as usize];
                    for (sum, word, mask) in [
                        (low, BANK + 4 * (g % 2) + i, nibble),
                        (high, BANK + 8 + i, pair),
                    ] {
                        let t = free.next().unwrap();
                        batch.alu(AND, t, word, c(fixed + mask));
                        batch.dot(sum, value, t, if i == 0 { ZERO } else { sum });
                    }
                }
            }
            for g in 0..4 {
                let [low, high] = sums(g);
                // The masks left some bits too high or too low. No division by
                // these powers of two leaves a rest.
                match g {
                    0 => batch.alu(SHL, high, high, imm(4)),
                    1 => batch.alu(SHL, high, high, imm(2)),
                    2 => batch.alu(ASHR, low, low, imm(4)),
                    _ => {
                        batch.alu(ASHR, low, low, imm(4));
                        batch.alu(ASHR, high, high, imm(2));
                    }
                }
                let sub = 2 * (4 * tile + g) + half;
                batch.alu(ADD_S, low, low, high);
                batch.alu(ADD_S, low, low, c(x + X_BIAS + sub as usize));
                let scale = BANK + 12 + g;
                batch.alu(SHL, scale, scale, SHIFT);
                batch.alu(ASHR, scale, scale, imm(24));
                batch.mad24(
                    TOTAL,
                    low,
                    scale,
                    if first && g == 0 { ZERO } else { TOTAL },
                );
            }
            if end {
                let v = eight(WORK + 8);
                batch.float(v[4], AUX + 3, true);
                batch.alu(MUL_F, v[4], v[4], c(x + X_SCALE));
                batch.float(v[3], TOTAL, false);
                batch.fused(SCORE, v[3], v[4], c(fixed + SPLIT), eight(BANK), v);
            }
            batch.schedule(shape.lag, &mut code);
        }
    }
    code.extend([
        NON_ALU_DELAY,
        store_word(SCORE, fixed + OUT, OFFSET, 0),
        SY | SS,
    ]);
    finish(code)
}

/// The top four bits of Q6_K weights. A byte holds two columns, which are 16
/// columns apart.
pub(super) fn q6_top(shape: Shape) -> Image {
    const SCORE: u64 = ACC;
    const D: u64 = SCALE;
    // Two sums, so that products need not wait for each other.
    const TOTAL: [u64; 2] = [3, 13];
    const SCALES: u64 = 4;
    const ROW: u64 = 5;
    const SHIFT: u64 = 6;
    const BASE: [u64; 4] = [0, 1, 2, 8];
    /// Where the weights of a block start.
    const WEIGHTS: u64 = 160;
    let blocks = shape.blocks;
    let fixed = 2 * blocks;
    let c = |i: usize| 0x1000 | i as u64;
    let imm = |v: u64| IMMEDIATE | v;

    let mut code = begin(shape);
    let mut batch = Batch::default();
    let [group, row, start, four] = [WORK, WORK + 1, WORK + 2, WORK + 3];
    let [half, byte] = [WORK + 4, WORK + 5];
    batch.alu(SHR, group, INDEX, imm(3));
    batch.alu(AND, row, INDEX, imm(7));
    batch.alu(SUB, ZERO, INDEX, INDEX);
    batch.alu(MUL_U24, start, group, c(fixed + STRIDE));
    batch.alu(AND, half, row, imm(4));
    batch.alu(ADD, SCALES, start, half);
    // Moves the scale of this row to the top byte of its word.
    batch.alu(AND, byte, row, imm(3));
    batch.alu(SHL, byte, byte, imm(3));
    batch.alu(XOR, SHIFT, byte, imm(24));
    batch.alu(SHL, four, row, imm(2));
    batch.alu(ADD, ROW, start, four);
    batch.alu(ADD, BASE[0], ROW, imm(WEIGHTS));
    for i in 1..BASE.len() {
        batch.alu(ADD, BASE[i], BASE[i - 1], imm(256));
    }
    if !shape.resume {
        batch.alu(ADD, SCORE, ZERO, ZERO);
    }
    batch.schedule(shape.lag, &mut code);
    code.push(NON_ALU_DELAY);
    if shape.resume {
        code.push(load(WORD, 1, SCORE, (fixed + OUT) as u64, OFFSET, 0));
        code.push(SY);
    }
    let scales: [u64; 8] = std::array::from_fn(|s| if s < 4 { AUX } else { WORK - 4 } + s as u64);
    let sums = eight(WORK + 4);
    for b in 0..blocks {
        let base = 2 * b as u64;
        let x = head_words(shape.format, blocks) + BLOCK_WORDS * b;
        for half in 0..2 {
            for i in 0..16 {
                let at = 512 * half + 32 * i;
                let (reg, near) = (BASE[(at / 256) as usize], at % 256);
                code.push(load(WORD, 1, BANK + i, base, reg, near));
            }
            for (s, &scale) in scales.iter().enumerate() {
                let near = 32 + 64 * half + 8 * s as u64;
                code.push(load(WORD, 1, scale, base, SCALES, near));
            }
            if half == 1 {
                code.push(load(WORD, 1, D, base, ROW, 0));
            }
            code.push(SY);
            let half = half as usize;
            let mut batch = Batch::default();
            let mut free = (WORK + 12..WORK + 16).chain(14..16).cycle();
            for i in 0..4 {
                for pair in 0..4 {
                    let w = BANK + (4 * pair + i) as u64;
                    let value = x + 8 * (4 * half + pair) + i;
                    let t = free.next().unwrap();
                    let [low, high] = [sums[2 * pair], sums[2 * pair + 1]];
                    batch.alu(AND, t, w, c(fixed + X0F));
                    batch.dot(low, c(value), t, if i == 0 { ZERO } else { low });
                    batch.alu(AND, w, w, c(fixed + XF0));
                    batch.dot(high, c(value + 4), w, if i == 0 { ZERO } else { high });
                }
            }
            for (s, (&sum, &scale)) in sums.iter().zip(&scales).enumerate() {
                // Eight times the sum. The high nibbles gave sixteen times.
                if s % 2 == 0 {
                    batch.alu(SHL, sum, sum, imm(3));
                } else {
                    batch.alu(ASHR, sum, sum, imm(1));
                }
                batch.alu(ADD_S, sum, sum, c(x + X_BIAS + 8 * half + s));
                batch.alu(SHL, scale, scale, SHIFT);
                batch.alu(ASHR, scale, scale, imm(24));
                let total = TOTAL[s % 2];
                let before = if half == 0 && s < 2 { ZERO } else { total };
                batch.mad24(total, sum, scale, before);
            }
            if half == 1 {
                let v = eight(WORK + 8);
                batch.alu(ADD_S, TOTAL[0], TOTAL[0], TOTAL[1]);
                batch.alu(MUL_F, v[4], D, c(x + X_SCALE));
                batch.float(v[3], TOTAL[0], false);
                batch.fused(SCORE, v[3], v[4], c(fixed + SPLIT), eight(BANK), v);
            }
            batch.schedule(shape.lag, &mut code);
        }
    }
    code.extend([
        NON_ALU_DELAY,
        store_word(SCORE, fixed + OUT, OFFSET, 0),
        SY | SS,
    ]);
    finish(code)
}
