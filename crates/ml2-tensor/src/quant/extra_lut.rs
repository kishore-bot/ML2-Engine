//! T-MAC-style bit-plane lookup-table (LUT) kernels for Q2_K and Q3_K.
//!
//! Each 4-element group of quantized `i8` activations `[a0, a1, a2, a3]`
//! induces a 16-entry signed `i16` table:
//! `LUT[idx] = b0*a0 + b1*a1 + b2*a2 + b3*a3`, where `idx = b0 | (b1<<1) | (b2<<2) | (b3<<3)`.
//!
//! Every entry lies in `[-512, 508]`, so `i16` storage is 100% exact with zero overflow.
//! On AArch64 NEON (baseline ARMv8.0-A, no `dotprod` or `i8mm` required), each table
//! is split into low and high byte 16-entry tables so two `vqtbl1q_u8` instructions
//! plus `vzip1q_u8`/`vzip2q_u8` recover 16 exact `i16` partial sums in parallel.
//!
//! Weight bit-planes:
//! - Q2_K: `q = b0 + 2*b1` -> `plane0 + 2*plane1`
//! - Q3_K: `q = b0 + 2*b1 - 4*b2`, where `b2 = 1 - h` (inverted high mask bit)
//!   -> `plane0 + 2*plane1 - 4*plane2`
//!
//! Opt in at runtime via `ML2_LUT=1`.

use super::{Block, half, q3_scale};
use std::sync::OnceLock;

/// Process-wide opt-in for the Q2_K/Q3_K T-MAC LUT path (`ML2_LUT=1`).
#[inline]
pub(in crate::quant) fn lut_enabled() -> bool {
    static ENABLED: OnceLock<bool> = OnceLock::new();
    *ENABLED.get_or_init(|| std::env::var_os("ML2_LUT").is_some_and(|v| v == "1"))
}

/// 16-entry exact `i16` bit-plane LUT split into little-endian low and high bytes
/// for AArch64 NEON `vqtbl1q_u8` lookups.
#[cfg_attr(
    not(any(test, all(target_arch = "aarch64", target_endian = "little"))),
    allow(dead_code)
)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct SplitLut16 {
    pub(super) lo: [u8; 16],
    pub(super) hi: [u8; 16],
}

#[cfg_attr(
    not(any(test, all(target_arch = "aarch64", target_endian = "little"))),
    allow(dead_code)
)]
impl SplitLut16 {
    /// Precompute the 16 exact `i16` subset sums of `a = [a0, a1, a2, a3]`.
    #[inline]
    pub(super) fn from_quad(a: [i8; 4]) -> Self {
        let vals = lut16_i16(a);
        let mut lo = [0u8; 16];
        let mut hi = [0u8; 16];
        for (i, &v) in vals.iter().enumerate() {
            let bytes = v.to_le_bytes();
            lo[i] = bytes[0];
            hi[i] = bytes[1];
        }
        Self { lo, hi }
    }

    #[cfg(test)]
    fn to_i16_array(self) -> [i16; 16] {
        std::array::from_fn(|i| i16::from_le_bytes([self.lo[i], self.hi[i]]))
    }
}

/// Precompute the 16 exact `i16` subset sums for a 4-element `i8` activation group.
#[inline]
pub(super) fn lut16_i16(a: [i8; 4]) -> [i16; 16] {
    let a0 = i16::from(a[0]);
    let a1 = i16::from(a[1]);
    let a2 = i16::from(a[2]);
    let a3 = i16::from(a[3]);
    let a01 = a0 + a1;
    let a23 = a2 + a3;
    [
        0,
        a0,
        a1,
        a01,
        a2,
        a0 + a2,
        a1 + a2,
        a01 + a2,
        a3,
        a0 + a3,
        a1 + a3,
        a01 + a3,
        a23,
        a0 + a23,
        a1 + a23,
        a01 + a23,
    ]
}

/// Gather bit `bit` (in `0..8`) from each little-endian byte of `w` into bits `0..4`.
#[inline]
fn pack4_bit(w: u32, bit: u32) -> u8 {
    let v = w >> bit;
    ((v & 1) | ((v >> 7) & 2) | ((v >> 14) & 4) | ((v >> 21) & 8)) as u8
}

/// Look up 16 exact `i16` partial sums from a split 16-entry table using baseline
/// AArch64 NEON (`vqtbl1q_u8` x2 + `vzip1q_u8`/`vzip2q_u8`).
///
/// Every entry of `idx` must lie in `0..16` (entries >= 16 yield `0`).
///
/// # Safety
/// Caller must guarantee the CPU supports ARMv8-A NEON (true on all AArch64 targets).
#[cfg(all(target_arch = "aarch64", target_endian = "little"))]
#[target_feature(enable = "neon")]
#[cfg_attr(not(test), allow(dead_code))]
pub(super) unsafe fn lookup16_neon(tbl: &SplitLut16, idx: &[u8; 16]) -> [i16; 16] {
    use std::arch::aarch64::*;
    // SAFETY: NEON is enabled by target_feature and all pointers are valid 16-byte arrays.
    unsafe {
        let tlo = vld1q_u8(tbl.lo.as_ptr());
        let thi = vld1q_u8(tbl.hi.as_ptr());
        let vidx = vld1q_u8(idx.as_ptr());
        let plo = vqtbl1q_u8(tlo, vidx);
        let phi = vqtbl1q_u8(thi, vidx);
        let lo8 = vreinterpretq_s16_u8(vzip1q_u8(plo, phi));
        let hi8 = vreinterpretq_s16_u8(vzip2q_u8(plo, phi));
        let mut out = [0i16; 16];
        vst1q_s16(out.as_mut_ptr(), lo8);
        vst1q_s16(out.as_mut_ptr().add(8), hi8);
        out
    }
}

#[cfg(all(target_arch = "aarch64", target_endian = "little"))]
#[target_feature(enable = "neon")]
unsafe fn q2k_block_neon(x: &Block, b: &[u8; 84]) -> (i32, i32) {
    use std::arch::aarch64::*;
    let (mut total, mut min) = (0i32, 0i32);
    for n in 0..2 {
        let qs = &b[16 + 32 * n..48 + 32 * n];
        for j in 0..4 {
            let qshift = (2 * j) as u32;
            for m in 0..2 {
                let g = 8 * n + 2 * j + m;
                let sc = b[g];
                let qg = &qs[16 * m..16 * m + 16];
                let mut group_sum = 0i32;
                for k in 0..4 {
                    let base = 16 * g + 4 * k;
                    let tbl = SplitLut16::from_quad([
                        x.values[base],
                        x.values[base + 1],
                        x.values[base + 2],
                        x.values[base + 3],
                    ]);
                    let w = u32::from_le_bytes([
                        qg[4 * k],
                        qg[4 * k + 1],
                        qg[4 * k + 2],
                        qg[4 * k + 3],
                    ]);
                    let idx = [
                        pack4_bit(w, qshift),
                        pack4_bit(w, qshift + 1),
                        0,
                        0,
                        0,
                        0,
                        0,
                        0,
                        0,
                        0,
                        0,
                        0,
                        0,
                        0,
                        0,
                        0,
                    ];
                    // SAFETY: NEON is enabled by target_feature and all arrays are 16 bytes.
                    unsafe {
                        let tlo = vld1q_u8(tbl.lo.as_ptr());
                        let thi = vld1q_u8(tbl.hi.as_ptr());
                        let vidx = vld1q_u8(idx.as_ptr());
                        let plo = vqtbl1q_u8(tlo, vidx);
                        let phi = vqtbl1q_u8(thi, vidx);
                        let vals = vreinterpretq_s16_u8(vzip1q_u8(plo, phi));
                        let p0 = i32::from(vgetq_lane_s16::<0>(vals));
                        let p1 = i32::from(vgetq_lane_s16::<1>(vals));
                        group_sum += p0 + (p1 << 1);
                    }
                }
                total += i32::from(sc & 15) * group_sum;
                min += i32::from(sc >> 4) * i32::from(x.halves[g]);
            }
        }
    }
    (total, min)
}

#[cfg(all(target_arch = "aarch64", target_endian = "little"))]
#[target_feature(enable = "neon")]
unsafe fn q3k_block_neon(x: &Block, b: &[u8; 110]) -> i32 {
    use std::arch::aarch64::*;
    let hmask = &b[..32];
    let qs = &b[32..96];
    let mut total = 0i32;
    for n in 0..2 {
        let qsn = &qs[32 * n..32 * n + 32];
        for j in 0..4 {
            let qshift = (2 * j) as u32;
            let hshift = (4 * n + j) as u32;
            for m in 0..2 {
                let g = 8 * n + 2 * j + m;
                let qg = &qsn[16 * m..16 * m + 16];
                let hg = &hmask[16 * m..16 * m + 16];
                let mut group_sum = 0i32;
                for k in 0..4 {
                    let base = 16 * g + 4 * k;
                    let tbl = SplitLut16::from_quad([
                        x.values[base],
                        x.values[base + 1],
                        x.values[base + 2],
                        x.values[base + 3],
                    ]);
                    let w = u32::from_le_bytes([
                        qg[4 * k],
                        qg[4 * k + 1],
                        qg[4 * k + 2],
                        qg[4 * k + 3],
                    ]);
                    let h = u32::from_le_bytes([
                        hg[4 * k],
                        hg[4 * k + 1],
                        hg[4 * k + 2],
                        hg[4 * k + 3],
                    ]);
                    let idx = [
                        pack4_bit(w, qshift),
                        pack4_bit(w, qshift + 1),
                        pack4_bit(h, hshift) ^ 0x0f,
                        0,
                        0,
                        0,
                        0,
                        0,
                        0,
                        0,
                        0,
                        0,
                        0,
                        0,
                        0,
                        0,
                    ];
                    // SAFETY: NEON is enabled by target_feature and all arrays are 16 bytes.
                    unsafe {
                        let tlo = vld1q_u8(tbl.lo.as_ptr());
                        let thi = vld1q_u8(tbl.hi.as_ptr());
                        let vidx = vld1q_u8(idx.as_ptr());
                        let plo = vqtbl1q_u8(tlo, vidx);
                        let phi = vqtbl1q_u8(thi, vidx);
                        let vals = vreinterpretq_s16_u8(vzip1q_u8(plo, phi));
                        let p0 = i32::from(vgetq_lane_s16::<0>(vals));
                        let p1 = i32::from(vgetq_lane_s16::<1>(vals));
                        let p2 = i32::from(vgetq_lane_s16::<2>(vals));
                        group_sum += p0 + (p1 << 1) - (p2 << 2);
                    }
                }
                total += q3_scale(b, g) * group_sum;
            }
        }
    }
    total
}

fn q2k_block_portable(x: &Block, b: &[u8; 84]) -> (i32, i32) {
    let (mut total, mut min) = (0i32, 0i32);
    for n in 0..2 {
        let qs = &b[16 + 32 * n..48 + 32 * n];
        for j in 0..4 {
            let qshift = (2 * j) as u32;
            for m in 0..2 {
                let g = 8 * n + 2 * j + m;
                let sc = b[g];
                let qg = &qs[16 * m..16 * m + 16];
                let mut group_sum = 0i32;
                for k in 0..4 {
                    let base = 16 * g + 4 * k;
                    let lut = lut16_i16([
                        x.values[base],
                        x.values[base + 1],
                        x.values[base + 2],
                        x.values[base + 3],
                    ]);
                    let w = u32::from_le_bytes([
                        qg[4 * k],
                        qg[4 * k + 1],
                        qg[4 * k + 2],
                        qg[4 * k + 3],
                    ]);
                    let p0 = i32::from(lut[pack4_bit(w, qshift) as usize]);
                    let p1 = i32::from(lut[pack4_bit(w, qshift + 1) as usize]);
                    group_sum += p0 + (p1 << 1);
                }
                total += i32::from(sc & 15) * group_sum;
                min += i32::from(sc >> 4) * i32::from(x.halves[g]);
            }
        }
    }
    (total, min)
}

fn q3k_block_portable(x: &Block, b: &[u8; 110]) -> i32 {
    let hmask = &b[..32];
    let qs = &b[32..96];
    let mut total = 0i32;
    for n in 0..2 {
        let qsn = &qs[32 * n..32 * n + 32];
        for j in 0..4 {
            let qshift = (2 * j) as u32;
            let hshift = (4 * n + j) as u32;
            for m in 0..2 {
                let g = 8 * n + 2 * j + m;
                let qg = &qsn[16 * m..16 * m + 16];
                let hg = &hmask[16 * m..16 * m + 16];
                let mut group_sum = 0i32;
                for k in 0..4 {
                    let base = 16 * g + 4 * k;
                    let lut = lut16_i16([
                        x.values[base],
                        x.values[base + 1],
                        x.values[base + 2],
                        x.values[base + 3],
                    ]);
                    let w = u32::from_le_bytes([
                        qg[4 * k],
                        qg[4 * k + 1],
                        qg[4 * k + 2],
                        qg[4 * k + 3],
                    ]);
                    let h = u32::from_le_bytes([
                        hg[4 * k],
                        hg[4 * k + 1],
                        hg[4 * k + 2],
                        hg[4 * k + 3],
                    ]);
                    let p0 = i32::from(lut[pack4_bit(w, qshift) as usize]);
                    let p1 = i32::from(lut[pack4_bit(w, qshift + 1) as usize]);
                    let p2 = i32::from(lut[(pack4_bit(h, hshift) ^ 0x0f) as usize]);
                    group_sum += p0 + (p1 << 1) - (p2 << 2);
                }
                total += q3_scale(b, g) * group_sum;
            }
        }
    }
    total
}

#[inline]
fn q2k_block(x: &Block, b: &[u8; 84]) -> (i32, i32) {
    #[cfg(all(target_arch = "aarch64", target_endian = "little"))]
    if crate::arm_isa::capabilities().neon {
        // SAFETY: NEON support verified via arm_isa::capabilities().
        return unsafe { q2k_block_neon(x, b) };
    }
    q2k_block_portable(x, b)
}

#[inline]
fn q3k_block(x: &Block, b: &[u8; 110]) -> i32 {
    #[cfg(all(target_arch = "aarch64", target_endian = "little"))]
    if crate::arm_isa::capabilities().neon {
        // SAFETY: NEON support verified via arm_isa::capabilities().
        return unsafe { q3k_block_neon(x, b) };
    }
    q3k_block_portable(x, b)
}

/// Q2_K LUT dot product against pre-packed Q8_K activation blocks.
pub(super) fn q2k_blocks(x: &[Block], row: &[u8]) -> Result<f32, &'static str> {
    if row.len() != x.len() * 84 {
        return Err("K width mismatch");
    }
    let mut acc = 0f32;
    for (a, b) in x.iter().zip(row.as_chunks::<84>().0) {
        let (total, min) = q2k_block(a, b);
        acc = (half(b, 80) * a.scale).mul_add(total as f32, acc);
        acc = (-(half(b, 82) * a.scale)).mul_add(min as f32, acc);
    }
    acc.is_finite().then_some(acc).ok_or("nonfinite K dot")
}

/// Q3_K LUT dot product against pre-packed Q8_K activation blocks.
pub(super) fn q3k_blocks(x: &[Block], row: &[u8]) -> Result<f32, &'static str> {
    if row.len() != x.len() * 110 {
        return Err("K width mismatch");
    }
    let mut acc = 0f32;
    for (a, b) in x.iter().zip(row.as_chunks::<110>().0) {
        let total = q3k_block(a, b);
        acc = (half(b, 108) * a.scale).mul_add(total as f32, acc);
    }
    acc.is_finite().then_some(acc).ok_or("nonfinite K dot")
}

/// Q2_K T-MAC LUT dot product against an `f32` activation slice (quantized via Q8_K).
///
/// Returns `0.0` without panicking on malformed lengths (empty, non-multiple of 84 bytes,
/// or mismatched `x.len()`) or non-finite inputs/scales.
#[cfg_attr(not(test), allow(dead_code))]
pub(in crate::quant) fn q2k_dot_lut(blocks: &[u8], x: &[f32]) -> f32 {
    if blocks.is_empty() || !blocks.len().is_multiple_of(84) || x.len() != (blocks.len() / 84) * 256
    {
        return 0.0;
    }
    let Ok(packed) = super::super::PackedK::new(x) else {
        return 0.0;
    };
    q2k_blocks(packed.blocks(), blocks).unwrap_or(0.0)
}

/// Q3_K T-MAC LUT dot product against an `f32` activation slice (quantized via Q8_K).
///
/// Returns `0.0` without panicking on malformed lengths (empty, non-multiple of 110 bytes,
/// or mismatched `x.len()`) or non-finite inputs/scales.
#[cfg_attr(not(test), allow(dead_code))]
pub(in crate::quant) fn q3k_dot_lut(blocks: &[u8], x: &[f32]) -> f32 {
    if blocks.is_empty()
        || !blocks.len().is_multiple_of(110)
        || x.len() != (blocks.len() / 110) * 256
    {
        return 0.0;
    }
    let Ok(packed) = super::super::PackedK::new(x) else {
        return 0.0;
    };
    q3k_blocks(packed.blocks(), blocks).unwrap_or(0.0)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::quant::{Kind, PackedK, extra};
    use std::time::Instant;

    fn bytes(n: usize, seed: u32) -> Vec<u8> {
        let mut s = seed;
        (0..n)
            .map(|_| {
                s = s.wrapping_mul(1664525).wrapping_add(1013904223);
                (s >> 24) as u8
            })
            .collect()
    }

    fn acts(n: usize, seed: u32) -> Vec<f32> {
        bytes(n, seed)
            .iter()
            .map(|&b| (f32::from(b) - 128.) / 37.)
            .collect()
    }

    fn fix(row: &mut [u8], width: usize, fields: &[usize]) {
        for (n, b) in row.chunks_exact_mut(width).enumerate() {
            for (k, &f) in fields.iter().enumerate() {
                b[f..f + 2].copy_from_slice(&(0x2c00u16 + (13 * n + 7 * k) as u16).to_le_bytes());
            }
        }
    }

    fn max_ulp(a: f32, b: f32) -> u32 {
        if a.to_bits() == b.to_bits() {
            return 0;
        }
        if a.is_sign_negative() != b.is_sign_negative() {
            return a.to_bits().wrapping_add(b.to_bits());
        }
        a.to_bits().abs_diff(b.to_bits())
    }

    #[test]
    fn lut16_exact_across_extreme_and_random_inputs() {
        let mut quads = vec![
            [0i8, 0, 0, 0],
            [127, 127, 127, 127],
            [-128, -128, -128, -128],
            [-128, 127, -128, 127],
            [127, -128, 0, -1],
            [1, -1, 127, -128],
        ];
        for seed in 1..64u32 {
            let b = bytes(4, seed);
            quads.push([b[0] as i8, b[1] as i8, b[2] as i8, b[3] as i8]);
        }

        let all_idx: [u8; 16] = std::array::from_fn(|i| i as u8);
        for q in quads {
            let lut = lut16_i16(q);
            let split = SplitLut16::from_quad(q);
            assert_eq!(split.to_i16_array(), lut);
            for (idx, &actual) in lut.iter().enumerate() {
                let expected: i16 = (0..4)
                    .map(|bit| ((idx >> bit) & 1) as i16 * i16::from(q[bit]))
                    .sum();
                assert_eq!(actual, expected, "quad={q:?} idx={idx}");
            }
            #[cfg(all(target_arch = "aarch64", target_endian = "little"))]
            if crate::arm_isa::capabilities().neon {
                // SAFETY: NEON verified.
                let got = unsafe { lookup16_neon(&split, &all_idx) };
                assert_eq!(got, lut, "NEON lookup16 mismatch for quad={q:?}");
            }
            let _ = all_idx;
        }
    }

    #[test]
    fn q2k_and_q3k_bit_plane_identities_are_exact() {
        let extremes = [
            [-128i8, 127, -128, 127],
            [-128, -128, -128, -128],
            [127, 127, 127, 127],
            [0, -1, 1, -128],
        ];
        for a in extremes {
            let lut = lut16_i16(a);
            // Exhaust all 4^4 = 256 2-bit weight quads.
            for code in 0..256u32 {
                let q = [
                    (code & 3) as u8,
                    ((code >> 2) & 3) as u8,
                    ((code >> 4) & 3) as u8,
                    ((code >> 6) & 3) as u8,
                ];
                let w = u32::from_le_bytes(q);
                let p0 = i32::from(lut[pack4_bit(w, 0) as usize]);
                let p1 = i32::from(lut[pack4_bit(w, 1) as usize]);
                let got = p0 + (p1 << 1);
                let want: i32 = q
                    .iter()
                    .zip(a.iter())
                    .map(|(&wv, &av)| i32::from(wv) * i32::from(av))
                    .sum();
                assert_eq!(got, want, "q2k a={a:?} q={q:?}");
            }
            // Exhaust all 8^4 = 4096 signed 3-bit weight quads (range -4..=3).
            for code in 0..4096u32 {
                let q: [u8; 4] = std::array::from_fn(|i| ((code >> (3 * i)) & 7) as u8);
                let low = u32::from_le_bytes(q.map(|v| v & 3));
                let high = u32::from_le_bytes(q.map(|v| (v >> 2) & 1));
                let p0 = i32::from(lut[pack4_bit(low, 0) as usize]);
                let p1 = i32::from(lut[pack4_bit(low, 1) as usize]);
                let p2 = i32::from(lut[(pack4_bit(high, 0) ^ 0x0f) as usize]);
                let got = p0 + (p1 << 1) - (p2 << 2);
                let want: i32 = q
                    .iter()
                    .zip(a.iter())
                    .map(|(&wv, &av)| {
                        (i32::from(wv & 3) - if wv & 4 == 0 { 4 } else { 0 }) * i32::from(av)
                    })
                    .sum();
                assert_eq!(got, want, "q3k a={a:?} q={q:?}");
            }
        }
    }

    #[test]
    fn q2k_and_q3k_lut_match_scalar_reference() {
        for (kind, width, fields) in [(Kind::Q2K, 84, &[80, 82][..]), (Kind::Q3K, 110, &[108][..])]
        {
            let mut max_abs = 0f32;
            let mut worst_ulp = 0u32;
            for nblocks in [1usize, 2, 7, 16] {
                for seed in 1..6u32 {
                    let mut w = bytes(nblocks * width, seed + nblocks as u32 * 31);
                    fix(&mut w, width, fields);
                    let x = acts(nblocks * 256, seed + 100);
                    let packed = PackedK::new(&x).unwrap();
                    let scalar = extra::k(packed.blocks(), kind, &w).unwrap();
                    let (lut_blocks, lut_f32) = if kind == Kind::Q2K {
                        (
                            q2k_blocks(packed.blocks(), &w).unwrap(),
                            q2k_dot_lut(&w, &x),
                        )
                    } else {
                        (
                            q3k_blocks(packed.blocks(), &w).unwrap(),
                            q3k_dot_lut(&w, &x),
                        )
                    };
                    assert_eq!(
                        lut_blocks.to_bits(),
                        scalar.to_bits(),
                        "{kind:?} blocks={nblocks} seed={seed}: lut={lut_blocks} scalar={scalar}"
                    );
                    assert_eq!(
                        lut_f32.to_bits(),
                        scalar.to_bits(),
                        "{kind:?} f32 blocks={nblocks} seed={seed}: lut={lut_f32} scalar={scalar}"
                    );
                    max_abs = max_abs.max((lut_f32 - scalar).abs());
                    worst_ulp = worst_ulp.max(max_ulp(lut_f32, scalar));
                }
            }
            println!("{kind:?} parity: max_abs={max_abs:.3e}, max_ulp={worst_ulp}");
        }
    }

    #[test]
    fn rejects_malformed_lengths_without_panicking() {
        let x256 = vec![1.0f32; 256];
        // Q2_K malformed lengths
        assert_eq!(q2k_dot_lut(&[], &[]), 0.0);
        assert_eq!(q2k_dot_lut(&[], &x256), 0.0);
        assert_eq!(q2k_dot_lut(&[0u8; 83], &x256), 0.0);
        assert_eq!(q2k_dot_lut(&[0u8; 85], &x256), 0.0);
        assert_eq!(q2k_dot_lut(&[0u8; 84], &x256[..255]), 0.0);
        assert_eq!(q2k_dot_lut(&[0u8; 84], &vec![1.0f32; 512]), 0.0);
        // Q3_K malformed lengths
        assert_eq!(q3k_dot_lut(&[], &[]), 0.0);
        assert_eq!(q3k_dot_lut(&[], &x256), 0.0);
        assert_eq!(q3k_dot_lut(&[0u8; 109], &x256), 0.0);
        assert_eq!(q3k_dot_lut(&[0u8; 111], &x256), 0.0);
        assert_eq!(q3k_dot_lut(&[0u8; 110], &x256[..255]), 0.0);
        assert_eq!(q3k_dot_lut(&[0u8; 110], &vec![1.0f32; 512]), 0.0);
        // Non-finite input / scales
        let mut bad_x = x256.clone();
        bad_x[0] = f32::NAN;
        assert_eq!(q2k_dot_lut(&[0u8; 84], &bad_x), 0.0);
        assert_eq!(q3k_dot_lut(&[0u8; 110], &bad_x), 0.0);
        let packed = PackedK::new(&x256).unwrap();
        let mut bad_q2 = [0u8; 84];
        bad_q2[81] = 0x7c;
        assert!(q2k_blocks(packed.blocks(), &bad_q2).is_err());
        assert_eq!(q2k_dot_lut(&bad_q2, &x256), 0.0);
        let mut bad_q3 = [0u8; 110];
        bad_q3[109] = 0x7c;
        assert!(q3k_blocks(packed.blocks(), &bad_q3).is_err());
        assert_eq!(q3k_dot_lut(&bad_q3, &x256), 0.0);
        // Block mismatch on packed API
        assert!(q2k_blocks(packed.blocks(), &[0u8; 83]).is_err());
        assert!(q3k_blocks(packed.blocks(), &[0u8; 109]).is_err());
    }

    #[test]
    fn lut_vs_scalar_throughput_1024_blocks() {
        const BLOCKS: usize = 1024;
        const ITERS: usize = 4;
        let x = acts(BLOCKS * 256, 42);
        let packed = PackedK::new(&x).unwrap();

        let mut w_q2 = bytes(BLOCKS * 84, 7);
        fix(&mut w_q2, 84, &[80, 82]);
        let mut w_q3 = bytes(BLOCKS * 110, 11);
        fix(&mut w_q3, 110, &[108]);

        let t0 = Instant::now();
        let mut s_q2 = 0f32;
        for _ in 0..ITERS {
            s_q2 += std::hint::black_box(extra::k(packed.blocks(), Kind::Q2K, &w_q2).unwrap());
        }
        let q2_scalar_us = t0.elapsed().as_secs_f64() * 1e6 / ITERS as f64;

        let t1 = Instant::now();
        let mut l_q2 = 0f32;
        for _ in 0..ITERS {
            l_q2 += std::hint::black_box(q2k_blocks(packed.blocks(), &w_q2).unwrap());
        }
        let q2_lut_us = t1.elapsed().as_secs_f64() * 1e6 / ITERS as f64;

        let t2 = Instant::now();
        let mut s_q3 = 0f32;
        for _ in 0..ITERS {
            s_q3 += std::hint::black_box(extra::k(packed.blocks(), Kind::Q3K, &w_q3).unwrap());
        }
        let q3_scalar_us = t2.elapsed().as_secs_f64() * 1e6 / ITERS as f64;

        let t3 = Instant::now();
        let mut l_q3 = 0f32;
        for _ in 0..ITERS {
            l_q3 += std::hint::black_box(q3k_blocks(packed.blocks(), &w_q3).unwrap());
        }
        let q3_lut_us = t3.elapsed().as_secs_f64() * 1e6 / ITERS as f64;

        assert_eq!(s_q2.to_bits(), l_q2.to_bits());
        assert_eq!(s_q3.to_bits(), l_q3.to_bits());
        println!(
            "1024 blocks Q2_K: scalar={q2_scalar_us:.1}us lut={q2_lut_us:.1}us ({:.2}x) | \
             Q3_K: scalar={q3_scalar_us:.1}us lut={q3_lut_us:.1}us ({:.2}x)",
            q2_scalar_us / q2_lut_us.max(0.001),
            q3_scalar_us / q3_lut_us.max(0.001),
        );
    }
}
