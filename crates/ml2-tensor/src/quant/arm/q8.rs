//! NEON kernels for Q8_0: activation packing of one 32-value block and the
//! weight projections. They return the same values as the scalar code, to the bit.
use super::super::repack32::{OneBlock, TokenBlock, Wide4, Wide8};
use super::integer_add;
use super::tile::{mmla, pair};
use std::arch::{aarch64::*, asm};

/// Largest magnitude of the block, or `None` when any value is NaN or
/// infinite. FMAX propagates NaN, so a NaN anywhere makes the peak NaN.
pub(crate) fn peak_abs(x: &[f32; 32]) -> Option<f32> {
    // SAFETY: NEON is part of the aarch64 baseline.
    unsafe { peak_abs_neon(x) }
}

#[target_feature(enable = "neon")]
unsafe fn peak_abs_neon(x: &[f32; 32]) -> Option<f32> {
    // SAFETY: eight loads of four floats cover the 32 values exactly.
    unsafe {
        let mut m = vdupq_n_f32(0.);
        for i in 0..8 {
            m = vmaxq_f32(m, vabsq_f32(vld1q_f32(x.as_ptr().add(4 * i))));
        }
        let peak = vmaxvq_f32(m);
        peak.is_finite().then_some(peak)
    }
}

/// Writes `round_ties_even(x * inv)` saturated to i8, as the scalar cast does.
pub(crate) fn quantize(x: &[f32; 32], inv: f32, out: &mut [u8; 32]) {
    // SAFETY: NEON is part of the aarch64 baseline.
    unsafe { quantize_neon(x, inv, out) }
}

#[target_feature(enable = "neon")]
unsafe fn quantize_neon(x: &[f32; 32], inv: f32, out: &mut [u8; 32]) {
    // SAFETY: loads cover 4 * 8 floats and stores cover 2 * 16 bytes of `out`.
    unsafe {
        for half in 0..2 {
            // FCVTNS rounds ties to even. NaN becomes 0, and the narrowing
            // steps saturate, which matches the `as i8` cast of the scalar path.
            let v = |j: usize| {
                let p = x.as_ptr().add(16 * half + 4 * j);
                vcvtnq_s32_f32(vmulq_n_f32(vld1q_f32(p), inv))
            };
            let low = vcombine_s16(vqmovn_s32(v(0)), vqmovn_s32(v(1)));
            let high = vcombine_s16(vqmovn_s32(v(2)), vqmovn_s32(v(3)));
            let bytes = vcombine_s8(vqmovn_s16(low), vqmovn_s16(high));
            vst1q_s8(out.as_mut_ptr().add(16 * half).cast(), bytes);
        }
    }
}

// Q8_0 weight kernels. Every Q8_0 path, scalar included, adds the 32 products
// of a block exactly in i32 and then does one FMA with `x_scale * w_scale`, so
// a score has the same bits whatever the row and token grouping.
type Row<'a> = &'a [[u8; 34]];

/// The four FP16 block scales as f32.
#[inline(always)]
unsafe fn scales(b: [&[u8; 34]; 4]) -> float32x4_t {
    let bits = |i: usize| u16::from_le_bytes([b[i][0], b[i][1]]);
    let out: float32x4_t;
    // SAFETY: FCVTL from half precision is base Armv8 Advanced SIMD.
    unsafe {
        let mut h = vdup_n_u16(bits(0));
        h = vset_lane_u16::<1>(bits(1), h);
        h = vset_lane_u16::<2>(bits(2), h);
        h = vset_lane_u16::<3>(bits(3), h);
        asm!("fcvtl {v:v}.4s, {h:v}.4h", v = out(vreg) out, h = in(vreg) h,
             options(pure, nomem, nostack, preserves_flags));
    }
    out
}

/// Sixteen values of a block. `half` is 0 or 1.
#[inline(always)]
unsafe fn values(b: &[u8; 34], half: usize) -> int8x16_t {
    debug_assert!(half < 2);
    // SAFETY: bytes 2..18 or 18..34 of a 34-byte block.
    unsafe { vld1q_s8(b.as_ptr().add(2 + 16 * half).cast()) }
}

/// Four rows by four tokens, read in place. Returns `[row][token]`.
/// SAFETY: the caller checks NEON and I8MM.
#[target_feature(enable = "neon,i8mm")]
pub(in crate::quant) unsafe fn tile(x: [Row<'_>; 4], w: [Row<'_>; 4]) -> [[f32; 4]; 4] {
    let n = w[0].len();
    assert!(x.iter().chain(&w).all(|s| s.len() == n));
    // SAFETY: all block accesses are bounds checked, `values` stays in a block.
    unsafe {
        // Lanes are [r0t0, r0t1, r1t0, r1t1] for each pair of rows and tokens.
        let mut acc = [vdupq_n_f32(0.); 4];
        for i in 0..n {
            let a = [&x[0][i], &x[1][i], &x[2][i], &x[3][i]];
            let b = [&w[0][i], &w[1][i], &w[2][i], &w[3][i]];
            let mut z = [vdupq_n_s32(0); 4];
            for half in 0..2 {
                let w01 = pair(values(b[0], half), values(b[1], half));
                let w23 = pair(values(b[2], half), values(b[3], half));
                let a01 = pair(values(a[0], half), values(a[1], half));
                let a23 = pair(values(a[2], half), values(a[3], half));
                for k in 0..2 {
                    z[0] = mmla(z[0], w01[k], a01[k]);
                    z[1] = mmla(z[1], w01[k], a23[k]);
                    z[2] = mmla(z[2], w23[k], a01[k]);
                    z[3] = mmla(z[3], w23[k], a23[k]);
                }
            }
            let (xs, ws) = (scales(a), scales(b));
            let x01 = vcombine_f32(vget_low_f32(xs), vget_low_f32(xs));
            let x23 = vcombine_f32(vget_high_f32(xs), vget_high_f32(xs));
            let (r01, r23) = (vzip1q_f32(ws, ws), vzip2q_f32(ws, ws));
            acc[0] = vfmaq_f32(acc[0], vcvtq_f32_s32(z[0]), vmulq_f32(x01, r01));
            acc[1] = vfmaq_f32(acc[1], vcvtq_f32_s32(z[1]), vmulq_f32(x23, r01));
            acc[2] = vfmaq_f32(acc[2], vcvtq_f32_s32(z[2]), vmulq_f32(x01, r23));
            acc[3] = vfmaq_f32(acc[3], vcvtq_f32_s32(z[3]), vmulq_f32(x23, r23));
        }
        let mut out = [[0.; 4]; 4];
        for p in 0..2 {
            let (l, r) = (acc[2 * p], acc[2 * p + 1]);
            let even = vcombine_f32(vget_low_f32(l), vget_low_f32(r));
            let odd = vcombine_f32(vget_high_f32(l), vget_high_f32(r));
            vst1q_f32(out[2 * p].as_mut_ptr(), even);
            vst1q_f32(out[2 * p + 1].as_mut_ptr(), odd);
        }
        out
    }
}

/// Four rows by one token, sharing the activation loads.
/// SAFETY: the caller checks NEON and DOTPROD.
#[target_feature(enable = "neon,dotprod")]
pub(in crate::quant) unsafe fn rows(x: Row<'_>, w: [Row<'_>; 4]) -> [f32; 4] {
    let n = x.len();
    assert!(w.iter().all(|s| s.len() == n));
    // SAFETY: all block accesses are bounds checked, `values` stays in a block.
    unsafe {
        let mut acc = vdupq_n_f32(0.);
        for (i, a) in x.iter().enumerate() {
            let b = [&w[0][i], &w[1][i], &w[2][i], &w[3][i]];
            let (lo, hi) = (values(a, 0), values(a, 1));
            let mut z = [vdupq_n_s32(0); 4];
            for (z, b) in z.iter_mut().zip(b) {
                *z = integer_add(*z, values(b, 0), lo);
                *z = integer_add(*z, values(b, 1), hi);
            }
            let total = vpaddq_s32(vpaddq_s32(z[0], z[1]), vpaddq_s32(z[2], z[3]));
            let scale = vmulq_n_f32(scales(b), crate::cpu::decode_half_hw(&a[..2]));
            acc = vfmaq_f32(acc, vcvtq_f32_s32(total), scale);
        }
        let mut out = [0.; 4];
        vst1q_f32(out.as_mut_ptr(), acc);
        out
    }
}

/// One row by one token.
/// SAFETY: the caller checks NEON and, when SDOT is true, DOTPROD.
#[inline(always)]
pub(super) unsafe fn row<const SDOT: bool>(x: Row<'_>, w: Row<'_>) -> f32 {
    let mut sum = 0f32;
    for (a, b) in x.iter().zip(w) {
        // SAFETY: `values` stays inside each block.
        let total = unsafe {
            vaddvq_s32(vaddq_s32(
                super::integer_dot::<SDOT>(values(b, 0), values(a, 0)),
                super::integer_dot::<SDOT>(values(b, 1), values(a, 1)),
            ))
        };
        let scale = crate::cpu::decode_half_hw(&a[..2]) * crate::cpu::decode_half_hw(&b[..2]);
        sum = scale.mul_add(total as f32, sum);
    }
    sum
}

/// `row` for Q4_0, with the same arithmetic.
/// SAFETY: the caller checks NEON and, when SDOT is true, DOTPROD.
#[inline(always)]
pub(super) unsafe fn row4<const SDOT: bool>(x: Row<'_>, w: &[[u8; 18]]) -> f32 {
    let mut sum = 0f32;
    for (a, b) in x.iter().zip(w) {
        // SAFETY: the load covers bytes 2..18, and `values` stays in a block.
        let total = unsafe {
            let q = vld1q_u8(b.as_ptr().add(2));
            let value = |q| vreinterpretq_s8_u8(vsubq_u8(q, vdupq_n_u8(8)));
            let low = value(vandq_u8(q, vdupq_n_u8(15)));
            let high = value(vshrq_n_u8::<4>(q));
            vaddvq_s32(vaddq_s32(
                super::integer_dot::<SDOT>(low, values(a, 0)),
                super::integer_dot::<SDOT>(high, values(a, 1)),
            ))
        };
        let scale = crate::cpu::decode_half_hw(&a[..2]) * crate::cpu::decode_half_hw(&b[..2]);
        sum = scale.mul_add(total as f32, sum);
    }
    sum
}

/// Eight half-precision scales as two vectors.
#[inline(always)]
unsafe fn wide_scales(d: &[[u8; 2]; 8]) -> [float32x4_t; 2] {
    let (lo, hi): (float32x4_t, float32x4_t);
    // SAFETY: the load covers the sixteen bytes of `d`. FCVTL is base Armv8.
    unsafe {
        let h = vld1q_u8(d.as_ptr().cast());
        asm!("fcvtl {l:v}.4s, {h:v}.4h", "fcvtl2 {u:v}.4s, {h:v}.8h",
             l = out(vreg) lo, u = lateout(vreg) hi, h = in(vreg) h,
             options(pure, nomem, nostack, preserves_flags));
    }
    [lo, hi]
}

/// Four half-precision scales as one vector.
#[inline(always)]
unsafe fn half_scales(d: &[[u8; 2]; 4]) -> float32x4_t {
    let out: float32x4_t;
    // SAFETY: the load covers the eight bytes of `d` with byte alignment.
    // FCVTL is base Armv8 Advanced SIMD.
    unsafe {
        let h = vreinterpret_u16_u8(vld1_u8(d.as_ptr().cast()));
        asm!("fcvtl {v:v}.4s, {h:v}.4h", v = out(vreg) out, h = in(vreg) h,
             options(pure, nomem, nostack, preserves_flags));
    }
    out
}

/// Eight interleaved rows by four interleaved tokens. Returns `[row][token]`.
/// SAFETY: the caller checks NEON and I8MM.
#[target_feature(enable = "neon,i8mm")]
pub(in crate::quant) unsafe fn wide_batch(groups: &[Wide8], x: &[TokenBlock]) -> [[f32; 4]; 8] {
    // SAFETY: every load covers one whole array of its struct.
    unsafe {
        // [row pair][token pair], lanes [r0t0, r0t1, r1t0, r1t1].
        let mut acc = [[vdupq_n_f32(0.); 2]; 4];
        for (group, a) in groups.iter().zip(x) {
            let mut z = [[vdupq_n_s32(0); 2]; 4];
            for (w, a) in group.w.iter().zip(&a.values) {
                let left = vld1q_s8(a[0].as_ptr().cast());
                let right = vld1q_s8(a[1].as_ptr().cast());
                for (z, w) in z.iter_mut().zip(w.as_chunks::<2>().0) {
                    let w = vld1q_s8(w.as_ptr().cast());
                    z[0] = mmla(z[0], w, left);
                    z[1] = mmla(z[1], w, right);
                }
            }
            let xs = vld1q_f32(a.scale.as_ptr());
            let left = vcombine_f32(vget_low_f32(xs), vget_low_f32(xs));
            let right = vcombine_f32(vget_high_f32(xs), vget_high_f32(xs));
            let [lo, hi] = wide_scales(&group.d);
            let d = [
                vzip1q_f32(lo, lo),
                vzip2q_f32(lo, lo),
                vzip1q_f32(hi, hi),
                vzip2q_f32(hi, hi),
            ];
            for ((acc, z), d) in acc.iter_mut().zip(z).zip(d) {
                acc[0] = vfmaq_f32(acc[0], vcvtq_f32_s32(z[0]), vmulq_f32(left, d));
                acc[1] = vfmaq_f32(acc[1], vcvtq_f32_s32(z[1]), vmulq_f32(right, d));
            }
        }
        let mut out = [[0.; 4]; 8];
        for (rows, [l, r]) in out.as_chunks_mut::<2>().0.iter_mut().zip(acc) {
            let even = vcombine_f32(vget_low_f32(l), vget_low_f32(r));
            let odd = vcombine_f32(vget_high_f32(l), vget_high_f32(r));
            vst1q_f32(rows[0].as_mut_ptr(), even);
            vst1q_f32(rows[1].as_mut_ptr(), odd);
        }
        out
    }
}

/// Eight interleaved Q4_0 rows by four interleaved tokens. Returns `[row][token]`.
/// SAFETY: the caller checks NEON and I8MM.
#[target_feature(enable = "neon,i8mm")]
pub(in crate::quant) unsafe fn wide_batch4(groups: &[Wide4], x: &[TokenBlock]) -> [[f32; 4]; 8] {
    // SAFETY: every load covers one whole array of its struct.
    unsafe {
        let top = vdupq_n_u8(0xf0);
        // [row pair][token pair], lanes [r0t0, r0t1, r1t0, r1t1].
        let mut acc = [[vdupq_n_f32(0.); 2]; 4];
        for (group, a) in groups.iter().zip(x) {
            // Sixteen times the exact sums; magnitude is at most 2^19, exact in i32 and f32.
            let mut z = [[vdupq_n_s32(0); 2]; 4];
            for (h, w) in group.w.iter().enumerate() {
                let low_left = vld1q_s8(a.values[h][0].as_ptr().cast());
                let low_right = vld1q_s8(a.values[h][1].as_ptr().cast());
                let high_left = vld1q_s8(a.values[h + 2][0].as_ptr().cast());
                let high_right = vld1q_s8(a.values[h + 2][1].as_ptr().cast());
                for (z, w) in z.iter_mut().zip(w.as_chunks::<2>().0) {
                    let w = vld1q_u8(w.as_ptr().cast());
                    let low = vreinterpretq_s8_u8(vshlq_n_u8::<4>(w));
                    let high = vreinterpretq_s8_u8(vandq_u8(w, top));
                    z[0] = mmla(z[0], low, low_left);
                    z[1] = mmla(z[1], low, low_right);
                    z[0] = mmla(z[0], high, high_left);
                    z[1] = mmla(z[1], high, high_right);
                }
            }
            let xs = vld1q_f32(a.scale.as_ptr());
            let left = vcombine_f32(vget_low_f32(xs), vget_low_f32(xs));
            let right = vcombine_f32(vget_high_f32(xs), vget_high_f32(xs));
            let [lo, hi] = wide_scales(&group.d);
            let d = [
                vzip1q_f32(lo, lo),
                vzip2q_f32(lo, lo),
                vzip1q_f32(hi, hi),
                vzip2q_f32(hi, hi),
            ];
            for ((acc, z), d) in acc.iter_mut().zip(z).zip(d) {
                // At most 2^19, so the conversion and the division by 16 are exact.
                let s0 = vcvtq_n_f32_s32::<4>(z[0]);
                let s1 = vcvtq_n_f32_s32::<4>(z[1]);
                acc[0] = vfmaq_f32(acc[0], s0, vmulq_f32(left, d));
                acc[1] = vfmaq_f32(acc[1], s1, vmulq_f32(right, d));
            }
        }
        let mut out = [[0.; 4]; 8];
        for (rows, [l, r]) in out.as_chunks_mut::<2>().0.iter_mut().zip(acc) {
            let even = vcombine_f32(vget_low_f32(l), vget_low_f32(r));
            let odd = vcombine_f32(vget_high_f32(l), vget_high_f32(r));
            vst1q_f32(rows[0].as_mut_ptr(), even);
            vst1q_f32(rows[1].as_mut_ptr(), odd);
        }
        out
    }
}

/// Four interleaved Q8_0 rows (`0..4` when `UPPER` is false, `4..8` when true)
/// by eight tokens (two `TokenBlock`s). Returns `[row][token]`.
/// SAFETY: the caller checks NEON and I8MM.
#[target_feature(enable = "neon,i8mm")]
pub(in crate::quant) unsafe fn wide_batch_4x8<const UPPER: bool>(
    groups: &[Wide8],
    x0: &[TokenBlock],
    x1: &[TokenBlock],
) -> [[f32; 8]; 4] {
    let row_base = if UPPER { 4 } else { 0 };
    // SAFETY: every load covers one whole array of its struct; `row_base` is 0 or 4.
    unsafe {
        // [row pair][token pair], lanes [r0t0, r0t1, r1t0, r1t1].
        // 8 regs for acc + 8 regs for z leaves 16 NEON regs for weights, activations and scales.
        let mut acc = [[vdupq_n_f32(0.); 4]; 2];
        for ((group, a0), a1) in groups.iter().zip(x0).zip(x1) {
            let mut z = [[vdupq_n_s32(0); 4]; 2];
            for (w, (a0, a1)) in group.w.iter().zip(a0.values.iter().zip(&a1.values)) {
                let w0 = vld1q_s8(w[row_base..].as_ptr().cast());
                let w1 = vld1q_s8(w[row_base + 2..].as_ptr().cast());
                let t = [
                    vld1q_s8(a0[0].as_ptr().cast()),
                    vld1q_s8(a0[1].as_ptr().cast()),
                    vld1q_s8(a1[0].as_ptr().cast()),
                    vld1q_s8(a1[1].as_ptr().cast()),
                ];
                for k in 0..4 {
                    z[0][k] = mmla(z[0][k], w0, t[k]);
                    z[1][k] = mmla(z[1][k], w1, t[k]);
                }
            }
            let xs0 = vld1q_f32(a0.scale.as_ptr());
            let xs1 = vld1q_f32(a1.scale.as_ptr());
            let tscale = [
                vcombine_f32(vget_low_f32(xs0), vget_low_f32(xs0)),
                vcombine_f32(vget_high_f32(xs0), vget_high_f32(xs0)),
                vcombine_f32(vget_low_f32(xs1), vget_low_f32(xs1)),
                vcombine_f32(vget_high_f32(xs1), vget_high_f32(xs1)),
            ];
            let dv = half_scales(if UPPER {
                group.d.last_chunk::<4>().unwrap()
            } else {
                group.d.first_chunk::<4>().unwrap()
            });
            let d = [vzip1q_f32(dv, dv), vzip2q_f32(dv, dv)];
            for ((acc, z), d) in acc.iter_mut().zip(z).zip(d) {
                for k in 0..4 {
                    acc[k] = vfmaq_f32(acc[k], vcvtq_f32_s32(z[k]), vmulq_f32(tscale[k], d));
                }
            }
        }
        let mut out = [[0.; 8]; 4];
        for (rows, acc) in out.as_chunks_mut::<2>().0.iter_mut().zip(acc) {
            let even0 = vcombine_f32(vget_low_f32(acc[0]), vget_low_f32(acc[1]));
            let odd0 = vcombine_f32(vget_high_f32(acc[0]), vget_high_f32(acc[1]));
            let even1 = vcombine_f32(vget_low_f32(acc[2]), vget_low_f32(acc[3]));
            let odd1 = vcombine_f32(vget_high_f32(acc[2]), vget_high_f32(acc[3]));
            vst1q_f32(rows[0].as_mut_ptr(), even0);
            vst1q_f32(rows[1].as_mut_ptr(), odd0);
            vst1q_f32(rows[0].as_mut_ptr().add(4), even1);
            vst1q_f32(rows[1].as_mut_ptr().add(4), odd1);
        }
        out
    }
}

/// Four interleaved Q4_0 rows (`0..4` when `UPPER` is false, `4..8` when true)
/// by eight tokens (two `TokenBlock`s). Returns `[row][token]`.
/// SAFETY: the caller checks NEON and I8MM.
#[target_feature(enable = "neon,i8mm")]
pub(in crate::quant) unsafe fn wide_batch4_4x8<const UPPER: bool>(
    groups: &[Wide4],
    x0: &[TokenBlock],
    x1: &[TokenBlock],
) -> [[f32; 8]; 4] {
    let row_base = if UPPER { 4 } else { 0 };
    // SAFETY: every load covers one whole array of its struct; `row_base` is 0 or 4.
    unsafe {
        let top = vdupq_n_u8(0xf0);
        // [row pair][token pair], lanes [r0t0, r0t1, r1t0, r1t1].
        // 8 acc + 8 z + 1 mask + 4 unpacked w + 4 act = 25 NEON regs peak (no spilling).
        let mut acc = [[vdupq_n_f32(0.); 4]; 2];
        for ((group, a0), a1) in groups.iter().zip(x0).zip(x1) {
            // Sixteen times the exact sums; magnitude is at most 2^19, exact in i32 and f32.
            let mut z = [[vdupq_n_s32(0); 4]; 2];
            for (h, w) in group.w.iter().enumerate() {
                let w0 = vld1q_u8(w[row_base..].as_ptr().cast());
                let low0 = vreinterpretq_s8_u8(vshlq_n_u8::<4>(w0));
                let high0 = vreinterpretq_s8_u8(vandq_u8(w0, top));
                let w1 = vld1q_u8(w[row_base + 2..].as_ptr().cast());
                let low1 = vreinterpretq_s8_u8(vshlq_n_u8::<4>(w1));
                let high1 = vreinterpretq_s8_u8(vandq_u8(w1, top));
                let tl = [
                    vld1q_s8(a0.values[h][0].as_ptr().cast()),
                    vld1q_s8(a0.values[h][1].as_ptr().cast()),
                    vld1q_s8(a1.values[h][0].as_ptr().cast()),
                    vld1q_s8(a1.values[h][1].as_ptr().cast()),
                ];
                for k in 0..4 {
                    z[0][k] = mmla(z[0][k], low0, tl[k]);
                    z[1][k] = mmla(z[1][k], low1, tl[k]);
                }
                let th = [
                    vld1q_s8(a0.values[h + 2][0].as_ptr().cast()),
                    vld1q_s8(a0.values[h + 2][1].as_ptr().cast()),
                    vld1q_s8(a1.values[h + 2][0].as_ptr().cast()),
                    vld1q_s8(a1.values[h + 2][1].as_ptr().cast()),
                ];
                for k in 0..4 {
                    z[0][k] = mmla(z[0][k], high0, th[k]);
                    z[1][k] = mmla(z[1][k], high1, th[k]);
                }
            }
            let xs0 = vld1q_f32(a0.scale.as_ptr());
            let xs1 = vld1q_f32(a1.scale.as_ptr());
            let tscale = [
                vcombine_f32(vget_low_f32(xs0), vget_low_f32(xs0)),
                vcombine_f32(vget_high_f32(xs0), vget_high_f32(xs0)),
                vcombine_f32(vget_low_f32(xs1), vget_low_f32(xs1)),
                vcombine_f32(vget_high_f32(xs1), vget_high_f32(xs1)),
            ];
            let dv = half_scales(if UPPER {
                group.d.last_chunk::<4>().unwrap()
            } else {
                group.d.first_chunk::<4>().unwrap()
            });
            let d = [vzip1q_f32(dv, dv), vzip2q_f32(dv, dv)];
            for ((acc, z), d) in acc.iter_mut().zip(z).zip(d) {
                for k in 0..4 {
                    // At most 2^19, so the conversion and the division by 16 are exact.
                    let sum = vcvtq_n_f32_s32::<4>(z[k]);
                    acc[k] = vfmaq_f32(acc[k], sum, vmulq_f32(tscale[k], d));
                }
            }
        }
        let mut out = [[0.; 8]; 4];
        for (rows, acc) in out.as_chunks_mut::<2>().0.iter_mut().zip(acc) {
            let even0 = vcombine_f32(vget_low_f32(acc[0]), vget_low_f32(acc[1]));
            let odd0 = vcombine_f32(vget_high_f32(acc[0]), vget_high_f32(acc[1]));
            let even1 = vcombine_f32(vget_low_f32(acc[2]), vget_low_f32(acc[3]));
            let odd1 = vcombine_f32(vget_high_f32(acc[2]), vget_high_f32(acc[3]));
            vst1q_f32(rows[0].as_mut_ptr(), even0);
            vst1q_f32(rows[1].as_mut_ptr(), odd0);
            vst1q_f32(rows[0].as_mut_ptr().add(4), even1);
            vst1q_f32(rows[1].as_mut_ptr().add(4), odd1);
        }
        out
    }
}

/// Eight interleaved rows by one token.
/// SAFETY: the caller checks NEON and DOTPROD.
#[target_feature(enable = "neon,dotprod")]
pub(in crate::quant) unsafe fn wide_one(groups: &[Wide8], x: &[OneBlock]) -> [f32; 8] {
    // SAFETY: every load covers one whole array of its struct.
    unsafe {
        let mut acc = [vdupq_n_f32(0.); 2];
        for (group, a) in groups.iter().zip(x) {
            // [row pair], lanes [r0, r0, r1, r1].
            let mut z = [vdupq_n_s32(0); 4];
            for (w, a) in group.w.iter().zip(a.values.as_chunks::<8>().0) {
                let a = vreinterpretq_s8_u64(vdupq_n_u64(u64::from_le_bytes(*a)));
                for (z, w) in z.iter_mut().zip(w.as_chunks::<2>().0) {
                    *z = integer_add(*z, vld1q_s8(w.as_ptr().cast()), a);
                }
            }
            let [lo, hi] = wide_scales(&group.d);
            let sums = [vpaddq_s32(z[0], z[1]), vpaddq_s32(z[2], z[3])];
            for ((acc, sum), d) in acc.iter_mut().zip(sums).zip([lo, hi]) {
                *acc = vfmaq_f32(*acc, vcvtq_f32_s32(sum), vmulq_n_f32(d, a.scale));
            }
        }
        let mut out = [0.; 8];
        vst1q_f32(out.as_mut_ptr(), acc[0]);
        vst1q_f32(out.as_mut_ptr().add(4), acc[1]);
        out
    }
}

/// Eight interleaved Q4_0 rows by one token.
/// SAFETY: the caller checks NEON and DOTPROD.
#[target_feature(enable = "neon,dotprod")]
pub(in crate::quant) unsafe fn wide_one4(groups: &[Wide4], x: &[OneBlock]) -> [f32; 8] {
    // SAFETY: every load covers one whole array of its struct.
    unsafe {
        let top = vdupq_n_u8(0xf0);
        let mut acc = [vdupq_n_f32(0.); 2];
        for (group, a) in groups.iter().zip(x) {
            // [row pair], lanes [r0, r0, r1, r1], sixteen times the sums.
            let mut z = [vdupq_n_s32(0); 4];
            let x = |chunk: usize| {
                let p = a.values.as_ptr().add(8 * chunk);
                vreinterpretq_s8_s64(vld1q_dup_s64(p.cast()))
            };
            for (h, w) in group.w.iter().enumerate() {
                let (left, right) = (x(h), x(h + 2));
                for (z, w) in z.iter_mut().zip(w.as_chunks::<2>().0) {
                    let w = vld1q_u8(w.as_ptr().cast());
                    let low = vreinterpretq_s8_u8(vshlq_n_u8::<4>(w));
                    let high = vreinterpretq_s8_u8(vandq_u8(w, top));
                    *z = integer_add(*z, low, left);
                    *z = integer_add(*z, high, right);
                }
            }
            let [lo, hi] = wide_scales(&group.d);
            let sums = [vpaddq_s32(z[0], z[1]), vpaddq_s32(z[2], z[3])];
            for ((acc, sum), d) in acc.iter_mut().zip(sums).zip([lo, hi]) {
                // At most 2^19, so the conversion and the division are exact.
                let sum = vcvtq_n_f32_s32::<4>(sum);
                *acc = vfmaq_f32(*acc, sum, vmulq_n_f32(d, a.scale));
            }
        }
        let mut out = [0.; 8];
        vst1q_f32(out.as_mut_ptr(), acc[0]);
        vst1q_f32(out.as_mut_ptr().add(4), acc[1]);
        out
    }
}

/// `Wide4::expand` for a run of blocks.
/// SAFETY: the caller checks NEON.
#[cfg(test)]
#[target_feature(enable = "neon")]
pub(in crate::quant) unsafe fn expand(groups: &[Wide4], out: &mut [Wide8]) {
    for (group, out) in groups.iter().zip(out) {
        out.d = group.d;
        let (first, second) = out.w.split_at_mut(2);
        for ((w, low), high) in group.w.iter().zip(first).zip(second) {
            let pairs = low.as_chunks_mut::<2>().0.iter_mut();
            let pairs = pairs.zip(high.as_chunks_mut::<2>().0);
            for (w, (low, high)) in w.as_chunks::<2>().0.iter().zip(pairs) {
                // SAFETY: the load and both stores cover two arrays of eight.
                unsafe {
                    let w = vld1q_s8(w.as_ptr().cast());
                    let left = vshrq_n_s8::<4>(vshlq_n_s8::<4>(w));
                    vst1q_s8(low.as_mut_ptr().cast(), left);
                    vst1q_s8(high.as_mut_ptr().cast(), vshrq_n_s8::<4>(w));
                }
            }
        }
    }
}
