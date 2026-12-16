//! ARM NEON, DOTPROD and I8MM for GGUF projections, keeping the reference's
//! float operations and their order.
pub(super) mod q5;
use super::packed::{Block, arm_reference, reference_affine};
use crate::cpu::decode_half;
use std::arch::{aarch64::*, asm};

// Group signed products into the same four lanes with or without SDOT.
// SAFETY: the caller must check NEON and, when SDOT is true, DOTPROD.
#[inline(always)]
pub(super) unsafe fn integer_dot<const SDOT: bool>(w: int8x16_t, x: int8x16_t) -> int32x4_t {
    unsafe {
        if SDOT {
            integer_add(vdupq_n_s32(0), w, x)
        } else {
            let lo = vmull_s8(vget_low_s8(w), vget_low_s8(x));
            let hi = vmull_high_s8(w, x);
            vpaddq_s32(vpaddlq_s16(lo), vpaddlq_s16(hi))
        }
    }
}

// Q5 high bits are stored as a little-endian bitmap, one byte per 8 lanes.
#[inline(always)]
unsafe fn expand(nibbles: uint8x16_t, a: u8, b: u8) -> int8x16_t {
    unsafe {
        let bits = vcombine_u8(vdup_n_u8(a), vdup_n_u8(b));
        let selectors = vdupq_n_u64(0x8040201008040201u64);
        let high = vtstq_u8(bits, vreinterpretq_u8_u64(selectors));
        // q = low + 16*high - 16. Select 0 or 16 to subtract.
        vreinterpretq_s8_u8(vsubq_u8(nibbles, vbicq_u8(vdupq_n_u8(16), high)))
    }
}

#[target_feature(enable = "neon")]
pub(super) unsafe fn dot<const WIDTH: usize>(x: &[u8], w: &[u8]) -> f32 {
    // SAFETY: the caller checked NEON. Check SDOT once per entire row.
    unsafe {
        if std::arch::is_aarch64_feature_detected!("dotprod") {
            dot_sdot::<WIDTH>(x, w)
        } else {
            dot_row::<WIDTH, false>(x, w)
        }
    }
}

#[target_feature(enable = "neon,dotprod")]
unsafe fn dot_sdot<const WIDTH: usize>(x: &[u8], w: &[u8]) -> f32 {
    unsafe { dot_row::<WIDTH, true>(x, w) }
}

#[inline(always)]
unsafe fn dot_row<const WIDTH: usize, const SDOT: bool>(x: &[u8], w: &[u8]) -> f32 {
    const { assert!(WIDTH == 18 || WIDTH == 22 || WIDTH == 34) };
    // SAFETY: the enclosing dispatch requires NEON.
    let mut lo = unsafe { vdupq_n_f32(0.) };
    let mut hi = lo;
    for (a, b) in x.as_chunks::<34>().0.iter().zip(w.as_chunks::<WIDTH>().0) {
        // Both loads stay inside their fixed-width chunks. Keep the original
        // two sets of four integer sums separate until the final reduction.
        unsafe {
            let (l, h) = if WIDTH == 18 {
                let q = vld1q_u8(b.as_ptr().add(2));
                let bias = vdupq_n_u8(8);
                (
                    vreinterpretq_s8_u8(vsubq_u8(vandq_u8(q, vdupq_n_u8(15)), bias)),
                    vreinterpretq_s8_u8(vsubq_u8(vshrq_n_u8::<4>(q), bias)),
                )
            } else if WIDTH == 22 {
                let q = vld1q_u8(b.as_ptr().add(6));
                (
                    expand(vandq_u8(q, vdupq_n_u8(15)), b[2], b[3]),
                    expand(vshrq_n_u8::<4>(q), b[4], b[5]),
                )
            } else {
                (
                    vld1q_s8(b.as_ptr().add(2).cast()),
                    vld1q_s8(b.as_ptr().add(18).cast()),
                )
            };
            let u = vld1q_s8(a.as_ptr().add(2).cast());
            let v = vld1q_s8(a.as_ptr().add(18).cast());
            let scale = decode_half([a[0], a[1]]) * decode_half([b[0], b[1]]);
            lo = vfmaq_n_f32(lo, vcvtq_f32_s32(integer_dot::<SDOT>(l, u)), scale);
            hi = vfmaq_n_f32(hi, vcvtq_f32_s32(integer_dot::<SDOT>(h, v)), scale);
        }
    }
    // SAFETY: both specializations run under NEON.
    unsafe { reduce([lo, hi]) }
}

/// Share the low nibbles, high bitmap and weight scale across four queries.
/// The two four-lane FMA chains per query match a standalone Q5_0 dot.
#[target_feature(enable = "neon")]
pub(super) unsafe fn q5_four(x: [&[[u8; 34]]; 4], rows: &[[u8; 22]]) -> [f32; 4] {
    // SAFETY: the outer dispatch checks NEON and all slices have one block
    // per 32 columns. SDOT is only reached when detected at runtime.
    unsafe {
        if std::arch::is_aarch64_feature_detected!("dotprod") {
            q5_four_sdot(x, rows)
        } else {
            q5_four_inner::<false>(x, rows)
        }
    }
}
#[target_feature(enable = "neon,dotprod")]
unsafe fn q5_four_sdot(x: [&[[u8; 34]]; 4], rows: &[[u8; 22]]) -> [f32; 4] {
    unsafe { q5_four_inner::<true>(x, rows) }
}
#[inline(always)]
unsafe fn q5_four_inner<const SDOT: bool>(x: [&[[u8; 34]]; 4], rows: &[[u8; 22]]) -> [f32; 4] {
    // SAFETY: loads at 6..22 and 2..34 are contained in each typed block.
    unsafe {
        let mut acc = [[vdupq_n_f32(0.); 2]; 4];
        for (i, b) in rows.iter().enumerate() {
            let raw = vld1q_u8(b.as_ptr().add(6));
            let lo = expand(vandq_u8(raw, vdupq_n_u8(15)), b[2], b[3]);
            let hi = expand(vshrq_n_u8::<4>(raw), b[4], b[5]);
            let d = decode_half([b[0], b[1]]);
            for t in 0..4 {
                let a = &x[t][i];
                let scale = decode_half([a[0], a[1]]) * d;
                let u = vld1q_s8(a.as_ptr().add(2).cast());
                let v = vld1q_s8(a.as_ptr().add(18).cast());
                acc[t][0] =
                    vfmaq_n_f32(acc[t][0], vcvtq_f32_s32(integer_dot::<SDOT>(lo, u)), scale);
                acc[t][1] =
                    vfmaq_n_f32(acc[t][1], vcvtq_f32_s32(integer_dot::<SDOT>(hi, v)), scale);
            }
        }
        acc.map(|v| reduce(v))
    }
}

#[inline(always)]
pub(super) unsafe fn reduce([lo, hi]: [float32x4_t; 2]) -> f32 {
    unsafe {
        let sum = vaddq_f32(lo, hi);
        let pair = vadd_f32(vget_low_f32(sum), vget_high_f32(sum));
        vget_lane_f32::<0>(pair) + vget_lane_f32::<1>(pair)
    }
}

// The stable Rust I8MM intrinsics are unavailable on our toolchain.
// Specialize the entire row so each group uses one selected instruction.
// All Q4_K and Q5_K values fit both the signed and unsigned dot formats.
const NEON: u8 = 0;
const DOT: u8 = 1;
const I8MM: u8 = 2;

#[inline(always)]
unsafe fn affine_add<const MODE: u8>(mut z: int32x4_t, q: uint8x16_t, x: int8x16_t) -> int32x4_t {
    // SAFETY: only instantiated under the corresponding target wrapper.
    unsafe {
        if MODE == I8MM {
            asm!("usdot {z:v}.4s, {q:v}.16b, {x:v}.16b",
                 z=inout(vreg) z,q=in(vreg) q,x=in(vreg) x,options(nomem,nostack,pure));
            z
        } else if MODE == DOT {
            integer_add(z, vreinterpretq_s8_u8(q), x)
        } else {
            vaddq_s32(z, integer_dot::<false>(vreinterpretq_s8_u8(q), x))
        }
    }
}

#[inline(always)]
unsafe fn affine_row<const WIDTH: usize, const MODE: u8>(row: &[[u8; WIDTH]], x: &[Block]) -> f32 {
    const { assert!(WIDTH == 144 || WIDTH == 176) }
    let baseline = arm_reference();
    let (mut acc, mut offset) = (0f32, 0f32);
    for (b, x) in row.iter().zip(x) {
        // Each plane contains the low nibbles for two groups. Q5_K
        // adds one 32-byte bitmap after the header, one bit per group.
        let mut min = 0i32;
        // SAFETY: the low planes occupy the final 128 bytes. Bitmap
        // loads stay in 16..48 and each group consumes 32 activations.
        let total = unsafe {
            let mut total = vdupq_n_s32(0);
            for plane in 0..4 {
                let low = [0, 16].map(|h| vld1q_u8(b.as_ptr().add(WIDTH - 128 + plane * 32 + h)));
                for half in 0..2 {
                    let g = 2 * plane + half;
                    let (sc, m) = super::scale_min(&b[4..16], g);
                    min += i32::from(m) * x.sums[g];
                    let mut lanes = vdupq_n_s32(0);
                    for (j, raw) in low.into_iter().enumerate() {
                        let mut q = if half == 0 {
                            vandq_u8(raw, vdupq_n_u8(15))
                        } else {
                            vshrq_n_u8::<4>(raw)
                        };
                        if WIDTH == 176 {
                            let bitmap = vld1q_u8(b.as_ptr().add(16 + 16 * j));
                            let high =
                                vandq_u8(vshlq_u8(bitmap, vdupq_n_s8(4 - g as i8)), vdupq_n_u8(16));
                            q = vorrq_u8(q, high);
                        }
                        let a = vld1q_s8(x.values.as_ptr().add(32 * g + 16 * j));
                        lanes = affine_add::<MODE>(lanes, q, a);
                    }
                    total = vmlaq_n_s32(total, lanes, i32::from(sc));
                }
            }
            vaddvq_s32(total)
        };
        // Bound: 256*31*127*63 fits i32. Retain the scalar FMA order.
        if baseline {
            acc = reference_affine(
                WIDTH == 144,
                acc,
                decode_half([b[0], b[1]]) * x.scale,
                decode_half([b[2], b[3]]) * x.scale,
                total,
                min,
            );
            continue;
        }
        offset = (decode_half([b[2], b[3]]) * x.scale).mul_add(min as f32, offset);
        acc = (decode_half([b[0], b[1]]) * x.scale).mul_add(total as f32, acc);
    }
    acc - offset
}

#[target_feature(enable = "neon,i8mm")]
unsafe fn affine_i8mm<const W: usize>(row: &[[u8; W]], x: &[Block]) -> f32 {
    unsafe { affine_row::<W, I8MM>(row, x) }
}
#[target_feature(enable = "neon,dotprod")]
unsafe fn affine_sdot<const W: usize>(row: &[[u8; W]], x: &[Block]) -> f32 {
    unsafe { affine_row::<W, DOT>(row, x) }
}
#[target_feature(enable = "neon")]
pub(super) unsafe fn affine<const W: usize>(row: &[[u8; W]], x: &[Block]) -> f32 {
    // SAFETY: select once per row. The baseline needs only NEON.
    unsafe {
        if std::arch::is_aarch64_feature_detected!("i8mm") {
            affine_i8mm(row, x)
        } else if std::arch::is_aarch64_feature_detected!("dotprod") {
            affine_sdot(row, x)
        } else {
            affine_row::<W, NEON>(row, x)
        }
    }
}

pub(super) mod tile;

#[inline(always)]
unsafe fn integer_add(mut z: int32x4_t, w: int8x16_t, x: int8x16_t) -> int32x4_t {
    unsafe {
        asm!("sdot {z:v}.4s, {w:v}.16b, {x:v}.16b",
             z=inout(vreg) z,w=in(vreg) w,x=in(vreg) x,options(nomem,nostack,pure));
    }
    z
}

// Q4_K for N tokens. Integer sums are exact, so they may be formed in any
// order. Each token then applies the two float steps of the one-token path,
// block by block.
#[target_feature(enable = "dotprod")]
pub(super) unsafe fn q4k_tokens<const N: usize>(
    row: &[[u8; 144]],
    x: [&[Block]; N],
) -> ([[f32; 8]; N], [f32; N]) {
    let baseline = arm_reference();
    let mut acc = [[0f32; 8]; N];
    let mut offset = [0f32; N];
    for (i, b) in row.iter().enumerate() {
        let tokens: [&Block; N] = std::array::from_fn(|t| &x[t][i]);
        let pairs: [(u8, u8); 8] = std::array::from_fn(|g| super::scale_min(&b[4..16], g));
        let mins: [i32; 8] = std::array::from_fn(|g| i32::from(pairs[g].1));
        // Group sums times their scales. At most 256 * 15 * 127 * 63.
        let mut totals = [vdupq_n_s32(0); N];
        for (plane, two) in pairs.as_chunks::<2>().0.iter().enumerate() {
            // SAFETY: four 32-byte planes follow the 16-byte header, and each
            // holds two groups of 32 activations of a 256-value block.
            unsafe {
                let raw = [0, 16].map(|half| vld1q_u8(b.as_ptr().add(16 + plane * 32 + half)));
                let low = raw.map(|r| vreinterpretq_s8_u8(vandq_u8(r, vdupq_n_u8(15))));
                let high = raw.map(|r| vreinterpretq_s8_u8(vshrq_n_u8::<4>(r)));
                for (total, token) in totals.iter_mut().zip(tokens) {
                    let a = token.values.as_ptr().add(plane * 64);
                    for (g, (q, &(scale, _))) in [low, high].iter().zip(two).enumerate() {
                        let mut lanes = vdupq_n_s32(0);
                        lanes = integer_add(lanes, q[0], vld1q_s8(a.add(32 * g)));
                        lanes = integer_add(lanes, q[1], vld1q_s8(a.add(32 * g + 16)));
                        *total = vmlaq_n_s32(*total, lanes, i32::from(scale));
                    }
                }
            }
        }
        let (d, dmin) = (decode_half([b[0], b[1]]), decode_half([b[2], b[3]]));
        // SAFETY: both arrays hold eight integers.
        let min = unsafe { [vld1q_s32(mins.as_ptr()), vld1q_s32(mins.as_ptr().add(4))] };
        for t in 0..N {
            let token = tokens[t];
            let min_sum = unsafe {
                let low = vmulq_s32(min[0], vld1q_s32(token.sums.as_ptr()));
                vaddvq_s32(vmlaq_s32(
                    low,
                    min[1],
                    vld1q_s32(token.sums.as_ptr().add(4)),
                ))
            };
            if baseline {
                acc[t][0] = reference_affine(
                    true,
                    acc[t][0],
                    d * token.scale,
                    dmin * token.scale,
                    vaddvq_s32(totals[t]),
                    min_sum,
                );
                continue;
            }
            offset[t] = (dmin * token.scale).mul_add(min_sum as f32, offset[t]);
            acc[t][0] = (d * token.scale).mul_add(vaddvq_s32(totals[t]) as f32, acc[t][0]);
        }
    }
    (acc, offset)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn affine_variants_match_neon() {
        let dot = std::arch::is_aarch64_feature_detected!("dotprod");
        let i8mm = std::arch::is_aarch64_feature_detected!("i8mm");
        eprintln!("ARM affine features dotprod={dot} i8mm={i8mm}");
        if !std::arch::is_aarch64_feature_detected!("neon") {
            return;
        }
        let activations: [Block; 3] = std::array::from_fn(|k| {
            let values = std::array::from_fn(|i| (((i * 41 + k * 13) % 255) as i16 - 127) as i8);
            Block {
                values,
                scale: (k + 1) as f32 / 79.,
                sums: std::array::from_fn(|i| {
                    values[i * 32..][..32].iter().copied().map(i32::from).sum()
                }),
                halves: std::array::from_fn(|i| {
                    values[i * 16..][..16].iter().copied().map(i16::from).sum()
                }),
            }
        });
        let weights: [[u8; 176]; 3] = std::array::from_fn(|k| {
            let mut b = std::array::from_fn(|i| (i * 37 + k * 17) as u8);
            b[..4].copy_from_slice(&[0x9d, 0xaf, 0xc7, 0x2a]);
            b
        });
        // SAFETY: only execute extensions reported by this CPU.
        unsafe {
            let expected = affine_row::<176, NEON>(&weights, &activations).to_bits();
            if dot {
                assert_eq!(affine_sdot(&weights, &activations).to_bits(), expected);
            }
            if i8mm {
                assert_eq!(affine_i8mm(&weights, &activations).to_bits(), expected);
            }
            assert_eq!(affine(&weights, &activations).to_bits(), expected);
        }
    }
}
