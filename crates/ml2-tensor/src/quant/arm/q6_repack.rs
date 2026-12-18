//! Eight interleaved Q6_K rows by four tokens with SMMLA, and by one token
//! with SDOT. Both keep the eight integer lanes of the scalar kernel apart
//! until each is converted and fused, so scores match `PackedK::dot` to the bit.
use super::super::{
    packed::finish,
    q6_repack::{BatchBlock, OneBlock, Wide6},
};
use super::tile::mmla;
use std::arch::aarch64::*;

/// Sixteen bytes of two adjacent rows of an eight-column chunk.
#[inline(always)]
unsafe fn load(rows: &[[u8; 8]; 8], pair: usize) -> uint8x16_t {
    // SAFETY: pair < 4, so the 16 bytes at 16 * pair lie inside the 64.
    unsafe { vld1q_u8(rows.as_ptr().cast::<u8>().add(16 * pair)) }
}

/// The six-bit values of one eight-column chunk of two rows for the four
/// groups of a 128-column tile, as in the GGUF block: the low nibbles of the
/// first file for group 0 and of the second for group 1, the high nibbles for
/// groups 2 and 3, and two bits of the high file per group.
#[inline(always)]
unsafe fn unpack(w: &Wide6, tile: usize, chunk: usize, pair: usize) -> [uint8x16_t; 4] {
    // SAFETY: loads stay inside the fixed arrays, see `load`.
    unsafe {
        let low = vdupq_n_u8(15);
        let bits = vdupq_n_u8(48);
        let l0 = load(&w.ql[tile][chunk][0], pair);
        let l1 = load(&w.ql[tile][chunk][1], pair);
        let h = load(&w.qh[tile][chunk], pair);
        [
            vorrq_u8(vandq_u8(l0, low), vandq_u8(vshlq_n_u8::<4>(h), bits)),
            vorrq_u8(vandq_u8(l1, low), vandq_u8(vshlq_n_u8::<2>(h), bits)),
            vorrq_u8(vshrq_n_u8::<4>(l0), vandq_u8(h, bits)),
            vorrq_u8(vshrq_n_u8::<4>(l1), vandq_u8(vshrq_n_u8::<2>(h), bits)),
        ]
    }
}

/// [r0, r0, r1, r1] scale of one sub-block, matching an SMMLA or SDOT result
/// of [r0 lane, r0 lane, r1 lane, r1 lane].
#[inline(always)]
unsafe fn scale_pair(w: &Wide6, pair: usize, sub: usize) -> int32x4_t {
    unsafe {
        let [s0, s1] = w.scales[pair][sub];
        vcombine_s32(vdup_n_s32(s0.into()), vdup_n_s32(s1.into()))
    }
}

/// [row][half] sixteen scales of each row of a pair, widened. Half 0 holds
/// sub-blocks 0..8 and half 1 sub-blocks 8..16.
#[inline(always)]
unsafe fn row_scales(w: &Wide6, pair: usize) -> [[int16x8_t; 2]; 2] {
    // SAFETY: the 32 bytes of a pair hold [sub-block][row] pairs.
    unsafe {
        let at = w.scales[pair].as_ptr().cast::<i8>();
        let (a, b) = (vld1q_s8(at), vld1q_s8(at.add(16)));
        [vuzp1q_s8(a, b), vuzp2q_s8(a, b)].map(|v| [vmovl_s8(vget_low_s8(v)), vmovl_high_s8(v)])
    }
}

/// Subtract the signed zero point in the lanes of the scalar kernel.
#[inline(always)]
unsafe fn centered(
    lanes: int32x4_t,
    scales: int16x8_t,
    halves: &[i16; 16],
    half: usize,
) -> int32x4_t {
    // SAFETY: halves holds 16 signed activation sums, half is 0 or 1.
    unsafe {
        let h = vld1q_s16(halves.as_ptr().add(half * 8));
        let pairs = vpaddq_s32(
            vmull_s16(vget_low_s16(scales), vget_low_s16(h)),
            vmull_high_s16(scales, h),
        );
        vmlsq_n_s32(lanes, pairs, 32)
    }
}

/// Columns of four vectors become four vectors of their lanes.
#[inline(always)]
unsafe fn transpose(a: [int32x4_t; 4]) -> [int32x4_t; 4] {
    unsafe {
        let t = [
            vtrn1q_s32(a[0], a[1]),
            vtrn2q_s32(a[0], a[1]),
            vtrn1q_s32(a[2], a[3]),
            vtrn2q_s32(a[2], a[3]),
        ]
        .map(|v| vreinterpretq_s64_s32(v));
        [
            vzip1q_s64(t[0], t[2]),
            vzip1q_s64(t[1], t[3]),
            vzip2q_s64(t[0], t[2]),
            vzip2q_s64(t[1], t[3]),
        ]
        .map(|v| vreinterpretq_s32_s64(v))
    }
}

#[inline(always)]
unsafe fn reduce(acc: [float32x4_t; 2]) -> f32 {
    unsafe {
        let mut lanes = [0.; 8];
        vst1q_f32(lanes.as_mut_ptr(), acc[0]);
        vst1q_f32(lanes.as_mut_ptr().add(4), acc[1]);
        finish(lanes, 0.)
    }
}

/// Returns [row][token] for eight resident rows. Each pair of rows takes
/// every block with two token pairs. The activations are masked to four of
/// every eight columns, so one SMMLA yields the exact four-product lane sums
/// [r0t0, r0t1, r1t0, r1t1] that the one-token kernel keeps apart. After the
/// scaled sums over a block they are transposed to [lane] by row and token.
///
/// # Safety
/// The CPU must support NEON and I8MM.
#[target_feature(enable = "neon,i8mm")]
#[allow(clippy::needless_range_loop)] // The indices address several arrays.
pub(in crate::quant) unsafe fn q6_8x4(groups: &[Wide6], x: &[BatchBlock]) -> [[f32; 4]; 8] {
    // SAFETY: every load covers 16 bytes of a fixed array, see the helpers.
    unsafe {
        let mut out = [[0.; 4]; 8];
        for pair in 0..4 {
            // [row of the pair][token][half]
            let mut acc = [[[vdupq_n_f32(0.); 2]; 4]; 2];
            for (w, a) in groups.iter().zip(x) {
                let scales = row_scales(w, pair);
                let d = [w.d[2 * pair], w.d[2 * pair + 1]];
                for half in 0..2 {
                    // [lane of the half's four][token pair]
                    let mut sums = [[vdupq_n_s32(0); 2]; 4];
                    for tile in 0..2 {
                        // [chunk of the half][group]
                        let q = [
                            unpack(w, tile, 2 * half, pair),
                            unpack(w, tile, 2 * half + 1, pair),
                        ];
                        for g in 0..4 {
                            let group = 4 * tile + g;
                            let scale = scale_pair(w, pair, 2 * group + half);
                            for c in 0..2 {
                                let weights = vreinterpretq_s8_u8(q[c][g]);
                                let chunk = 4 * group + 2 * half + c;
                                for tp in 0..2 {
                                    for mask in 0..2 {
                                        let act = vld1q_s8(a.act[chunk][tp][mask].as_ptr());
                                        let dot = mmla(vdupq_n_s32(0), weights, act);
                                        let sum = &mut sums[2 * c + mask][tp];
                                        *sum = vmlaq_s32(*sum, dot, scale);
                                    }
                                }
                            }
                        }
                    }
                    for tp in 0..2 {
                        let columns =
                            transpose([sums[0][tp], sums[1][tp], sums[2][tp], sums[3][tp]]);
                        for (j, lanes) in columns.into_iter().enumerate() {
                            let (r, t) = (j / 2, 2 * tp + j % 2);
                            let sum = centered(lanes, scales[r][half], &a.halves[t], half);
                            acc[r][t][half] =
                                vfmaq_n_f32(acc[r][t][half], vcvtq_f32_s32(sum), d[r] * a.scale[t]);
                        }
                    }
                }
            }
            for r in 0..2 {
                for t in 0..4 {
                    out[2 * pair + r][t] = reduce(acc[r][t]);
                }
            }
        }
        out
    }
}

/// Returns the scores of eight resident rows for one token. SDOT lanes sum
/// four columns, so the two rows of a register give [r0, r0, r1, r1] lanes
/// and need no masking.
///
/// # Safety
/// The CPU must support NEON and DOTPROD.
#[target_feature(enable = "neon,dotprod")]
#[allow(clippy::needless_range_loop)] // The indices address several arrays.
pub(in crate::quant) unsafe fn q6_8x1(groups: &[Wide6], x: &[OneBlock]) -> [f32; 8] {
    // SAFETY: every load covers 16 bytes of a fixed array, see the helpers.
    unsafe {
        let mut out = [0.; 8];
        for pair in 0..4 {
            // [row of the pair][half]
            let mut acc = [[vdupq_n_f32(0.); 2]; 2];
            for (w, a) in groups.iter().zip(x) {
                let scales = row_scales(w, pair);
                let d = [w.d[2 * pair], w.d[2 * pair + 1]];
                for half in 0..2 {
                    // [chunk of the half]: [r0 lane 2c, r0 lane 2c + 1, r1 ...]
                    let mut sums = [vdupq_n_s32(0); 2];
                    for tile in 0..2 {
                        let q = [
                            unpack(w, tile, 2 * half, pair),
                            unpack(w, tile, 2 * half + 1, pair),
                        ];
                        for g in 0..4 {
                            let group = 4 * tile + g;
                            let scale = scale_pair(w, pair, 2 * group + half);
                            for c in 0..2 {
                                let act = vld1q_s8(a.act[4 * group + 2 * half + c].as_ptr());
                                let weights = vreinterpretq_s8_u8(q[c][g]);
                                let dot = vdotq_s32(vdupq_n_s32(0), weights, act);
                                sums[c] = vmlaq_s32(sums[c], dot, scale);
                            }
                        }
                    }
                    let lanes = [
                        vcombine_s32(vget_low_s32(sums[0]), vget_low_s32(sums[1])),
                        vcombine_s32(vget_high_s32(sums[0]), vget_high_s32(sums[1])),
                    ];
                    for r in 0..2 {
                        let sum = centered(lanes[r], scales[r][half], &a.halves, half);
                        acc[r][half] =
                            vfmaq_n_f32(acc[r][half], vcvtq_f32_s32(sum), d[r] * a.scale);
                    }
                }
            }
            for r in 0..2 {
                out[2 * pair + r] = reduce(acc[r]);
            }
        }
        out
    }
}
