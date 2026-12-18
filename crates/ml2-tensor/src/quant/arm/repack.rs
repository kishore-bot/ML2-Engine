//! Four or eight interleaved Q4_K rows by four tokens with SMMLA, and eight
//! rows by one token with SDOT.
use super::super::{
    packed::Block,
    q4_repack::{Group, OneBlock, TokenBlock, Wide},
};
use super::tile::mmla;
use std::{arch::aarch64::*, borrow::Borrow};

/// Four bytes widened to four i32 lanes.
#[inline(always)]
unsafe fn widen(b: [u8; 4]) -> int32x4_t {
    unsafe {
        let bytes = vreinterpret_u8_u32(vdup_n_u32(u32::from_le_bytes(b)));
        vreinterpretq_s32_u32(vmovl_u16(vget_low_u16(vmovl_u8(bytes))))
    }
}

/// Returns [row][token]. SMMLA on two packed rows and two tokens gives
/// [r0t0, r0t1, r1t0, r1t1] over eight columns. Integer sums are complete
/// per block before the same two float steps as the one-token path.
///
/// # Safety
/// The CPU must support NEON and I8MM.
#[target_feature(enable = "neon,i8mm")]
#[allow(clippy::needless_range_loop)] // The indices also address activations.
pub(in crate::quant) unsafe fn q4_4x4<G: Borrow<Group>>(
    groups: impl Iterator<Item = G>,
    x: [&[Block]; 4],
) -> [[f32; 4]; 4] {
    // SAFETY: weight loads cover whole 16-byte arrays. Activation loads read
    // eight bytes at 32 * group + 8 * chunk, at most 256 of a checked Block.
    unsafe {
        let mut acc = [vdupq_n_f32(0.); 4];
        let mut offset = acc;
        for (i, group) in groups.enumerate() {
            let group = group.borrow();
            let a = [&x[0][i], &x[1][i], &x[2][i], &x[3][i]];
            // [row pair][token pair] for totals, [row] by token for mins.
            let mut totals = [[vdupq_n_s32(0); 2]; 2];
            let mut mins = [vdupq_n_s32(0); 4];
            for plane in 0..4 {
                // [nibble half][row pair][token pair]
                let mut sums = [[[vdupq_n_s32(0); 2]; 2]; 2];
                for chunk in 0..4 {
                    let w0 = vld1q_u8(group.w[plane][chunk][0].as_ptr());
                    let w1 = vld1q_u8(group.w[plane][chunk][1].as_ptr());
                    let low = |w| vreinterpretq_s8_u8(vandq_u8(w, vdupq_n_u8(15)));
                    let high = |w| vreinterpretq_s8_u8(vshrq_n_u8::<4>(w));
                    let w = [[low(w0), low(w1)], [high(w0), high(w1)]];
                    for half in 0..2 {
                        let at = 32 * (2 * plane + half) + 8 * chunk;
                        for t in 0..2 {
                            let act = vcombine_s8(
                                vld1_s8(a[2 * t].values.as_ptr().add(at)),
                                vld1_s8(a[2 * t + 1].values.as_ptr().add(at)),
                            );
                            for r in 0..2 {
                                sums[half][r][t] = mmla(sums[half][r][t], w[half][r], act);
                            }
                        }
                    }
                }
                for half in 0..2 {
                    let g = 2 * plane + half;
                    let scales = widen(group.scales[g]);
                    let scales = [vzip1q_s32(scales, scales), vzip2q_s32(scales, scales)];
                    for r in 0..2 {
                        for t in 0..2 {
                            totals[r][t] = vmlaq_s32(totals[r][t], sums[half][r][t], scales[r]);
                        }
                    }
                    let lanes = [a[0].sums[g], a[1].sums[g], a[2].sums[g], a[3].sums[g]];
                    let lanes = vld1q_s32(lanes.as_ptr());
                    for (r, min) in mins.iter_mut().enumerate() {
                        *min = vmlaq_n_s32(*min, lanes, i32::from(group.mins[g][r]));
                    }
                }
            }
            let scales = [a[0].scale, a[1].scale, a[2].scale, a[3].scale];
            let scale = vld1q_f32(scales.as_ptr());
            for r in 0..4 {
                let [first, second] = totals[r / 2];
                let total = if r % 2 == 0 {
                    vcombine_s32(vget_low_s32(first), vget_low_s32(second))
                } else {
                    vcombine_s32(vget_high_s32(first), vget_high_s32(second))
                };
                acc[r] = vfmaq_f32(acc[r], vmulq_n_f32(scale, group.d[r]), vcvtq_f32_s32(total));
                offset[r] = vfmaq_f32(
                    offset[r],
                    vmulq_n_f32(scale, group.dmin[r]),
                    vcvtq_f32_s32(mins[r]),
                );
            }
        }
        let mut out = [[0.; 4]; 4];
        for r in 0..4 {
            vst1q_f32(out[r].as_mut_ptr(), vsubq_f32(acc[r], offset[r]));
        }
        out
    }
}

/// Returns [row][token] for eight resident rows. Both layouts are already
/// interleaved, so each register is one load.
///
/// # Safety
/// The CPU must support NEON and I8MM.
#[target_feature(enable = "neon,i8mm")]
#[allow(clippy::needless_range_loop)] // The indices address several arrays.
pub(in crate::quant) unsafe fn q4_8x4(groups: &[Wide], x: &[TokenBlock]) -> [[f32; 4]; 8] {
    // SAFETY: every load covers 16 bytes of a fixed array: two adjacent
    // weight rows, one activation pair, four sums or four scales.
    unsafe {
        let mut acc = [vdupq_n_f32(0.); 8];
        let mut offset = acc;
        for (group, a) in groups.iter().zip(x) {
            // [row pair][token pair] holds [r0t0, r0t1, r1t0, r1t1].
            let mut totals = [[vdupq_n_s32(0); 2]; 4];
            for plane in 0..4 {
                // [nibble half][row pair][token pair]
                let mut sums = [[[vdupq_n_s32(0); 2]; 4]; 2];
                for chunk in 0..4 {
                    // Literal loads keep closures out of the inner loop.
                    let low = &a.values[2 * plane][chunk];
                    let high = &a.values[2 * plane + 1][chunk];
                    let act = [
                        [vld1q_s8(low[0].as_ptr()), vld1q_s8(low[1].as_ptr())],
                        [vld1q_s8(high[0].as_ptr()), vld1q_s8(high[1].as_ptr())],
                    ];
                    let rows = group.w[plane][chunk].as_flattened();
                    for p in 0..4 {
                        let w = vld1q_u8(rows[16 * p..][..16].as_ptr());
                        let w = [
                            vreinterpretq_s8_u8(vandq_u8(w, vdupq_n_u8(15))),
                            vreinterpretq_s8_u8(vshrq_n_u8::<4>(w)),
                        ];
                        for half in 0..2 {
                            for t in 0..2 {
                                sums[half][p][t] = mmla(sums[half][p][t], w[half], act[half][t]);
                            }
                        }
                    }
                }
                for half in 0..2 {
                    let scales = vmovl_u8(vld1_u8(group.scales[2 * plane + half].as_ptr()));
                    let four = [
                        vreinterpretq_s32_u32(vmovl_u16(vget_low_u16(scales))),
                        vreinterpretq_s32_u32(vmovl_u16(vget_high_u16(scales))),
                    ];
                    for p in 0..4 {
                        let s = four[p / 2];
                        let s = if p % 2 == 0 {
                            vzip1q_s32(s, s)
                        } else {
                            vzip2q_s32(s, s)
                        };
                        for t in 0..2 {
                            totals[p][t] = vmlaq_s32(totals[p][t], sums[half][p][t], s);
                        }
                    }
                }
            }
            let scale = vld1q_f32(a.scale.as_ptr());
            for r in 0..8 {
                let [first, second] = totals[r / 2];
                let total = if r % 2 == 0 {
                    vcombine_s32(vget_low_s32(first), vget_low_s32(second))
                } else {
                    vcombine_s32(vget_high_s32(first), vget_high_s32(second))
                };
                acc[r] = vfmaq_f32(acc[r], vmulq_n_f32(scale, group.d[r]), vcvtq_f32_s32(total));
            }
            // Mins come last so their registers do not overlap the SMMLA sums.
            let mut mins = [vdupq_n_s32(0); 8];
            for g in 0..8 {
                let sums = vld1q_s32(a.sums[g].as_ptr());
                for (r, min) in mins.iter_mut().enumerate() {
                    *min = vmlaq_n_s32(*min, sums, i32::from(group.mins[g][r]));
                }
            }
            for r in 0..8 {
                offset[r] = vfmaq_f32(
                    offset[r],
                    vmulq_n_f32(scale, group.dmin[r]),
                    vcvtq_f32_s32(mins[r]),
                );
            }
        }
        let mut out = [[0.; 4]; 8];
        for r in 0..8 {
            vst1q_f32(out[r].as_mut_ptr(), vsubq_f32(acc[r], offset[r]));
        }
        out
    }
}

/// Returns the scores of eight resident rows for one token. An SDOT lane sums
/// four columns, so two rows of a register give [r0, r0, r1, r1] lanes with
/// the eight activation bytes of the chunk repeated, and no column is wasted.
/// The lane sums of a sub-block are added before the integer scale, which is
/// exact, then the float steps are those of `q4_8x4` and `PackedK::dot`.
///
/// # Safety
/// The CPU must support NEON and DOTPROD.
#[target_feature(enable = "neon,dotprod")]
#[allow(clippy::needless_range_loop)] // The indices address several arrays.
pub(in crate::quant) unsafe fn q4_8x1(groups: &[Wide], x: &[OneBlock]) -> [f32; 8] {
    // SAFETY: every load covers 16 bytes of a fixed array, or eight bytes at
    // 64 * plane + 8 * chunk (+ 32) of the 256 activation values, or eight
    // scales or minimums.
    unsafe {
        let mut acc = [vdupq_n_f32(0.); 2];
        let mut offset = acc;
        for (group, a) in groups.iter().zip(x) {
            // [rows 0..4, rows 4..8]
            let mut totals = [vdupq_n_s32(0); 2];
            for plane in 0..4 {
                // [nibble half][row pair]: [r0 lanes 0..4, r0 4..8, r1 ..]
                let mut sums = [[vdupq_n_s32(0); 4]; 2];
                for chunk in 0..4 {
                    let at = 64 * plane + 8 * chunk;
                    let low = vld1_s8(a.values.as_ptr().add(at));
                    let high = vld1_s8(a.values.as_ptr().add(at + 32));
                    let act = [vcombine_s8(low, low), vcombine_s8(high, high)];
                    let rows = group.w[plane][chunk].as_flattened();
                    for p in 0..4 {
                        let w = vld1q_u8(rows[16 * p..][..16].as_ptr());
                        let w = [
                            vreinterpretq_s8_u8(vandq_u8(w, vdupq_n_u8(15))),
                            vreinterpretq_s8_u8(vshrq_n_u8::<4>(w)),
                        ];
                        for half in 0..2 {
                            sums[half][p] = vdotq_s32(sums[half][p], w[half], act[half]);
                        }
                    }
                }
                for half in 0..2 {
                    let s = vmovl_u8(vld1_u8(group.scales[2 * plane + half].as_ptr()));
                    let four = [
                        vreinterpretq_s32_u32(vmovl_u16(vget_low_u16(s))),
                        vreinterpretq_s32_u32(vmovl_u16(vget_high_u16(s))),
                    ];
                    let sum = &sums[half];
                    let rows = [vpaddq_s32(sum[0], sum[1]), vpaddq_s32(sum[2], sum[3])];
                    for i in 0..2 {
                        totals[i] = vmlaq_s32(totals[i], rows[i], four[i]);
                    }
                }
            }
            let scale = a.scale;
            let d = [
                vld1q_f32(group.d.as_ptr()),
                vld1q_f32(group.d.as_ptr().add(4)),
            ];
            for i in 0..2 {
                acc[i] = vfmaq_f32(acc[i], vmulq_n_f32(d[i], scale), vcvtq_f32_s32(totals[i]));
            }
            let mut mins = [vdupq_n_s32(0); 2];
            for g in 0..8 {
                let m = vmovl_u8(vld1_u8(group.mins[g].as_ptr()));
                let four = [
                    vreinterpretq_s32_u32(vmovl_u16(vget_low_u16(m))),
                    vreinterpretq_s32_u32(vmovl_u16(vget_high_u16(m))),
                ];
                for i in 0..2 {
                    mins[i] = vmlaq_n_s32(mins[i], four[i], a.sums[g]);
                }
            }
            let dmin = [
                vld1q_f32(group.dmin.as_ptr()),
                vld1q_f32(group.dmin.as_ptr().add(4)),
            ];
            for i in 0..2 {
                offset[i] = vfmaq_f32(
                    offset[i],
                    vmulq_n_f32(dmin[i], scale),
                    vcvtq_f32_s32(mins[i]),
                );
            }
        }
        let mut out = [0.; 8];
        for i in 0..2 {
            vst1q_f32(out.as_mut_ptr().add(4 * i), vsubq_f32(acc[i], offset[i]));
        }
        out
    }
}
