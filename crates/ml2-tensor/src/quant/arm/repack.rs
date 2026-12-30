//! Four or eight interleaved Q4_K rows by four tokens with SMMLA, and eight
//! rows by one token with USDOT.
use super::super::{
    packed::Block,
    q4_repack::{Group, OneBlock, TokenBlock, Wide},
};
use super::tile::mmla;
use std::{
    arch::{aarch64::*, asm},
    borrow::Borrow,
};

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
                let mask = vdupq_n_u8(15);
                // Keep only one nibble half live at a time to reduce NEON
                // register pressure and eliminate spills in the chunk loop.
                for half in 0..2 {
                    // [row pair][token pair]
                    let mut sums = [[vdupq_n_s32(0); 2]; 2];
                    for chunk in 0..4 {
                        let at = 32 * (2 * plane + half) + 8 * chunk;
                        let act0 = vcombine_s8(
                            vld1_s8(a[0].values.as_ptr().add(at)),
                            vld1_s8(a[1].values.as_ptr().add(at)),
                        );
                        let act1 = vcombine_s8(
                            vld1_s8(a[2].values.as_ptr().add(at)),
                            vld1_s8(a[3].values.as_ptr().add(at)),
                        );
                        for r in 0..2 {
                            let raw = vld1q_u8(group.w[plane][chunk][r].as_ptr());
                            let w = if half == 0 {
                                vreinterpretq_s8_u8(vandq_u8(raw, mask))
                            } else {
                                vreinterpretq_s8_u8(vshrq_n_u8::<4>(raw))
                            };
                            sums[r][0] = mmla(sums[r][0], w, act0);
                            sums[r][1] = mmla(sums[r][1], w, act1);
                        }
                    }
                    let g = 2 * plane + half;
                    let scales = widen(group.scales[g]);
                    let scales = [vzip1q_s32(scales, scales), vzip2q_s32(scales, scales)];
                    for r in 0..2 {
                        for t in 0..2 {
                            totals[r][t] = vmlaq_s32(totals[r][t], sums[r][t], scales[r]);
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

#[inline(always)]
pub(super) unsafe fn usmmla(mut z: int32x4_t, w: uint8x16_t, a: int8x16_t) -> int32x4_t {
    // SAFETY: the caller checks I8MM.
    unsafe {
        asm!("usmmla {z:v}.4s, {w:v}.16b, {a:v}.16b",
             z=inout(vreg) z, w=in(vreg) w, a=in(vreg) a, options(nomem,nostack,pure));
    }
    z
}

#[inline(always)]
pub(super) unsafe fn usdot(mut z: int32x4_t, w: uint8x16_t, a: int8x16_t) -> int32x4_t {
    // SAFETY: the caller checks I8MM.
    unsafe {
        asm!("usdot {z:v}.4s, {w:v}.16b, {a:v}.16b",
             z=inout(vreg) z, w=in(vreg) w, a=in(vreg) a, options(nomem,nostack,pure));
    }
    z
}

/// Eight half precision values. Signaling NaNs do not occur: the matrix checks
/// its scales when it is packed.
#[inline(always)]
pub(super) unsafe fn halves(b: &[[u8; 2]; 8]) -> [float32x4_t; 2] {
    // SAFETY: the load covers the 16 bytes of `b`. FCVTL is baseline NEON.
    unsafe {
        let v = vld1q_u8(b.as_ptr().cast());
        let (low, high): (float32x4_t, float32x4_t);
        asm!("fcvtl {l:v}.4s, {v:v}.4h", v = in(vreg) v, l = lateout(vreg) low,
             options(pure, nomem, nostack, preserves_flags));
        asm!("fcvtl2 {h:v}.4s, {v:v}.8h", v = in(vreg) v, h = lateout(vreg) high,
             options(pure, nomem, nostack, preserves_flags));
        [low, high]
    }
}

/// The minimums of rows `2 * k` and `2 * k + 1`, eight adjacent groups each.
#[inline(always)]
pub(super) unsafe fn minimums(group: &Wide) -> [uint8x16_t; 4] {
    // SAFETY: the loads cover the 64 bytes of `scales` and the 32 of `mins`.
    unsafe {
        let low =
            |k: usize| vshrq_n_u8::<6>(vld1q_u8(group.scales.as_ptr().cast::<u8>().add(16 * k)));
        let high = |k: usize| vld1q_u8(group.mins.as_ptr().cast::<u8>().add(16 * k));
        let (a, b, four) = (high(0), high(1), vdupq_n_u8(15));
        [
            vsliq_n_u8::<2>(low(0), vandq_u8(a, four)),
            vsliq_n_u8::<2>(low(1), vandq_u8(b, four)),
            vsliq_n_u8::<2>(low(2), vshrq_n_u8::<4>(a)),
            vsliq_n_u8::<2>(low(3), vshrq_n_u8::<4>(b)),
        ]
    }
}

/// The six-bit scales of group `g`, one byte per row.
#[inline(always)]
pub(super) unsafe fn six(group: &Wide, g: usize) -> uint8x16_t {
    // SAFETY: the load covers the eight bytes of the group.
    unsafe {
        let v = vand_u8(vld1_u8(group.scales[g].as_ptr()), vdup_n_u8(63));
        vcombine_u8(v, vdup_n_u8(0))
    }
}

/// Table indices that widen bytes `at` to four i32 lanes. Out of range
/// indices give zero.
pub(super) const fn lanes(at: [u8; 4]) -> [u8; 16] {
    let mut out = [255; 16];
    let mut i = 0;
    while i < 4 {
        out[4 * i] = at[i];
        i += 1;
    }
    out
}

/// Widens the scales of `six` to the lanes of row pair `k`, each twice.
pub(super) const PAIRS: [[u8; 16]; 4] = [
    lanes([0, 0, 1, 1]),
    lanes([2, 2, 3, 3]),
    lanes([4, 4, 5, 5]),
    lanes([6, 6, 7, 7]),
];

/// The four token scales times the scale of `row`.
#[inline(always)]
pub(super) unsafe fn scaled(
    tokens: float32x4_t,
    rows: &[float32x4_t; 2],
    row: usize,
) -> float32x4_t {
    // SAFETY: plain arithmetic.
    unsafe {
        let four = rows[row / 4];
        match row % 4 {
            0 => vmulq_laneq_f32::<0>(tokens, four),
            1 => vmulq_laneq_f32::<1>(tokens, four),
            2 => vmulq_laneq_f32::<2>(tokens, four),
            _ => vmulq_laneq_f32::<3>(tokens, four),
        }
    }
}

/// Returns [row][token] for eight resident rows. Both layouts are already
/// interleaved, so each register is one load.
///
/// A weight byte is `low + 16 * high` of two rows at the same column. Its
/// product with the activation, less that of `16 * high` alone, is the sum of
/// the low row. The high row keeps its factor of 16 until the conversion to
/// float, which divides by it exactly.
///
/// # Safety
/// The CPU must support NEON and I8MM.
#[target_feature(enable = "neon,i8mm")]
#[allow(clippy::needless_range_loop)] // The indices address several arrays.
pub(in crate::quant) unsafe fn q4_8x4(groups: &[Wide], x: &[TokenBlock]) -> [[f32; 4]; 8] {
    // SAFETY: every load covers 8 or 16 bytes of a fixed array: two adjacent
    // weight or minimum rows, one activation pair, the eight scales of a
    // group or four token scales.
    unsafe {
        let index = [
            vld1q_u8(PAIRS[0].as_ptr()),
            vld1q_u8(PAIRS[1].as_ptr()),
            vld1q_u8(PAIRS[2].as_ptr()),
            vld1q_u8(PAIRS[3].as_ptr()),
        ];
        let top = vdupq_n_u8(0xf0);
        let mut acc = [vdupq_n_f32(0.); 8];
        let mut offset = acc;
        for (group, a) in groups.iter().zip(x) {
            // [row pair][token pair] holds [r0t0, r0t1, r1t0, r1t1].
            let mut totals = [[vdupq_n_s32(0); 2]; 4];
            for g in 0..8 {
                // [row pair][token pair] of whole bytes and of high nibbles.
                let mut both = [[vdupq_n_s32(0); 2]; 2];
                let mut high = both;
                for chunk in 0..4 {
                    // Literal loads keep closures out of the inner loop.
                    let pair = &a.values[g][chunk];
                    let act = [vld1q_s8(pair[0].as_ptr()), vld1q_s8(pair[1].as_ptr())];
                    let rows = group.w[g][chunk].as_flattened();
                    for p in 0..2 {
                        let w = vld1q_u8(rows[16 * p..][..16].as_ptr());
                        let h = vandq_u8(w, top);
                        for t in 0..2 {
                            both[p][t] = usmmla(both[p][t], w, act[t]);
                            high[p][t] = usmmla(high[p][t], h, act[t]);
                        }
                    }
                }
                let scales = six(group, g);
                for p in 0..2 {
                    let first = vreinterpretq_s32_u8(vqtbl1q_u8(scales, index[p]));
                    let second = vreinterpretq_s32_u8(vqtbl1q_u8(scales, index[p + 2]));
                    for t in 0..2 {
                        let low = vsubq_s32(both[p][t], high[p][t]);
                        totals[p][t] = vmlaq_s32(totals[p][t], low, first);
                        totals[p + 2][t] = vmlaq_s32(totals[p + 2][t], high[p][t], second);
                    }
                }
            }
            let scale = vld1q_f32(a.scale.as_ptr());
            let d = halves(&group.d);
            for r in 0..8 {
                let [first, second] = totals[r / 2].map(|t| vreinterpretq_s64_s32(t));
                let total = vreinterpretq_s32_s64(if r % 2 == 0 {
                    vzip1q_s64(first, second)
                } else {
                    vzip2q_s64(first, second)
                });
                // At most 16 * 8 * 32 * 15 * 127 * 63, so it fits 31 bits.
                let total = if r < 4 {
                    vcvtq_f32_s32(total)
                } else {
                    vcvtq_n_f32_s32::<4>(total)
                };
                acc[r] = vfmaq_f32(acc[r], scaled(scale, &d, r), total);
            }
            // Mins come last so their registers do not overlap the sums. Each
            // is at most 63 and the eight groups of a row are adjacent.
            let low = [vld1q_s8(a.low[0].as_ptr()), vld1q_s8(a.low[1].as_ptr())];
            let high = [vld1q_s8(a.high[0].as_ptr()), vld1q_s8(a.high[1].as_ptr())];
            let mins = minimums(group);
            let dmin = halves(&group.dmin);
            for p in 0..4 {
                let m = vreinterpretq_s8_u8(mins[p]);
                let mut sums = [vdupq_n_s64(0); 2];
                for t in 0..2 {
                    let h = vshlq_n_s32::<7>(mmla(vdupq_n_s32(0), m, high[t]));
                    sums[t] = vreinterpretq_s64_s32(mmla(h, m, low[t]));
                }
                let rows = [vzip1q_s64(sums[0], sums[1]), vzip2q_s64(sums[0], sums[1])];
                for (i, row) in rows.into_iter().enumerate() {
                    let r = 2 * p + i;
                    offset[r] = vfmaq_f32(
                        offset[r],
                        scaled(scale, &dmin, r),
                        vcvtq_f32_s32(vreinterpretq_s32_s64(row)),
                    );
                }
            }
        }
        let mut out = [[0.; 4]; 8];
        for r in 0..8 {
            vst1q_f32(out[r].as_mut_ptr(), vsubq_f32(acc[r], offset[r]));
        }
        out
    }
}

/// Returns the scores of eight resident rows for one token. A USDOT lane sums
/// four columns, so two rows of a register give [r0, r0, r1, r1] lanes with
/// the eight activation bytes of the chunk repeated, and no column is wasted.
/// Low and high rows separate as in `q4_8x4`. The lane sums of a group are
/// added before the integer scale, which is exact, then the float steps are
/// those of `q4_8x4` and `PackedK::dot`.
///
/// # Safety
/// The CPU must support NEON and I8MM.
#[target_feature(enable = "neon,i8mm")]
#[allow(clippy::needless_range_loop)] // The indices address several arrays.
pub(in crate::quant) unsafe fn q4_8x1(groups: &[Wide], x: &[OneBlock]) -> [f32; 8] {
    const ROWS: [[u8; 16]; 2] = [lanes([0, 1, 2, 3]), lanes([4, 5, 6, 7])];
    // SAFETY: every load covers 16 bytes of a fixed array, or eight bytes at
    // 32 * group + 8 * chunk of the 256 activation values, or eight scales or
    // sums.
    unsafe {
        let index = [vld1q_u8(ROWS[0].as_ptr()), vld1q_u8(ROWS[1].as_ptr())];
        let top = vdupq_n_u8(0xf0);
        // LD1R fills both halves from eight bytes in one load. The blocks are
        // only four byte aligned.
        let eight =
            |at: *const i8| vreinterpretq_s8_s64(vdupq_n_s64(at.cast::<i64>().read_unaligned()));
        let mut acc = [vdupq_n_f32(0.); 2];
        let mut offset = acc;
        for (group, a) in groups.iter().zip(x) {
            // [rows 0..4, rows 4..8], the second times 16.
            let mut totals = [vdupq_n_s32(0); 2];
            for g in 0..8 {
                let mut both = [vdupq_n_s32(0); 2];
                let mut high = both;
                for chunk in 0..4 {
                    let act = eight(a.values.as_ptr().add(32 * g + 8 * chunk));
                    let rows = group.w[g][chunk].as_flattened();
                    for p in 0..2 {
                        let w = vld1q_u8(rows[16 * p..][..16].as_ptr());
                        both[p] = usdot(both[p], w, act);
                        high[p] = usdot(high[p], vandq_u8(w, top), act);
                    }
                }
                let high = vpaddq_s32(high[0], high[1]);
                let low = vsubq_s32(vpaddq_s32(both[0], both[1]), high);
                let scales = six(group, g);
                let scales = [
                    vreinterpretq_s32_u8(vqtbl1q_u8(scales, index[0])),
                    vreinterpretq_s32_u8(vqtbl1q_u8(scales, index[1])),
                ];
                totals[0] = vmlaq_s32(totals[0], low, scales[0]);
                totals[1] = vmlaq_s32(totals[1], high, scales[1]);
            }
            let totals = [vcvtq_f32_s32(totals[0]), vcvtq_n_f32_s32::<4>(totals[1])];
            let (low, high) = (eight(a.low.as_ptr()), eight(a.high.as_ptr()));
            let mins = minimums(group);
            let (d, dmin) = (halves(&group.d), halves(&group.dmin));
            for i in 0..2 {
                acc[i] = vfmaq_f32(acc[i], vmulq_n_f32(d[i], a.scale), totals[i]);
                let m = [mins[2 * i], mins[2 * i + 1]];
                let zero = vdupq_n_s32(0);
                let h = [
                    vshlq_n_s32::<7>(usdot(zero, m[0], high)),
                    vshlq_n_s32::<7>(usdot(zero, m[1], high)),
                ];
                let min = vpaddq_s32(usdot(h[0], m[0], low), usdot(h[1], m[1], low));
                let dmin = vmulq_n_f32(dmin[i], a.scale);
                offset[i] = vfmaq_f32(offset[i], dmin, vcvtq_f32_s32(min));
            }
        }
        let mut out = [0.; 8];
        for i in 0..2 {
            vst1q_f32(out.as_mut_ptr().add(4 * i), vsubq_f32(acc[i], offset[i]));
        }
        out
    }
}
