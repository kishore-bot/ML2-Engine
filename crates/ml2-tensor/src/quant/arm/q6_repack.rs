//! Eight interleaved Q6_K rows by groups of four tokens with USMMLA, and by one
//! token with USDOT. Both reduce the integers of a block before its one rounding
//! step, so scores match `PackedK::dot` to the bit.
use super::super::q6_repack::{BatchBlock, OneBlock, Wide6};
use super::repack::{halves, scaled, usdot, usmmla};
use std::arch::aarch64::*;

/// Sixteen bytes of two adjacent rows of an eight-column chunk.
#[inline(always)]
pub(super) unsafe fn load(rows: &[[u8; 8]; 8], pair: usize) -> uint8x16_t {
    // SAFETY: pair < 4, so the 16 bytes at 16 * pair lie inside the 64.
    unsafe { vld1q_u8(rows.as_ptr().cast::<u8>().add(16 * pair)) }
}

/// Four times the six-bit values of one eight-column chunk of two rows for the
/// four groups of a 128-column tile. In the GGUF block the low nibbles of the
/// first file belong to group 0 and of the second to group 1, the high nibbles
/// to groups 2 and 3, and a byte of the high file has two bits per group. Times
/// four, a value is its nibble in bits 2..6 below its high bits, which shifts
/// with insertion form directly.
#[inline(always)]
pub(super) unsafe fn unpack(w: &Wide6, tile: usize, chunk: usize, pair: usize) -> [uint8x16_t; 4] {
    // SAFETY: loads stay inside the fixed arrays, see `load`.
    unsafe {
        let (top, even) = (vdupq_n_u8(0xc0), vdupq_n_u8(0xfc));
        let l0 = load(&w.ql[tile][chunk][0], pair);
        let l1 = load(&w.ql[tile][chunk][1], pair);
        let h = load(&w.qh[tile][chunk], pair);
        // The low nibble of l0, then the high bits of groups 0 and 1.
        let x = vsliq_n_u8::<4>(l0, h);
        [
            vshlq_n_u8::<2>(x),
            vbslq_u8(top, x, vshlq_n_u8::<2>(l1)),
            vandq_u8(vsriq_n_u8::<2>(vshlq_n_u8::<2>(h), l0), even),
            vandq_u8(vsriq_n_u8::<2>(h, l1), even),
        ]
    }
}

/// The scales of a sub-block, one 16-bit lane per row.
#[inline(always)]
pub(super) unsafe fn row_scales(scales: &[[i8; 8]; 16], s: usize) -> int16x8_t {
    // SAFETY: the load covers the eight scales.
    unsafe { vmovl_s8(vld1_s8(scales[s].as_ptr())) }
}

/// Returns [group][row][token] for eight resident rows and `N` token groups of
/// four tokens. One USMMLA takes eight columns of two rows and two tokens,
/// [r0t0, r0t1, r1t0, r1t1]. Every sum starts from the bias that centers the
/// weights. The unpacked weights of a row pair serve all groups, and only the
/// shortest of `groups` and `x` is read.
///
/// # Safety
/// The CPU must support NEON and I8MM.
#[target_feature(enable = "neon,i8mm")]
#[allow(clippy::needless_range_loop)] // The indices address several arrays.
pub(in crate::quant) unsafe fn q6_8xn<const N: usize>(
    groups: &[Wide6],
    x: [&[BatchBlock]; N],
) -> [[[f32; 4]; 8]; N] {
    // Indexing below is bounds-checked, so every block read is in range.
    let blocks = x.iter().fold(groups.len(), |n, x| n.min(x.len()));
    // SAFETY: every load covers 8 or 16 bytes of a fixed array, see the helpers.
    // The activation arrays are reached through the checked `cur` references.
    unsafe {
        // [group][row], one lane per token. One pass over the blocks uses each
        // cache line as it arrives.
        let mut acc = [[vdupq_n_f32(0.); 8]; N];
        for b in 0..blocks {
            let w = &groups[b];
            let cur: [&BatchBlock; N] = x.map(|x| &x[b]);
            let scale: [float32x4_t; N] = cur.map(|a| vld1q_f32(a.scale.as_ptr()));
            // [sub-block][half]: the scales of all rows, twice each.
            let mut scales = [[vdupq_n_s16(0); 2]; 16];
            for (s, lanes) in scales.iter_mut().enumerate() {
                let v = row_scales(&w.scales, s);
                *lanes = [vzip1q_s16(v, v), vzip2q_s16(v, v)];
            }
            let d = halves(&w.d);
            for pair in 0..4 {
                // [group][token pair]
                let mut sums = [[vdupq_n_s32(0); 2]; N];
                for tile in 0..2 {
                    for half in 0..2 {
                        // Unpacked once here, shared by every group.
                        let q = [
                            unpack(w, tile, 2 * half, pair),
                            unpack(w, tile, 2 * half + 1, pair),
                        ];
                        for g in 0..4 {
                            let sub = 2 * (4 * tile + g) + half;
                            let chunk = 4 * (4 * tile + g) + 2 * half;
                            let v = scales[sub][pair / 2];
                            let row_scale = if pair % 2 == 0 {
                                vmovl_s16(vget_low_s16(v))
                            } else {
                                vmovl_high_s16(v)
                            };
                            for (n, a) in cur.iter().enumerate() {
                                for tp in 0..2 {
                                    let dot = vld1q_s32(a.bias[sub][tp].as_ptr());
                                    let act = vld1q_s8(a.act[chunk][tp].as_ptr());
                                    let dot = usmmla(dot, q[0][g], act);
                                    let act = vld1q_s8(a.act[chunk + 1][tp].as_ptr());
                                    let dot = usmmla(dot, q[1][g], act);
                                    sums[n][tp] = vmlaq_s32(sums[n][tp], dot, row_scale);
                                }
                            }
                        }
                    }
                }
                for n in 0..N {
                    let [a, b] = sums[n].map(|v| vreinterpretq_s64_s32(v));
                    let rows = [vzip1q_s64(a, b), vzip2q_s64(a, b)];
                    for (i, row) in rows.into_iter().enumerate() {
                        // Four times the sum, divided exactly.
                        let total = vcvtq_n_f32_s32::<2>(vreinterpretq_s32_s64(row));
                        let r = 2 * pair + i;
                        acc[n][r] = vfmaq_f32(acc[n][r], total, scaled(scale[n], &d, r));
                    }
                }
            }
        }
        let mut out = [[[0.; 4]; 8]; N];
        for (acc, out) in acc.into_iter().zip(&mut out) {
            for (v, out) in acc.into_iter().zip(out) {
                vst1q_f32(out.as_mut_ptr(), v);
            }
        }
        out
    }
}

/// Returns the scores of eight resident rows for one token. The two rows of a
/// register give [r0, r0, r1, r1] lanes.
///
/// # Safety
/// The CPU must support NEON and I8MM.
#[target_feature(enable = "neon,i8mm")]
#[allow(clippy::needless_range_loop)] // The indices address several arrays.
pub(in crate::quant) unsafe fn q6_8x1(groups: &[Wide6], x: &[OneBlock]) -> [f32; 8] {
    // SAFETY: every load covers 8 or 16 bytes of a fixed array, see the helpers.
    unsafe {
        // One pass over the blocks, so every cache line of a block is used as
        // it streams in.
        let mut acc = [vdupq_n_f32(0.); 2];
        for (w, a) in groups.iter().zip(x) {
            // [rows 0..4, rows 4..8]
            let mut totals = [vdupq_n_s32(0); 2];
            for tile in 0..2 {
                for half in 0..2 {
                    // Process two row pairs at a time so live `dots` drops from
                    // 16 to 8 NEON registers, eliminating the 13q/15q stack spills
                    // LLVM emitted when all 4 pairs were live at once.
                    for pair_half in 0..2 {
                        // [group][pair within half]
                        let mut dots = [[vdupq_n_s32(0); 2]; 4];
                        for p in 0..2 {
                            let pair = 2 * pair_half + p;
                            let q = [
                                unpack(w, tile, 2 * half, pair),
                                unpack(w, tile, 2 * half + 1, pair),
                            ];
                            for g in 0..4 {
                                let group = 4 * tile + g;
                                let chunk = 4 * group + 2 * half;
                                let dot = vld1q_s32(a.bias[2 * group + half].as_ptr());
                                let dot = usdot(dot, q[0][g], vld1q_s8(a.act[chunk].as_ptr()));
                                let dot = usdot(dot, q[1][g], vld1q_s8(a.act[chunk + 1].as_ptr()));
                                dots[g][p] = dot;
                            }
                        }
                        for g in 0..4 {
                            let v = row_scales(&w.scales, 2 * (4 * tile + g) + half);
                            let rows = vpaddq_s32(dots[g][0], dots[g][1]);
                            let sc = if pair_half == 0 {
                                vmovl_s16(vget_low_s16(v))
                            } else {
                                vmovl_high_s16(v)
                            };
                            totals[pair_half] = vmlaq_s32(totals[pair_half], rows, sc);
                        }
                    }
                }
            }
            let d = halves(&w.d);
            for i in 0..2 {
                let total = vcvtq_n_f32_s32::<2>(totals[i]);
                acc[i] = vfmaq_f32(acc[i], total, vmulq_n_f32(d[i], a.scale));
            }
        }
        let mut out = [0.; 8];
        vst1q_f32(out.as_mut_ptr(), acc[0]);
        vst1q_f32(out.as_mut_ptr().add(4), acc[1]);
        out
    }
}
