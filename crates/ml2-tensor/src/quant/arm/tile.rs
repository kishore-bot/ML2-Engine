//! ARM output tiles work directly on pairs of GGUF rows. Interleave
//! in registers so a model does not need a second resident weight copy.
use super::super::{packed::finish, scale_min};
use super::{
    Block, DOT, NEON, NO_PF, Prefetch, affine_add, min_dot, prefetch, prefetch_lines, scale_min_all,
};
use crate::cpu::{decode_half_hw, decode_half_pair_hw};
use std::arch::{aarch64::*, asm};

/// Interleave two sixteen-byte vectors as two pairs of eight-byte rows.
#[inline(always)]
unsafe fn pair(a: int8x16_t, b: int8x16_t) -> [int8x16_t; 2] {
    unsafe {
        let a = vreinterpretq_s64_s8(a);
        let b = vreinterpretq_s64_s8(b);
        [vzip1q_s64(a, b), vzip2q_s64(a, b)].map(|v| vreinterpretq_s8_s64(v))
    }
}

#[inline(always)]
pub(super) unsafe fn mmla(mut z: int32x4_t, w: int8x16_t, a: int8x16_t) -> int32x4_t {
    // SAFETY: caller checks I8MM. Both nibbles and signed Q8 values fit i8.
    unsafe {
        asm!("smmla {z:v}.4s, {w:v}.16b, {a:v}.16b",
             z=inout(vreg) z, w=in(vreg) w, a=in(vreg) a, options(nomem,nostack,pure));
    }
    z
}

// Avoid out-of-line array::map closures in the Android ARM64 inner loop.
// SAFETY: caller supplies at least 16 readable bytes at start in both rows.
#[inline(always)]
unsafe fn load_pair(b: [&[u8; 144]; 2], start: usize) -> [int8x16_t; 2] {
    unsafe {
        pair(
            vld1q_s8(b[0].as_ptr().add(start).cast()),
            vld1q_s8(b[1].as_ptr().add(start).cast()),
        )
    }
}

#[inline(always)]
unsafe fn nibbles(v: int8x16_t, half: usize) -> int8x16_t {
    unsafe {
        if half == 0 {
            vandq_s8(v, vdupq_n_s8(15))
        } else {
            vreinterpretq_s8_u8(vshrq_n_u8::<4>(vreinterpretq_u8_s8(v)))
        }
    }
}

/// Two rows by four tokens. Each SMMLA contributes eight columns of
/// one quantization group, in [r0t0,r0t1,r1t0,r1t1] order. Keep each
/// group's scale separate until the 32-column partial sums are complete.
#[target_feature(enable = "neon,i8mm")]
pub(in crate::quant) unsafe fn q4_gemm(rows: [&[[u8; 144]]; 2], x: [&[Block]; 4]) -> [[f32; 4]; 2] {
    let mut acc = [vdupq_n_f32(0.); 2];
    let mut offset = acc;
    for i in 0..rows[0].len() {
        let b = rows.map(|r| &r[i]);
        let a = x.map(|t| &t[i]);
        let mut totals = [vdupq_n_s32(0); 2];
        let mut mins = totals;
        // SAFETY: each row has four planes of 32 bytes at offset 16.
        // Groups cover exactly 8 * 32 activation values within each Block.
        unsafe {
            for plane in 0..4 {
                let start = 16 + plane * 32;
                let planes = [load_pair(b, start), load_pair(b, start + 16)];
                for half in 0..2 {
                    let g = plane * 2 + half;
                    let [(s0, m0), (s1, m1)] = b.map(|v| scale_min(&v[4..16], g));
                    let scales = vcombine_s32(vdup_n_s32(s0.into()), vdup_n_s32(s1.into()));
                    let min = vcombine_s32(vdup_n_s32(m0.into()), vdup_n_s32(m1.into()));
                    let [[a0, a1], [b0, b1]] = planes;
                    let w = [
                        [nibbles(a0, half), nibbles(a1, half)],
                        [nibbles(b0, half), nibbles(b1, half)],
                    ];
                    for t in 0..2 {
                        let left = a[2 * t];
                        let right = a[2 * t + 1];
                        let mut sum = vdupq_n_s32(0);
                        for (h, wh) in w.iter().enumerate() {
                            let j = 32 * g + 16 * h;
                            let [lo, hi] = pair(
                                vld1q_s8(left.values.as_ptr().add(j)),
                                vld1q_s8(right.values.as_ptr().add(j)),
                            );
                            sum = mmla(sum, wh[0], lo);
                            sum = mmla(sum, wh[1], hi);
                        }
                        totals[t] = vmlaq_s32(totals[t], sum, scales);
                        let sums = vset_lane_s32::<1>(right.sums[g], vdup_n_s32(left.sums[g]));
                        mins[t] = vmlaq_s32(mins[t], vcombine_s32(sums, sums), min);
                    }
                }
            }
            let scales = a.map(|v| v.scale);
            let scale = vld1q_f32(scales.as_ptr());
            let unpack = |v: [int32x4_t; 2]| {
                [
                    vcombine_s32(vget_low_s32(v[0]), vget_low_s32(v[1])),
                    vcombine_s32(vget_high_s32(v[0]), vget_high_s32(v[1])),
                ]
            };
            let totals = unpack(totals);
            let mins = unpack(mins);
            for r in 0..2 {
                let (d, m) = decode_half_pair_hw(&b[r][..4]);
                acc[r] = vfmaq_f32(acc[r], vmulq_n_f32(scale, d), vcvtq_f32_s32(totals[r]));
                offset[r] = vfmaq_f32(offset[r], vmulq_n_f32(scale, m), vcvtq_f32_s32(mins[r]));
            }
        }
    }
    std::array::from_fn(|r| {
        let mut out = [0.; 4];
        // SAFETY: four f32 lanes fit exactly.
        unsafe { vst1q_f32(out.as_mut_ptr(), vsubq_f32(acc[r], offset[r])) };
        out
    })
}

/// Two output rows share one activation load. Keep the block FMA order.
#[target_feature(enable = "neon,dotprod")]
pub(in crate::quant) unsafe fn q4_decode(rows: [&[[u8; 144]]; 2], x: &[Block]) -> [f32; 2] {
    let mut acc = [0f32; 2];
    let mut offset = acc;
    for (i, a) in x.iter().enumerate() {
        let b = rows.map(|r| &r[i]);
        let mut totals = [vdupq_n_s32(0); 2];
        let packed = b.map(|v| scale_min_all(&v[4..16]));
        // SAFETY: four 32-byte planes share eight 32-byte activation groups.
        unsafe {
            for plane in 0..4 {
                let start = 16 + plane * 32;
                let w = [
                    [
                        vld1q_u8(b[0].as_ptr().add(start)),
                        vld1q_u8(b[0].as_ptr().add(start + 16)),
                    ],
                    [
                        vld1q_u8(b[1].as_ptr().add(start)),
                        vld1q_u8(b[1].as_ptr().add(start + 16)),
                    ],
                ];
                for half in 0..2 {
                    let g = plane * 2 + half;
                    let act = [0, 16].map(|h| vld1q_s8(a.values.as_ptr().add(32 * g + h)));
                    for r in 0..2 {
                        let scale = (packed[r].0 >> (8 * g)) as u8;
                        let q = w[r].map(|v| {
                            if half == 0 {
                                vandq_u8(v, vdupq_n_u8(15))
                            } else {
                                vshrq_n_u8::<4>(v)
                            }
                        });
                        let lo = affine_add::<DOT>(vdupq_n_s32(0), q[0], act[0]);
                        let sum = affine_add::<DOT>(lo, q[1], act[1]);
                        totals[r] = vmlaq_n_s32(totals[r], sum, scale.into());
                    }
                }
            }
        }
        for r in 0..2 {
            let (d, m) = decode_half_pair_hw(&b[r][..4]);
            // SAFETY: sums holds eight integers.
            let min = unsafe { min_dot(packed[r].1, &a.sums) };
            acc[r] = (d * a.scale).mul_add(vaddvq_s32(totals[r]) as f32, acc[r]);
            offset[r] = (m * a.scale).mul_add(min as f32, offset[r]);
        }
    }
    [acc[0] - offset[0], acc[1] - offset[1]]
}

/// Extract one 16-value Q6_K sub-block. The allocation is 128 low bytes,
/// 64 high bytes, 16 sub-block scales and one two-byte superblock scale.
#[inline(always)]
unsafe fn q6_values(w: &[u8; 210], group: usize, half: usize) -> uint8x16_t {
    // SAFETY: group < 8 and half < 2 limit the starting offsets to
    // 112 and 176 respectively.
    unsafe {
        let g = group % 4;
        let tile = group / 4;
        let lo = vld1q_u8(w.as_ptr().add(tile * 64 + 32 * (g % 2) + half * 16));
        let hi = vld1q_u8(w.as_ptr().add(128 + tile * 32 + half * 16));
        let low = if g < 2 {
            vandq_u8(lo, vdupq_n_u8(15))
        } else {
            vshrq_n_u8::<4>(lo)
        };
        let high = vandq_u8(vshlq_u8(hi, vdupq_n_s8(4 - 2 * g as i8)), vdupq_n_u8(48));
        vorrq_u8(low, high)
    }
}

#[inline(always)]
unsafe fn centered(lanes: int32x4_t, scales: int16x8_t, token: &Block, half: usize) -> int32x4_t {
    // SAFETY: halves holds 16 signed activation sums, half is 0 or 1.
    unsafe {
        let h = vld1q_s16(token.halves.as_ptr().add(half * 8));
        let pairs = vpaddq_s32(
            vmull_s16(vget_low_s16(scales), vget_low_s16(h)),
            vmull_high_s16(scales, h),
        );
        vmlsq_n_s32(lanes, pairs, 32)
    }
}

/// Two Q6_K rows by four tokens. SMMLA normally merges adjacent
/// four-product lanes BEFORE scaling to FP32. Keep the lanes separate by
/// masking the two halves of each weight octet, sharing masks across
/// both activation pairs. Accumulate over all groups before transposing.
/// This is an opt-in experiment because masking adds work.
#[target_feature(enable = "neon,i8mm")]
pub(in crate::quant) unsafe fn q6_gemm(rows: [&[[u8; 210]]; 2], x: [&[Block]; 4]) -> [[f32; 4]; 2] {
    let mut acc = [[[vdupq_n_f32(0.); 2]; 4]; 2];
    // SAFETY: every call checks the complete block counts and I8MM support.
    // Every sub-block contains 16 bytes. The largest i32 lane magnitude
    // including centering is bounded by 32*(63+32)*128*128.
    unsafe {
        let mask = vreinterpretq_s8_u64(vdupq_n_u64(0xffff_ffff));
        for i in 0..rows[0].len() {
            let b = rows.map(|row| &row[i]);
            let tokens = x.map(|v| &v[i]);
            for half in 0..2 {
                let mut sums = [[vdupq_n_s32(0); 4]; 2];
                for group in 0..8 {
                    let q0 = vreinterpretq_s8_u8(q6_values(b[0], group, half));
                    let q1 = vreinterpretq_s8_u8(q6_values(b[1], group, half));
                    let scale =
                        |r: usize| vdup_n_s32(i32::from(b[r][192 + group * 2 + half] as i8));
                    let scales = vcombine_s32(scale(0), scale(1));
                    let w = pair(q0, q1).map(|q| [vandq_s8(q, mask), vbicq_s8(q, mask)]);
                    let load =
                        |t: usize| vld1q_s8(tokens[t].values.as_ptr().add(group * 32 + half * 16));
                    for (p, lanes) in sums.iter_mut().enumerate() {
                        let acts = pair(load(2 * p), load(2 * p + 1));
                        for k in 0..4 {
                            let dot = mmla(vdupq_n_s32(0), w[k / 2][k % 2], acts[k / 2]);
                            lanes[k] = vmlaq_s32(lanes[k], dot, scales);
                        }
                    }
                }
                // [four adjacent channels][r0t0,r0t1,r1t0,r1t1]
                // becomes [row][token][four adjacent channels].
                for (p, [a, b0, c, d]) in sums.into_iter().enumerate() {
                    let ab = [vtrn1q_s32(a, b0), vtrn2q_s32(a, b0)];
                    let cd = [vtrn1q_s32(c, d), vtrn2q_s32(c, d)];
                    for r in 0..2 {
                        let scales = vld1q_s8(b[r].as_ptr().add(192).cast());
                        let wide = if half == 0 {
                            vmovl_s8(vget_low_s8(scales))
                        } else {
                            vmovl_high_s8(scales)
                        };
                        let weight = decode_half_hw(&b[r][208..]);
                        for t in 0..2 {
                            let select = |v| {
                                if r == 0 {
                                    vget_low_s32(v)
                                } else {
                                    vget_high_s32(v)
                                }
                            };
                            let lanes = vcombine_s32(select(ab[t]), select(cd[t]));
                            let j = 2 * p + t;
                            let sum = centered(lanes, wide, tokens[j], half);
                            acc[r][j][half] = vfmaq_n_f32(
                                acc[r][j][half],
                                vcvtq_f32_s32(sum),
                                weight * tokens[j].scale,
                            );
                        }
                    }
                }
            }
        }
        acc.map(|row| {
            row.map(|[lo, hi]| {
                let mut lanes = [0.; 8];
                vst1q_f32(lanes.as_mut_ptr(), lo);
                vst1q_f32(lanes.as_mut_ptr().add(4), hi);
                finish(lanes, 0.)
            })
        })
    }
}

/// Both 16-value halves of one 32-value Q6_K group for every row and token.
#[inline(always)]
unsafe fn q6_group<const MODE: u8, const R: usize, const N: usize, const G: usize>(
    b: &[&[u8; 210]; R],
    tokens: &[&Block; N],
    sums: &mut [[[int32x4_t; 2]; N]; R],
) {
    // SAFETY: G < 8, so activations at G * 32 + 16 * half stay inside the
    // 256 values and the scale bytes at 192 + 2 * G + half inside the block.
    unsafe {
        for half in 0..2 {
            let a = tokens.map(|t| vld1q_s8(t.values.as_ptr().add(G * 32 + half * 16)));
            for (r, w) in b.iter().enumerate() {
                let q = q6_values(w, G, half);
                let scale = i32::from(w[192 + 2 * G + half] as i8);
                for (lanes, &act) in sums[r].iter_mut().zip(a.iter()) {
                    let dot = affine_add::<MODE>(vdupq_n_s32(0), q, act);
                    lanes[half] = vmlaq_n_s32(lanes[half], dot, scale);
                }
            }
        }
    }
}

/// Dot-product fallback preserves eight independent accumulators.
#[inline(always)]
unsafe fn q6<const MODE: u8, const R: usize, const N: usize, const PF: bool>(
    rows: [&[[u8; 210]]; R],
    x: [&[Block]; N],
    pf: Prefetch,
) -> [[f32; N]; R] {
    unsafe {
        let baseline = super::arm_reference();
        let mut acc = [[[vdupq_n_f32(0.); 2]; N]; R];
        for i in 0..x[0].len() {
            let b = rows.map(|r| &r[i]);
            if PF {
                for w in &b {
                    prefetch_lines(w.as_ptr(), 210, pf);
                }
            }
            let tokens = x.map(|t| &t[i]);
            let mut sums = [[[vdupq_n_s32(0); 2]; N]; R];
            // SAFETY: 128 low bytes, 64 high bytes, 16 signed scale bytes,
            // then 2 FP16 scale bytes. Activations occupy 16 * 16 bytes.
            // Groups are unrolled so every offset, shift and scale index is a
            // compile-time constant.
            q6_group::<MODE, R, N, 0>(&b, &tokens, &mut sums);
            q6_group::<MODE, R, N, 1>(&b, &tokens, &mut sums);
            q6_group::<MODE, R, N, 2>(&b, &tokens, &mut sums);
            q6_group::<MODE, R, N, 3>(&b, &tokens, &mut sums);
            q6_group::<MODE, R, N, 4>(&b, &tokens, &mut sums);
            q6_group::<MODE, R, N, 5>(&b, &tokens, &mut sums);
            q6_group::<MODE, R, N, 6>(&b, &tokens, &mut sums);
            q6_group::<MODE, R, N, 7>(&b, &tokens, &mut sums);
            for (r, w) in b.iter().enumerate() {
                let d = decode_half_hw(&w[208..]);
                let scales = vld1q_s8(w.as_ptr().add(192).cast());
                let wide = [vmovl_s8(vget_low_s8(scales)), vmovl_high_s8(scales)];
                for ((acc, lanes), token) in acc[r].iter_mut().zip(sums[r]).zip(tokens) {
                    let mut total = 0i32;
                    for half in 0..2 {
                        // Subtract the signed zero point in the same lanes as
                        // the scalar reduction, using precomputed half sums.
                        let sum = centered(lanes[half], wide[half], token, half);
                        if baseline {
                            total += vaddvq_s32(sum);
                        } else {
                            acc[half] = vfmaq_n_f32(acc[half], vcvtq_f32_s32(sum), d * token.scale);
                        }
                    }
                    if baseline {
                        // All 256 signed products, including centering, fit
                        // i32. Round once per block into a single FP32 lane.
                        let next =
                            (d * token.scale).mul_add(total as f32, vgetq_lane_f32::<0>(acc[0]));
                        acc[0] = vsetq_lane_f32::<0>(next, acc[0]);
                    }
                }
            }
        }
        acc.map(|values| {
            values.map(|[low, high]| {
                let mut lanes = [0.; 8];
                vst1q_f32(lanes.as_mut_ptr(), low);
                vst1q_f32(lanes.as_mut_ptr().add(4), high);
                finish(lanes, 0.)
            })
        })
    }
}

#[target_feature(enable = "neon,dotprod")]
pub(in crate::quant) unsafe fn q6_dot<const R: usize, const N: usize>(
    rows: [&[[u8; 210]]; R],
    x: [&[Block]; N],
) -> [[f32; N]; R] {
    unsafe {
        match prefetch() {
            // Prefetch applies to the single-token decode path only.
            Some(pf) if N == 1 => q6::<DOT, R, N, true>(rows, x, pf),
            _ => q6::<DOT, R, N, false>(rows, x, NO_PF),
        }
    }
}

#[target_feature(enable = "neon")]
pub(in crate::quant) unsafe fn q6_neon<const R: usize>(
    rows: [&[[u8; 210]]; R],
    x: &[Block],
) -> [[f32; 1]; R] {
    unsafe { q6::<NEON, R, 1, false>(rows, [x], NO_PF) }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn q6_prefetch_is_bit_identical() {
        if !crate::arm_isa::capabilities().neon {
            return;
        }
        let blocks: [Block; 3] = std::array::from_fn(|k| {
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
        let weights: [[u8; 210]; 3] = std::array::from_fn(|k| {
            let mut b = std::array::from_fn(|i| (i * 37 + k * 17) as u8);
            b[208..].copy_from_slice(&[0x9d, 0x2a]);
            b
        });
        // SAFETY: NEON is checked above.
        unsafe {
            let expected = q6::<NEON, 1, 1, false>([&weights], [&blocks], NO_PF)[0][0];
            for (bytes, level) in [(512, 1), (512, 2), (64, 2), (1 << 20, 2)] {
                let pf = Prefetch { bytes, level };
                let got = q6::<NEON, 1, 1, true>([&weights], [&blocks], pf)[0][0];
                assert_eq!(got.to_bits(), expected.to_bits());
            }
        }
    }
}
