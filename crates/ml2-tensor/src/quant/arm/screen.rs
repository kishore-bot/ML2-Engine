//! Estimates of eight Q6_K rows from their top two bits with SDOT.
use super::super::screen::{Coarse, Probe};
use super::q6_repack::load;
use std::arch::aarch64::*;

/// Returns the estimates and the variances of `screen::reference`, to the bit.
///
/// # Safety
/// The CPU must support NEON and DOTPROD.
#[target_feature(enable = "neon,dotprod")]
#[allow(clippy::needless_range_loop)] // The indices address several arrays.
pub(in crate::quant) unsafe fn coarse_8x1(groups: &[Coarse], x: &[Probe]) -> [[f32; 8]; 2] {
    // SAFETY: every load covers 8 or 16 bytes inside a fixed array.
    unsafe {
        let masks = [vdupq_n_u8(3), vdupq_n_u8(12), vdupq_n_u8(48)];
        let mut score = [vdupq_n_f32(0.); 2];
        let mut spread = [vdupq_n_f32(0.); 2];
        for (w, a) in groups.iter().zip(x) {
            // [rows 0..4, rows 4..8]
            let mut totals = [vdupq_n_s32(0); 2];
            let mut offset = [vdupq_n_s32(0); 2];
            let mut squares = [vdupq_n_u32(0); 2];
            for tile in 0..2 {
                for half in 0..2 {
                    // [group][row pair]. The fields stay where they are in the
                    // byte, so a sum counts 1, 4, 16 or 16 times the field.
                    let mut dots = [[vdupq_n_s32(0); 4]; 4];
                    for pair in 0..4 {
                        for c in 0..2 {
                            let h = load(&w.qh[tile][2 * half + c], pair);
                            let q = [
                                vandq_u8(h, masks[0]),
                                vandq_u8(h, masks[1]),
                                vandq_u8(h, masks[2]),
                                // SDOT is signed, so the top field moves down.
                                vandq_u8(vshrq_n_u8::<2>(h), masks[2]),
                            ];
                            for g in 0..4 {
                                let chunk = 4 * (4 * tile + g) + 2 * half + c;
                                let act = vld1q_s8(a.act[chunk].as_ptr());
                                dots[g][pair] =
                                    vdotq_s32(dots[g][pair], vreinterpretq_s8_u8(q[g]), act);
                            }
                        }
                    }
                    for g in 0..4 {
                        let s = 2 * (4 * tile + g) + half;
                        let narrow = vld1_s8(w.scales[s].as_ptr());
                        // Times 16, 4, 1 and 1, so that every field counts 16.
                        let v = match g {
                            0 => vshll_n_s8::<4>(narrow),
                            1 => vshll_n_s8::<2>(narrow),
                            _ => vmovl_s8(narrow),
                        };
                        let rows = [
                            vpaddq_s32(dots[g][0], dots[g][1]),
                            vpaddq_s32(dots[g][2], dots[g][3]),
                        ];
                        totals[0] = vmlaq_s32(totals[0], rows[0], vmovl_s16(vget_low_s16(v)));
                        totals[1] = vmlaq_s32(totals[1], rows[1], vmovl_high_s16(v));
                        let scale = vmovl_s8(narrow);
                        offset[0] = vmlal_n_s16(offset[0], vget_low_s16(scale), a.halves[s]);
                        offset[1] = vmlal_high_n_s16(offset[1], scale, a.halves[s]);
                        let square = vreinterpretq_u16_s16(vmull_s8(narrow, narrow));
                        squares[0] = vmlal_n_u16(squares[0], vget_low_u16(square), a.energy[s]);
                        squares[1] = vmlal_high_n_u16(squares[1], square, a.energy[s]);
                    }
                }
            }
            for i in 0..2 {
                let d = vmulq_n_f32(vld1q_f32(w.d.as_ptr().add(4 * i)), a.scale);
                let total = vmlsq_n_s32(totals[i], offset[i], 24);
                score[i] = vfmaq_f32(score[i], vcvtq_f32_s32(total), d);
                spread[i] = vfmaq_f32(spread[i], vcvtq_f32_u32(squares[i]), vmulq_f32(d, d));
            }
        }
        let mut out = [[0.; 8]; 2];
        for (v, out) in [score, spread].into_iter().zip(&mut out) {
            vst1q_f32(out.as_mut_ptr(), v[0]);
            vst1q_f32(out.as_mut_ptr().add(4), v[1]);
        }
        out
    }
}
