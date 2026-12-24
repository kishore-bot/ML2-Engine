//! Estimates of eight Q6_K or Q8_0 rows from their top four bits with SDOT.
use super::super::packed::Block;
use super::super::screen::Coarse;
use super::super::screen8::{Block8, Coarse8};
use super::repack::halves;
use std::arch::aarch64::*;

/// Returns the estimates of `screen::reference`, to the bit.
///
/// # Safety
/// The CPU must support NEON and DOTPROD.
#[target_feature(enable = "neon,dotprod")]
pub(in crate::quant) unsafe fn coarse_8x1(groups: &[Coarse], x: &[Block]) -> [f32; 8] {
    // SAFETY: every load covers 8 or 16 bytes inside a fixed array.
    unsafe {
        let mask = vdupq_n_u8(15);
        let mut score = [vdupq_n_f32(0.); 2];
        for (w, a) in groups.iter().zip(x) {
            // [rows 0..4, rows 4..8]
            let mut totals = [vdupq_n_s32(0); 2];
            let mut offset = [vdupq_n_s32(0); 2];
            for (g, quads) in w.top.iter().enumerate() {
                let act = [
                    vld1q_s8(a.values.as_ptr().add(32 * g)),
                    vld1q_s8(a.values.as_ptr().add(32 * g + 16)),
                ];
                // [sub-block of the pair][four rows]
                let mut dots = [[vdupq_n_s32(0); 2]; 2];
                macro_rules! columns {
                    ($($quad:literal)*) => {$(
                        for r in 0..2 {
                            let v = vld1q_u8(quads[$quad][r].as_ptr());
                            let low = vreinterpretq_s8_u8(vandq_u8(v, mask));
                            let high = vreinterpretq_s8_u8(vshrq_n_u8::<4>(v));
                            dots[0][r] = vdotq_laneq_s32::<$quad>(dots[0][r], low, act[0]);
                            dots[1][r] = vdotq_laneq_s32::<$quad>(dots[1][r], high, act[1]);
                        }
                    )*};
                }
                columns!(0 1 2 3);
                for (half, dots) in dots.into_iter().enumerate() {
                    let s = 2 * g + half;
                    // At most 16 * 15 * 128, so the sums fit 16 bits.
                    let rows = vuzp1q_s16(
                        vreinterpretq_s16_s32(dots[0]),
                        vreinterpretq_s16_s32(dots[1]),
                    );
                    let scale = vmovl_s8(vld1_s8(w.scales[s].as_ptr()));
                    totals[0] = vmlal_s16(totals[0], vget_low_s16(rows), vget_low_s16(scale));
                    totals[1] = vmlal_high_s16(totals[1], rows, scale);
                    offset[0] = vmlal_n_s16(offset[0], vget_low_s16(scale), a.halves[s]);
                    offset[1] = vmlal_high_n_s16(offset[1], scale, a.halves[s]);
                }
            }
            for i in 0..2 {
                let d = vmulq_n_f32(vld1q_f32(w.d.as_ptr().add(4 * i)), a.scale * 0.5);
                let total = vmlsq_n_s32(vshlq_n_s32::<3>(totals[i]), offset[i], 61);
                score[i] = vfmaq_f32(score[i], vcvtq_f32_s32(total), d);
            }
        }
        let mut out = [0.; 8];
        vst1q_f32(out.as_mut_ptr(), score[0]);
        vst1q_f32(out.as_mut_ptr().add(4), score[1]);
        out
    }
}

/// Returns the estimates of `screen8::reference`, to the bit.
///
/// # Safety
/// The CPU must support NEON and DOTPROD.
#[target_feature(enable = "neon,dotprod")]
pub(in crate::quant) unsafe fn coarse8_8x1(groups: &[Coarse8], x: &[Block8]) -> [f32; 8] {
    // SAFETY: every load covers 16 bytes inside a fixed array.
    unsafe {
        let mask = vdupq_n_s8(-16);
        let mut score = [vdupq_n_f32(0.); 2];
        for (w, a) in groups.iter().zip(x) {
            let act = [
                vld1q_s8(a.values.as_ptr()),
                vld1q_s8(a.values.as_ptr().add(16)),
            ];
            // [rows 0..4, rows 4..8], sixteen times the sums of the top bits.
            let mut dots = [vdupq_n_s32(0); 2];
            macro_rules! columns {
                ($($quad:literal)*) => {$(
                    for r in 0..2 {
                        let v = vreinterpretq_s8_u8(vld1q_u8(w.top[$quad][r].as_ptr()));
                        let (low, high) = (vshlq_n_s8::<4>(v), vandq_s8(v, mask));
                        dots[r] = vdotq_laneq_s32::<$quad>(dots[r], low, act[0]);
                        dots[r] = vdotq_laneq_s32::<$quad>(dots[r], high, act[1]);
                    }
                )*};
            }
            columns!(0 1 2 3);
            let d = halves(&w.d);
            for i in 0..2 {
                let total = vaddq_s32(vshlq_n_s32::<1>(dots[i]), vdupq_n_s32(a.offset));
                score[i] = vfmaq_f32(score[i], vcvtq_f32_s32(total), vmulq_n_f32(d[i], a.half));
            }
        }
        let mut out = [0.; 8];
        vst1q_f32(out.as_mut_ptr(), score[0]);
        vst1q_f32(out.as_mut_ptr().add(4), score[1]);
        out
    }
}
