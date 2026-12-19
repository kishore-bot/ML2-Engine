//! Activation quantization of one 256-value block.
use super::super::packed::Block;
use std::arch::aarch64::*;

/// Fills `out` with the values, scale and sums of `PackedK::quantize_block`,
/// to the bit. False when an input or the scale is not finite.
///
/// # Safety
/// The CPU must support NEON.
#[target_feature(enable = "neon")]
pub(in crate::quant) unsafe fn quantize(x: &[f32; 256], out: &mut Block) -> bool {
    // SAFETY: the loads cover 16 floats at 16 * i of 256, the stores 16 bytes
    // at the same index, eight halves at 8 * i of 16 and four sums at 4 * i
    // of eight.
    unsafe {
        let at = |i: usize| vld1q_f32(x.as_ptr().add(4 * i));
        let mut top = [vdupq_n_f32(0.); 2];
        let mut low = top;
        for i in 0..32 {
            for j in 0..2 {
                // FMAX and FMIN return NaN for a NaN operand, so none is lost.
                let v = at(2 * i + j);
                top[j] = vmaxq_f32(top[j], v);
                low[j] = vminq_f32(low[j], v);
            }
        }
        let top = vmaxvq_f32(vmaxq_f32(top[0], top[1]));
        let low = vminvq_f32(vminq_f32(low[0], low[1]));
        if !top.is_finite() || !low.is_finite() {
            return false;
        }
        let inv = if top == 0. && low == 0. {
            0.
        } else if top == -low {
            // The first value of the largest magnitude gives the sign.
            let first = x.iter().find(|v| v.abs() == top).copied();
            -127. / first.unwrap_or(top)
        } else {
            -127. / if top > -low { top } else { low }
        };
        if !inv.is_finite() {
            return false;
        }
        for i in 0..16 {
            // Round ties to even, then saturate, as the scalar casts do.
            let v = |j: usize| vcvtnq_s32_f32(vmulq_n_f32(at(4 * i + j), inv));
            let low = vcombine_s16(vqmovn_s32(v(0)), vqmovn_s32(v(1)));
            let high = vcombine_s16(vqmovn_s32(v(2)), vqmovn_s32(v(3)));
            let bytes = vcombine_s8(vqmovn_s16(low), vqmovn_s16(high));
            vst1q_s8(out.values.as_mut_ptr().add(16 * i), bytes);
            out.halves[i] = vaddlvq_s8(bytes);
        }
        let halves = [
            vld1q_s16(out.halves.as_ptr()),
            vld1q_s16(out.halves.as_ptr().add(8)),
        ];
        vst1q_s32(out.sums.as_mut_ptr(), vpaddlq_s16(halves[0]));
        vst1q_s32(out.sums.as_mut_ptr().add(4), vpaddlq_s16(halves[1]));
        out.scale = if inv == 0. { 0. } else { inv.recip() };
        true
    }
}
