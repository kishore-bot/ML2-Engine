//! NEON kernels for Q8_0 activation packing of one 32-value block. They
//! return the same values as the scalar kernels in `q8.rs`, to the bit.
use std::arch::aarch64::*;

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
