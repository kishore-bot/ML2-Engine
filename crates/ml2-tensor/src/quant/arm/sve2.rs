//! Runtime-gated wide-SVE2 (`VL > 16` bytes) `Q8_0` dot-product kernels.
//!
//! Safety-gated behind `ML2_ARM_EXPERIMENTAL=1` until validated on wide-SVE2
//! silicon or QEMU. 128-bit SVE2 offers no extra MAC width over NEON+I8MM.
use crate::cpu::decode_half;

/// True only when `ML2_ARM_EXPERIMENTAL=1`, hardware advertises SVE2, and
/// the SVE vector length exceeds 16 bytes (128 bits).
#[inline]
#[cfg_attr(not(test), allow(dead_code))]
pub(crate) fn available() -> bool {
    crate::arm_isa::capabilities().wide_sve2_usable()
}

/// Exact portable `i32` dot product over two equal-length `i8` slices.
#[cfg_attr(not(test), allow(dead_code))]
pub(crate) fn dot_i8_reference(w: &[i8], a: &[i8]) -> i32 {
    assert_eq!(w.len(), a.len());
    w.iter()
        .zip(a.iter())
        .map(|(&wv, &av)| i32::from(wv) * i32::from(av))
        .sum()
}

/// Wide-SVE2 predicated `sdot` dot product over `len` signed bytes.
///
/// Inactive tail lanes loaded by `ld1b .../z` are zeroed, so non-multiple-of-4
/// lengths contribute zero padding terms.
///
/// # Safety
/// Caller must ensure SVE2 is supported on the current CPU and that `w` and
/// `a` are valid for reading `len` bytes.
#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "sve2")]
#[cfg_attr(not(test), allow(dead_code))]
pub(crate) unsafe fn dot_i8_sve2(w: *const i8, a: *const i8, len: usize) -> i32 {
    let sum: i64;
    // SAFETY: Caller guarantees SVE2 support and valid reads of `len` bytes.
    unsafe {
        std::arch::asm!(
            "ptrue p0.s",
            "mov z0.s, #0",
            "2:",
            "whilelt p1.b, {idx}, {len}",
            "b.none 3f",
            "ld1b {{z1.b}}, p1/z, [{w}, {idx}]",
            "ld1b {{z2.b}}, p1/z, [{a}, {idx}]",
            "sdot z0.s, z1.b, z2.b",
            "incb {idx}",
            "b 2b",
            "3:",
            "saddv d0, p0, z0.s",
            "fmov {sum}, d0",
            w = in(reg) w,
            a = in(reg) a,
            len = in(reg) len,
            idx = inout(reg) 0usize => _,
            sum = out(reg) sum,
            out("p0") _,
            out("p1") _,
            out("z0") _,
            out("z1") _,
            out("z2") _,
            options(readonly, nostack),
        );
    }
    sum as i32
}

/// Portable `Q8_0` row dot product matching the per-block FMA order of `q8.rs`.
#[cfg_attr(not(test), allow(dead_code))]
pub(crate) fn q8_0_dot_reference(w: &[[u8; 34]], act_q: &[[i8; 32]], act_scale: &[f32]) -> f32 {
    assert_eq!(w.len(), act_q.len());
    assert_eq!(w.len(), act_scale.len());
    let mut total = 0.0_f32;
    for ((block, aq), &asc) in w.iter().zip(act_q.iter()).zip(act_scale.iter()) {
        let wsc = decode_half([block[0], block[1]]);
        let mut wq = [0_i8; 32];
        for (dst, &src) in wq.iter_mut().zip(block[2..].iter()) {
            *dst = src as i8;
        }
        let acc = dot_i8_reference(&wq, aq);
        total = (acc as f32).mul_add(wsc * asc, total);
    }
    total
}

/// Runtime-gated wide-SVE2 `Q8_0` row dot product with portable fallback.
#[cfg_attr(not(test), allow(dead_code))]
pub(crate) fn q8_0_dot(w: &[[u8; 34]], act_q: &[[i8; 32]], act_scale: &[f32]) -> f32 {
    #[cfg(target_arch = "aarch64")]
    if available() {
        assert_eq!(w.len(), act_q.len());
        assert_eq!(w.len(), act_scale.len());
        let mut total = 0.0_f32;
        for ((block, aq), &asc) in w.iter().zip(act_q.iter()).zip(act_scale.iter()) {
            let wsc = decode_half([block[0], block[1]]);
            // SAFETY: `available()` guarantees SVE2 support; `block[2..]` and
            // `aq` each hold 32 initialized bytes (`i8` and `u8` share layout).
            let acc = unsafe { dot_i8_sve2(block[2..].as_ptr().cast(), aq.as_ptr(), 32) };
            total = (acc as f32).mul_add(wsc * asc, total);
        }
        return total;
    }
    q8_0_dot_reference(w, act_q, act_scale)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn dot_i8_reference_handles_edges_and_extremes() {
        assert_eq!(dot_i8_reference(&[], &[]), 0);
        assert_eq!(dot_i8_reference(&[3], &[-7]), -21);
        assert_eq!(dot_i8_reference(&[1, -2, 3], &[4, 5, -6]), -24);
        assert_eq!(dot_i8_reference(&[-128; 32], &[-128; 32]), 32 * 128 * 128);
        assert_eq!(dot_i8_reference(&[-128; 32], &[127; 32]), -32 * 128 * 127);
    }

    #[test]
    fn q8_0_dot_matches_reference() {
        let weights: [[u8; 34]; 3] = std::array::from_fn(|k| {
            let mut b = [0_u8; 34];
            let scale_bits: u16 = match k {
                0 => 0x3c00, // 1.0
                1 => 0x3800, // 0.5
                _ => 0xbc00, // -1.0
            };
            b[..2].copy_from_slice(&scale_bits.to_le_bytes());
            for i in 0..32 {
                b[2 + i] = (((i * 19 + k * 7) % 255) as i16 - 127) as i8 as u8;
            }
            b
        });
        let acts: [[i8; 32]; 3] = std::array::from_fn(|k| {
            std::array::from_fn(|i| (((i * 11 + k * 23) % 255) as i16 - 127) as i8)
        });
        let scales = [0.25_f32, -0.75, 1.5];

        let expected = q8_0_dot_reference(&weights, &acts, &scales);
        let got = q8_0_dot(&weights, &acts, &scales);
        assert_eq!(got.to_bits(), expected.to_bits());
    }

    #[test]
    fn disabled_without_experimental_opt_in() {
        if std::env::var_os("ML2_ARM_EXPERIMENTAL").as_deref() != Some("1".as_ref()) {
            assert!(!available());
        }
    }
}
