//! Q8_0 blocks for CPU and GPU projections. No per-row heap allocation.
#![forbid(unsafe_code)]

/// Nonnegative finite FP32 to IEEE binary16, ties to even. The subnormal
/// case rounds the full significand, including its implicit leading bit.
pub(crate) fn half(scale: f32) -> Result<u16, &'static str> {
    let bits = scale.to_bits();
    let exponent = (bits >> 23) as i32 - 127;
    if exponent < -25 {
        return Ok(0);
    }
    if exponent > 15 {
        return Err("Q8 scale overflow");
    }
    let (significand, shift, base) = if exponent < -14 {
        ((bits & 0x7fffff) | 0x800000, -exponent - 1, 0)
    } else {
        (bits & 0x7fffff, 13, ((exponent + 15) as u32) << 10)
    };
    let retained = significand >> shift;
    let remainder = significand & ((1 << shift) - 1);
    let midpoint = 1 << (shift - 1);
    let rounded = base
        + retained
        + u32::from(remainder > midpoint || (remainder == midpoint && retained & 1 == 1));
    if rounded >= 0x7c00 {
        return Err("Q8 scale overflow");
    }
    Ok(rounded as u16)
}

/// Encode exactly 34 bytes per 32 floats. Discard the output on error.
pub fn pack(input: &[f32], dst: &mut [u8]) -> Result<(), &'static str> {
    let (blocks, tail) = input.as_chunks::<32>();
    let (out, padding) = dst.as_chunks_mut::<34>();
    if blocks.is_empty() || !tail.is_empty() || !padding.is_empty() || blocks.len() != out.len() {
        return Err("invalid Q8 row size");
    }
    for (xs, bytes) in blocks.iter().zip(out) {
        let mut peak = 0f32;
        for &x in xs {
            if !x.is_finite() {
                return Err("nonfinite Q8 input");
            }
            peak = peak.max(x.abs());
        }
        let scale = peak / 127.;
        let bits = half(scale)?;
        if bits == 0 {
            bytes.fill(0);
            continue;
        }
        bytes[..2].copy_from_slice(&bits.to_le_bytes());
        // Match the order of FP32 operations used by each target's dot-product path.
        let inv = if cfg!(target_arch = "aarch64") {
            scale.recip()
        } else {
            127. / peak
        };
        for (&v, q) in xs.iter().zip(&mut bytes[2..]) {
            *q = (v * inv).round_ties_even() as i8 as u8;
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn half_boundaries() {
        assert_eq!(half(2f32.powi(-25)), Ok(0));
        assert_eq!(half(2f32.powi(-24)), Ok(1));
        assert_eq!(half(2f32.powi(-14)), Ok(1024));
        assert_eq!(half(1. + 2f32.powi(-11)), Ok(0x3c00));
        assert_eq!(half(1. + 3. * 2f32.powi(-11)), Ok(0x3c02));
        assert_eq!(half(65504.), Ok(0x7bff));
        assert!(half(65520.).is_err());
    }
    #[test]
    fn signed_ties_and_invalid_rows() {
        let mut xs = [0.; 64];
        xs[..6].copy_from_slice(&[-127., -2.5, -1.5, 0.5, 1.5, 127.]);
        let mut out = [255; 68];
        pack(&xs, &mut out).unwrap();
        assert_eq!(&out[..8], &[0, 60, 129, 254, 254, 0, 2, 127]);
        assert!(out[8..].iter().all(|&x| x == 0));
        assert!(pack(&xs[..33], &mut out).is_err());
        assert!(pack(&xs, &mut out[..67]).is_err());
        for bad in [f32::INFINITY, f32::NAN, f32::MAX] {
            xs[0] = bad;
            assert!(pack(&xs, &mut out).is_err());
        }
    }
}
