//! Q8_0 blocks for CPU projections. No per-row heap allocation.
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

/// Largest magnitude of a block, or `None` if any value is not finite.
type PeakFn = fn(&[f32; 32]) -> Option<f32>;
/// Writes `round_ties_even(x * inv)` as i8 bytes.
type QuantFn = fn(&[f32; 32], f32, &mut [u8; 32]);

/// Scalar reference for the peak. Returns `None` at the first nonfinite value.
#[cfg(any(test, not(all(target_arch = "aarch64", target_endian = "little"))))]
fn peak_scalar(xs: &[f32; 32]) -> Option<f32> {
    let mut peak = 0f32;
    for &x in xs {
        if !x.is_finite() {
            return None;
        }
        peak = peak.max(x.abs());
    }
    Some(peak)
}

/// Scalar reference for the quantized values.
#[cfg(any(test, not(all(target_arch = "aarch64", target_endian = "little"))))]
fn quantize_scalar(xs: &[f32; 32], inv: f32, out: &mut [u8; 32]) {
    for (&v, q) in xs.iter().zip(out) {
        *q = (v * inv).round_ties_even() as i8 as u8;
    }
}

#[cfg(all(target_arch = "aarch64", target_endian = "little"))]
fn peak_fast(xs: &[f32; 32]) -> Option<f32> {
    crate::quant::neon_q8::peak_abs(xs)
}

#[cfg(all(target_arch = "aarch64", target_endian = "little"))]
fn quantize_fast(xs: &[f32; 32], inv: f32, out: &mut [u8; 32]) {
    crate::quant::neon_q8::quantize(xs, inv, out)
}

#[cfg(not(all(target_arch = "aarch64", target_endian = "little")))]
fn peak_fast(xs: &[f32; 32]) -> Option<f32> {
    peak_scalar(xs)
}

#[cfg(not(all(target_arch = "aarch64", target_endian = "little")))]
fn quantize_fast(xs: &[f32; 32], inv: f32, out: &mut [u8; 32]) {
    quantize_scalar(xs, inv, out)
}

/// Encode exactly 34 bytes per 32 floats. Discard the output on error.
pub fn pack(input: &[f32], dst: &mut [u8]) -> Result<(), &'static str> {
    pack_with(input, dst, peak_fast, quantize_fast)
}

/// The block loop shared by every kernel pair. The kernels only compute the
/// peak and the quantized bytes, so the scale and error handling stay common.
fn pack_with(
    input: &[f32],
    dst: &mut [u8],
    peak_of: PeakFn,
    quantize: QuantFn,
) -> Result<(), &'static str> {
    let (blocks, tail) = input.as_chunks::<32>();
    let (out, padding) = dst.as_chunks_mut::<34>();
    if blocks.is_empty() || !tail.is_empty() || !padding.is_empty() || blocks.len() != out.len() {
        return Err("invalid Q8 row size");
    }
    for (xs, bytes) in blocks.iter().zip(out) {
        let peak = peak_of(xs).ok_or("nonfinite Q8 input")?;
        let scale = peak / 127.;
        let bits = half(scale)?;
        if bits == 0 {
            bytes.fill(0);
            continue;
        }
        let (head, values) = bytes
            .split_last_chunk_mut::<32>()
            .ok_or("invalid Q8 row size")?;
        head.copy_from_slice(&bits.to_le_bytes());
        // Match the order of FP32 operations used by each target's dot-product path.
        let inv = if cfg!(target_arch = "aarch64") {
            scale.recip()
        } else {
            127. / peak
        };
        quantize(xs, inv, values);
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

    fn xorshift(state: &mut u64) -> u64 {
        *state ^= *state << 13;
        *state ^= *state >> 7;
        *state ^= *state << 17;
        *state
    }

    // Blocks that exercise the edges: zeros, exact ties at .5 (peak 127 gives
    // scale 1, peak 254 gives scale 2), max values, subnormal peaks, NaN,
    // infinities and random magnitudes.
    fn edge_blocks(rng: &mut u64) -> Vec<[f32; 32]> {
        let mut out = vec![[0f32; 32], [-0f32; 32], [f32::MIN_POSITIVE; 32]];
        out.push(std::array::from_fn(|i| {
            let k = (i * 7) % 127;
            if i % 2 == 0 {
                k as f32 + 0.5
            } else {
                -(k as f32) - 0.5
            }
        }));
        out.push(std::array::from_fn(|i| {
            let k = ((i * 5) % 127) as f32;
            if i % 3 == 0 {
                -2. * k - 1.
            } else {
                2. * k + 1.
            }
        }));
        out.push(std::array::from_fn(|i| match i % 4 {
            0 => f32::MAX,
            1 => -65504.,
            2 => 127.,
            _ => -127.,
        }));
        out.push(std::array::from_fn(|i| if i == 5 { 1e-40 } else { 0. }));
        out.push(std::array::from_fn(|i| if i == 9 { f32::NAN } else { 1. }));
        out.push(std::array::from_fn(|i| {
            if i == 0 { f32::NEG_INFINITY } else { 2. }
        }));
        for _ in 0..4000 {
            let exp = (xorshift(rng) % 60) as i32 - 30;
            let scale = 2f32.powi(exp);
            out.push(std::array::from_fn(|_| {
                let r = (xorshift(rng) % 2_000_001) as f32 / 1_000_000. - 1.;
                if xorshift(rng).is_multiple_of(17) {
                    0.
                } else {
                    r * scale
                }
            }));
        }
        out
    }

    #[cfg(all(target_arch = "aarch64", target_endian = "little"))]
    fn assert_same(xs: &[f32], label: &str, peak_of: PeakFn, quantize: QuantFn) {
        let mut reference = vec![0u8; xs.len() / 32 * 34];
        let mut fast = reference.clone();
        let a = pack_with(xs, &mut reference, peak_scalar, quantize_scalar);
        let b = pack_with(xs, &mut fast, peak_of, quantize);
        assert_eq!(a, b, "{label}: result");
        if a.is_ok() {
            assert_eq!(reference, fast, "{label}: bytes");
        }
    }

    #[test]
    fn scalar_pack_matches_public_pack() {
        let mut rng = 0x5eed_0001_u64;
        for block in edge_blocks(&mut rng).iter().take(64) {
            let mut a = vec![0u8; 34];
            let mut b = vec![0u8; 34];
            pack_with(block, &mut a, peak_scalar, quantize_scalar).ok();
            pack(block, &mut b).ok();
            assert_eq!(a, b);
        }
    }

    // Bit-for-bit comparison of the NEON kernels with the scalar reference.
    // Only runs on aarch64, where `pack` uses the NEON kernels.
    #[cfg(all(target_arch = "aarch64", target_endian = "little"))]
    #[test]
    fn neon_pack_matches_scalar_bit_for_bit() {
        let mut rng = 0x9e37_79b9_7f4a_7c15_u64;
        for (i, block) in edge_blocks(&mut rng).iter().enumerate() {
            assert_same(block, &format!("block {i}"), peak_fast, quantize_fast);
            // Also check the scalar peak with the NEON quantizer on the same input.
            assert_eq!(peak_fast(block), peak_scalar(block), "block {i}: peak");
        }
        for chunk in edge_blocks(&mut rng).chunks(3).take(500) {
            let row: Vec<f32> = chunk.iter().flatten().copied().collect();
            assert!(row.len().is_multiple_of(32));
            assert_same(&row, "row", peak_fast, quantize_fast);
        }
    }
}
