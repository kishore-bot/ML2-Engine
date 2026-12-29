//! TurboQuant (ICLR 2026) / PolarQuant + 1-bit QJL KV cache compressor.
//!
//! Stage 1 applies a deterministic orthogonal preconditioner `P = H · D1`
//! (Rademacher sign flips followed by a normalized Fast Walsh-Hadamard Transform)
//! to L2-normalized vectors, then scalar-quantizes each coordinate with
//! MSE-optimal Gaussian Lloyd-Max centroids scaled by `1 / sqrt(d)`. Only one
//! `norm: f32` scalar is stored per vector alongside tightly packed 2-, 3-, or
//! 4-bit codes.
//!
//! Stage 2 (keys only) projects the Stage-1 residual `r = k_rot - k_hat`
//! through a second independent orthogonal transform `P2 = H · D2` and keeps
//! only 1 sign bit per dimension plus `res_norm: f32` for an unbiased QJL
//! inner-product correction.

#![forbid(unsafe_code)]
// Staged public API under private `profiles::kv` until wired into `PagedKv`.
#![allow(dead_code)]

use std::f32::consts::FRAC_PI_2;
use std::mem::size_of;

/// Exact standard-normal `N(0, 1)` Lloyd-Max centroids (converged to `1e-15`).
///
/// For unit-sphere vectors in `R^d` rotated by an orthogonal matrix, each
/// coordinate is marginally Beta-distributed with variance `1 / d` and
/// converges rapidly to `N(0, 1 / d)`. Scaling these centroids by `1 / sqrt(d)`
/// eliminates per-group scale and zero-point metadata.
const LLOYD_MAX_2BIT: [f32; 4] = [-1.510_417_6, -0.452_780_03, 0.452_780_03, 1.510_417_6];

const LLOYD_MAX_3BIT: [f32; 8] = [
    -2.151_945_7,
    -1.343_909_3,
    -0.756_005_3,
    -0.245_094_18,
    0.245_094_18,
    0.756_005_3,
    1.343_909_3,
    2.151_945_7,
];

const LLOYD_MAX_4BIT: [f32; 16] = [
    -2.732_589_6,
    -2.069_017_2,
    -1.618_046_4,
    -1.256_231_2,
    -0.942_340_46,
    -0.656_759_1,
    -0.388_048_3,
    -0.128_395_03,
    0.128_395_03,
    0.388_048_3,
    0.656_759_1,
    0.942_340_46,
    1.256_231_2,
    1.618_046_4,
    2.069_017_2,
    2.732_589_6,
];

/// Domain-separation constants for deriving the two independent Rademacher seeds.
const D1_SALT: u64 = 0xD1B5_4A32_D192_ED03;
const D2_SALT: u64 = 0x94D0_49BB_1331_11EB;

/// Bit width of the Stage-1 MSE-optimal Lloyd-Max scalar quantizer.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TurboBits {
    Two = 2,
    Three = 3,
    Four = 4,
}

impl TurboBits {
    #[inline]
    pub const fn from_bits(bits: u8) -> Option<Self> {
        match bits {
            2 => Some(Self::Two),
            3 => Some(Self::Three),
            4 => Some(Self::Four),
            _ => None,
        }
    }

    #[inline]
    const fn bits(self) -> u8 {
        self as u8
    }

    #[inline]
    fn unit_centroids(self) -> &'static [f32] {
        match self {
            Self::Two => &LLOYD_MAX_2BIT,
            Self::Three => &LLOYD_MAX_3BIT,
            Self::Four => &LLOYD_MAX_4BIT,
        }
    }
}

/// Compressed key vector: Stage-1 Lloyd-Max codes + Stage-2 1-bit QJL residual.
#[derive(Clone, Debug, PartialEq)]
pub struct PackedKey {
    pub norm: f32,
    pub res_norm: f32,
    pub codes: Vec<u8>,
    pub qjl: Vec<u8>,
}

/// Compressed value vector: Stage-1 Lloyd-Max codes and a single L2 norm.
#[derive(Clone, Debug, PartialEq)]
pub struct PackedValue {
    pub norm: f32,
    pub codes: Vec<u8>,
}

/// Query pre-rotated into both the Stage-1 (`P1`) and Stage-2 (`P2 · P1`) bases.
#[derive(Clone, Debug, PartialEq)]
pub struct PreparedQuery {
    pub rot: Vec<f32>,
    pub qjl_rot: Vec<f32>,
}

/// Orthogonal TurboQuant / PolarQuant + 1-bit QJL compressor for one head dimension.
#[derive(Clone, Debug)]
pub struct TurboQuantizer {
    head_dim: usize,
    bits: TurboBits,
    /// Precomputed Rademacher sign masks (1 bit = `-1.0`, 0 bit = `+1.0`) for `D1`.
    d1_masks: Vec<u64>,
    /// Precomputed Rademacher sign masks for `D2`.
    d2_masks: Vec<u64>,
    inv_sqrt_d: f32,
    qjl_scale: f32,
    centroids: Vec<f32>,
    thresholds: Vec<f32>,
}

impl TurboQuantizer {
    /// Creates a new quantizer for a power-of-two `head_dim` (e.g. 64, 128, 256).
    pub fn new(head_dim: usize, bits: TurboBits, seed: u64) -> Result<Self, &'static str> {
        if head_dim == 0 || !head_dim.is_power_of_two() {
            return Err("head_dim must be a positive power of two");
        }
        let inv_sqrt_d = 1.0 / (head_dim as f32).sqrt();
        let unit = bits.unit_centroids();
        let centroids: Vec<f32> = unit.iter().map(|&c| c * inv_sqrt_d).collect();
        let thresholds: Vec<f32> = centroids.windows(2).map(|w| 0.5 * (w[0] + w[1])).collect();

        let words = head_dim.div_ceil(64);
        let mut s1 = seed ^ D1_SALT;
        let mut s2 = seed ^ D2_SALT;
        let d1_seed = splitmix64(&mut s1);
        let d2_seed = splitmix64(&mut s2);
        let d1_masks = build_sign_masks(d1_seed, words);
        let d2_masks = build_sign_masks(d2_seed, words);

        // With normalized `P2 = H · D2`, `E[<P2 q_rot, sign(P2 r)>] = sqrt(2d / pi) * <q_rot, r> / ||r||`,
        // equivalent to `sqrt(pi / 2) / d * ||r|| * <H_unnorm D2 q_rot, sign(H D2 r)>`.
        let qjl_scale = (FRAC_PI_2 / head_dim as f32).sqrt();

        Ok(Self {
            head_dim,
            bits,
            d1_masks,
            d2_masks,
            inv_sqrt_d,
            qjl_scale,
            centroids,
            thresholds,
        })
    }

    #[inline]
    pub fn head_dim(&self) -> usize {
        self.head_dim
    }

    #[inline]
    pub fn bits(&self) -> TurboBits {
        self.bits
    }

    #[inline]
    pub fn code_bytes(&self) -> usize {
        (self.head_dim * usize::from(self.bits.bits())).div_ceil(8)
    }

    #[inline]
    pub fn qjl_bytes(&self) -> usize {
        self.head_dim.div_ceil(8)
    }

    /// Heap bytes held by this quantizer's lookup tables.
    #[inline]
    pub fn allocated_bytes(&self) -> usize {
        (self.centroids.capacity() + self.thresholds.capacity()) * size_of::<f32>()
            + (self.d1_masks.capacity() + self.d2_masks.capacity()) * size_of::<u64>()
    }

    /// Applies the orthogonal preconditioner `P = H · D1` in place.
    pub fn apply_precond(&self, x: &mut [f32]) {
        assert_eq!(x.len(), self.head_dim, "slice length must match head_dim");
        apply_rademacher_masks(x, &self.d1_masks);
        fwht_scaled(x, self.inv_sqrt_d);
    }

    /// Applies the inverse preconditioner `P^-1 = D1 · H` in place.
    pub fn apply_precond_inverse(&self, x: &mut [f32]) {
        assert_eq!(x.len(), self.head_dim, "slice length must match head_dim");
        fwht_scaled(x, self.inv_sqrt_d);
        apply_rademacher_masks(x, &self.d1_masks);
    }

    /// Applies the second orthogonal transform `P2 = H · D2` in place.
    #[inline]
    fn apply_qjl_transform(&self, x: &mut [f32]) {
        apply_rademacher_masks(x, &self.d2_masks);
        fwht_scaled(x, self.inv_sqrt_d);
    }

    /// Pre-rotates a query vector into the Stage-1 and Stage-2 QJL bases.
    pub fn prepare_query(&self, q: &[f32]) -> Result<PreparedQuery, &'static str> {
        if q.len() != self.head_dim {
            return Err("query length must match head_dim");
        }
        if q.iter().any(|v| !v.is_finite()) {
            return Err("query contains non-finite value");
        }
        let mut rot = q.to_vec();
        self.apply_precond(&mut rot);
        let mut qjl_rot = rot.clone();
        self.apply_qjl_transform(&mut qjl_rot);
        Ok(PreparedQuery { rot, qjl_rot })
    }

    /// Quantizes a key vector into caller-provided buffers (zero heap allocation).
    /// Returns `(norm, res_norm)`.
    pub fn quantize_key_into(
        &self,
        k: &[f32],
        scratch: &mut [f32],
        codes: &mut [u8],
        qjl: &mut [u8],
    ) -> Result<(f32, f32), &'static str> {
        if k.len() != self.head_dim
            || scratch.len() != self.head_dim
            || codes.len() != self.code_bytes()
            || qjl.len() != self.qjl_bytes()
        {
            return Err("key or scratch buffer length mismatch");
        }
        if k.iter().any(|v| !v.is_finite()) {
            return Err("key contains non-finite value");
        }
        codes.fill(0);
        qjl.fill(0);
        let norm = l2_norm(k);
        if norm == 0.0 {
            return Ok((0.0, 0.0));
        }
        if !norm.is_finite() {
            return Err("key norm overflow");
        }

        let inv_norm = 1.0 / norm;
        for (dst, &v) in scratch.iter_mut().zip(k) {
            *dst = v * inv_norm;
        }
        self.apply_precond(scratch);

        let bits = self.bits.bits();
        let mut res_sq = 0.0_f32;
        for (i, v) in scratch.iter_mut().enumerate() {
            let code = self.quantize_scalar(*v);
            write_code(codes, i, code, bits);
            let r = *v - self.centroids[usize::from(code)];
            *v = r;
            res_sq += r * r;
        }
        let res_norm = res_sq.sqrt();

        if res_norm > 0.0 {
            self.apply_qjl_transform(scratch);
            for (i, &z) in scratch.iter().enumerate() {
                if z >= 0.0 {
                    qjl[i / 8] |= 1u8 << (i % 8);
                }
            }
        }

        Ok((norm, res_norm))
    }

    /// Quantizes a key vector using Stage-1 Lloyd-Max + Stage-2 1-bit QJL residual.
    pub fn quantize_key(&self, k: &[f32]) -> Result<PackedKey, &'static str> {
        if k.len() != self.head_dim {
            return Err("key length must match head_dim");
        }
        let mut scratch = vec![0.0_f32; self.head_dim];
        let mut codes = vec![0u8; self.code_bytes()];
        let mut qjl = vec![0u8; self.qjl_bytes()];
        let (norm, res_norm) = self.quantize_key_into(k, &mut scratch, &mut codes, &mut qjl)?;
        Ok(PackedKey {
            norm,
            res_norm,
            codes,
            qjl,
        })
    }

    /// Quantizes a value vector into caller-provided buffers (zero heap allocation).
    /// Returns `norm`.
    pub fn quantize_value_into(
        &self,
        v: &[f32],
        scratch: &mut [f32],
        codes: &mut [u8],
    ) -> Result<f32, &'static str> {
        if v.len() != self.head_dim
            || scratch.len() != self.head_dim
            || codes.len() != self.code_bytes()
        {
            return Err("value or scratch buffer length mismatch");
        }
        if v.iter().any(|x| !x.is_finite()) {
            return Err("value contains non-finite value");
        }
        codes.fill(0);
        let norm = l2_norm(v);
        if norm == 0.0 {
            return Ok(0.0);
        }
        if !norm.is_finite() {
            return Err("value norm overflow");
        }

        let inv_norm = 1.0 / norm;
        for (dst, &x) in scratch.iter_mut().zip(v) {
            *dst = x * inv_norm;
        }
        self.apply_precond(scratch);

        let bits = self.bits.bits();
        for (i, &x) in scratch.iter().enumerate() {
            let code = self.quantize_scalar(x);
            write_code(codes, i, code, bits);
        }

        Ok(norm)
    }

    /// Quantizes a value vector using Stage-1 Lloyd-Max only (no QJL bit).
    pub fn quantize_value(&self, v: &[f32]) -> Result<PackedValue, &'static str> {
        if v.len() != self.head_dim {
            return Err("value length must match head_dim");
        }
        let mut scratch = vec![0.0_f32; self.head_dim];
        let mut codes = vec![0u8; self.code_bytes()];
        let norm = self.quantize_value_into(v, &mut scratch, &mut codes)?;
        Ok(PackedValue { norm, codes })
    }

    /// Estimates the inner product `<q, k>` using Stage-1 reconstruction plus
    /// the unbiased Stage-2 1-bit QJL residual correction.
    pub fn dot_query_key(&self, q: &PreparedQuery, k: &PackedKey) -> f32 {
        assert_eq!(q.rot.len(), self.head_dim, "query rot length mismatch");
        assert_eq!(
            q.qjl_rot.len(),
            self.head_dim,
            "query qjl_rot length mismatch"
        );
        assert_eq!(
            k.codes.len(),
            self.code_bytes(),
            "key codes length mismatch"
        );
        assert_eq!(k.qjl.len(), self.qjl_bytes(), "key qjl length mismatch");

        if k.norm == 0.0 {
            return 0.0;
        }

        let bits = self.bits.bits();
        let mut stage1 = 0.0_f32;
        for (i, &qv) in q.rot.iter().enumerate() {
            let code = read_code(&k.codes, i, bits);
            stage1 += qv * self.centroids[code];
        }

        let qjl_term = if k.res_norm > 0.0 {
            let mut qjl_acc = 0.0_f32;
            for (byte, q_chunk) in k.qjl.iter().zip(q.qjl_rot.chunks(8)) {
                for (bit, &qv) in q_chunk.iter().enumerate() {
                    let sign = if (byte >> bit) & 1 != 0 { 1.0 } else { -1.0 };
                    qjl_acc += qv * sign;
                }
            }
            self.qjl_scale * k.res_norm * qjl_acc
        } else {
            0.0
        };

        k.norm * (stage1 + qjl_term)
    }

    /// Reconstructs the linear-equivalent key vector whose dot product with `q`
    /// equals `dot_query_key(prepare_query(q), packed_key)` up to f32 rounding.
    /// Zero heap allocation when `scratch` and `out` have length `head_dim`.
    pub fn dequantize_key_raw(
        &self,
        norm: f32,
        res_norm: f32,
        codes: &[u8],
        qjl: &[u8],
        scratch: &mut [f32],
        out: &mut [f32],
    ) {
        assert_eq!(out.len(), self.head_dim, "output length mismatch");
        assert_eq!(scratch.len(), self.head_dim, "scratch length mismatch");
        assert_eq!(codes.len(), self.code_bytes(), "key codes length mismatch");
        assert_eq!(qjl.len(), self.qjl_bytes(), "key qjl length mismatch");
        if norm == 0.0 {
            out.fill(0.0);
            return;
        }
        let bits = self.bits.bits();
        for (i, dst) in out.iter_mut().enumerate() {
            *dst = self.centroids[read_code(codes, i, bits)];
        }
        if res_norm > 0.0 {
            let pos = 1.0_f32.to_bits();
            for (&byte, s_chunk) in qjl.iter().zip(scratch.chunks_mut(8)) {
                for (bit, dst) in s_chunk.iter_mut().enumerate() {
                    let neg = (u32::from((byte >> bit) & 1) ^ 1) << 31;
                    *dst = f32::from_bits(pos | neg);
                }
            }
            // Inverse of `P2 = H · D2` is `D2 · H`. Combine the `1/sqrt(d)`
            // normalization from `P2^-1` and `P1^-1` into `qjl_coeff` once.
            fwht_unnormalized(scratch);
            apply_rademacher_masks(scratch, &self.d2_masks);
            let qjl_coeff = self.qjl_scale * res_norm * self.inv_sqrt_d;
            for (dst, &s) in out.iter_mut().zip(scratch.iter()) {
                *dst = qjl_coeff.mul_add(s, *dst);
            }
        }
        fwht_unnormalized(out);
        apply_rademacher_masks(out, &self.d1_masks);
        let scale = norm * self.inv_sqrt_d;
        for dst in out.iter_mut() {
            *dst *= scale;
        }
    }

    /// Reconstructs a quantized value vector directly from flat storage slices.
    pub fn dequantize_value_raw(&self, norm: f32, codes: &[u8], out: &mut [f32]) {
        assert_eq!(out.len(), self.head_dim, "output length mismatch");
        assert_eq!(
            codes.len(),
            self.code_bytes(),
            "value codes length mismatch"
        );
        if norm == 0.0 {
            out.fill(0.0);
            return;
        }
        let bits = self.bits.bits();
        for (i, dst) in out.iter_mut().enumerate() {
            *dst = self.centroids[read_code(codes, i, bits)];
        }
        fwht_unnormalized(out);
        apply_rademacher_masks(out, &self.d1_masks);
        let scale = norm * self.inv_sqrt_d;
        for dst in out.iter_mut() {
            *dst *= scale;
        }
    }

    /// Reconstructs a quantized value vector into `out`.
    pub fn dequantize_value(&self, v: &PackedValue, out: &mut [f32]) {
        self.dequantize_value_raw(v.norm, &v.codes, out);
    }

    /// Computes `out += weight * dequantize(v)`.
    pub fn accumulate_value(&self, weight: f32, v: &PackedValue, out: &mut [f32]) {
        assert_eq!(out.len(), self.head_dim, "output length mismatch");
        assert_eq!(
            v.codes.len(),
            self.code_bytes(),
            "value codes length mismatch"
        );
        if weight == 0.0 || v.norm == 0.0 {
            return;
        }
        if self.head_dim <= 256 {
            let mut stack = [0.0_f32; 256];
            let tmp = &mut stack[..self.head_dim];
            self.dequantize_value(v, tmp);
            for (dst, &src) in out.iter_mut().zip(tmp.iter()) {
                *dst += weight * src;
            }
        } else {
            let mut tmp = vec![0.0_f32; self.head_dim];
            self.dequantize_value(v, &mut tmp);
            for (dst, &src) in out.iter_mut().zip(tmp.iter()) {
                *dst += weight * src;
            }
        }
    }

    /// Serialized storage cost per key vector: `norm` + `res_norm` + packed codes + 1-bit QJL.
    #[inline]
    pub fn bytes_per_key(&self) -> usize {
        2 * size_of::<f32>() + self.code_bytes() + self.qjl_bytes()
    }

    /// Serialized storage cost per value vector: `norm` + packed codes.
    #[inline]
    pub fn bytes_per_value(&self) -> usize {
        size_of::<f32>() + self.code_bytes()
    }

    /// Combined K+V compression ratio relative to FP16 (`2 * head_dim * 2` bytes per token).
    #[inline]
    pub fn compression_ratio_vs_fp16(&self) -> f32 {
        let fp16_bytes = (self.head_dim * 2 * size_of::<u16>()) as f32;
        fp16_bytes / (self.bytes_per_key() + self.bytes_per_value()) as f32
    }

    #[inline]
    fn quantize_scalar(&self, x: f32) -> u8 {
        let mut idx = 0u8;
        for &t in &self.thresholds {
            if x >= t {
                idx += 1;
            } else {
                break;
            }
        }
        idx
    }
}

/// Unnormalized in-place Fast Walsh-Hadamard Transform (`H`).
#[inline]
fn fwht_unnormalized(x: &mut [f32]) {
    let n = x.len();
    debug_assert!(n > 0 && n.is_power_of_two());
    // Fast radix-2 butterflies for the first 3 stages (length 2, 4, 8).
    for c in x.as_chunks_mut::<2>().0 {
        let (u, v) = (c[0], c[1]);
        c[0] = u + v;
        c[1] = u - v;
    }
    if n >= 4 {
        for c in x.as_chunks_mut::<4>().0 {
            let (u0, v0, u1, v1) = (c[0], c[2], c[1], c[3]);
            c[0] = u0 + v0;
            c[2] = u0 - v0;
            c[1] = u1 + v1;
            c[3] = u1 - v1;
        }
    }
    if n >= 8 {
        for c in x.as_chunks_mut::<8>().0 {
            for i in 0..4 {
                let (u, v) = (c[i], c[i + 4]);
                c[i] = u + v;
                c[i + 4] = u - v;
            }
        }
    }
    let mut h = 8;
    while h < n {
        for chunk in x.chunks_exact_mut(h * 2) {
            let (lo, hi) = chunk.split_at_mut(h);
            for (a, b) in lo.iter_mut().zip(hi.iter_mut()) {
                let (u, v) = (*a, *b);
                *a = u + v;
                *b = u - v;
            }
        }
        h <<= 1;
    }
}

#[inline]
fn fwht_scaled(x: &mut [f32], scale: f32) {
    fwht_unnormalized(x);
    for v in x.iter_mut() {
        *v *= scale;
    }
}

/// In-place normalized Fast Walsh-Hadamard Transform (`H / sqrt(d)`).
///
/// The transform is symmetric and orthogonal, so applying it twice recovers
/// the original vector up to floating-point rounding.
pub fn fwht_normalized(x: &mut [f32]) {
    let n = x.len();
    assert!(
        n > 0 && n.is_power_of_two(),
        "FWHT length must be a positive power of two"
    );
    fwht_scaled(x, 1.0 / (n as f32).sqrt());
}

#[inline]
fn splitmix64(state: &mut u64) -> u64 {
    *state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
    let mut z = *state;
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

fn build_sign_masks(seed: u64, words: usize) -> Vec<u64> {
    let mut state = seed;
    (0..words).map(|_| splitmix64(&mut state)).collect()
}

/// Branchless IEEE-754 sign-bit flip using precomputed Rademacher masks.
#[inline]
fn apply_rademacher_masks(x: &mut [f32], masks: &[u64]) {
    for (chunk, &bits) in x.chunks_mut(64).zip(masks) {
        for (i, v) in chunk.iter_mut().enumerate() {
            let sign = (((bits >> i) & 1) as u32) << 31;
            *v = f32::from_bits(v.to_bits() ^ sign);
        }
    }
}

#[inline]
fn l2_norm(x: &[f32]) -> f32 {
    let mut sum = 0.0_f64;
    for &v in x {
        let vd = f64::from(v);
        sum += vd * vd;
    }
    sum.sqrt() as f32
}

#[inline]
fn write_code(packed: &mut [u8], i: usize, code: u8, bits: u8) {
    let b = usize::from(bits);
    let mask = (1u8 << bits) - 1;
    let bit_pos = i * b;
    let byte_idx = bit_pos / 8;
    let bit_off = bit_pos % 8;
    let shifted = u16::from(code & mask) << bit_off;
    packed[byte_idx] |= shifted as u8;
    if bit_off + b > 8 {
        packed[byte_idx + 1] |= (shifted >> 8) as u8;
    }
}

#[inline]
fn read_code(packed: &[u8], i: usize, bits: u8) -> usize {
    let b = usize::from(bits);
    let mask = (1u16 << b) - 1;
    let bit_pos = i * b;
    let byte_idx = bit_pos / 8;
    let bit_off = bit_pos % 8;
    let mut word = u16::from(packed[byte_idx]);
    if bit_off + b > 8 {
        word |= u16::from(packed[byte_idx + 1]) << 8;
    }
    ((word >> bit_off) & mask) as usize
}

#[cfg(test)]
mod tests {
    use super::*;

    fn next_normal(state: &mut u64) -> f32 {
        // Box-Muller transform from deterministic SplitMix64 uniforms.
        let u1 = ((splitmix64(state) >> 11) as f64 + 1.0) / ((1u64 << 53) as f64 + 1.0);
        let u2 = (splitmix64(state) >> 11) as f64 / (1u64 << 53) as f64;
        ((-2.0 * u1.ln()).sqrt() * (2.0 * std::f64::consts::PI * u2).cos()) as f32
    }

    fn gaussian_vec(d: usize, state: &mut u64) -> Vec<f32> {
        (0..d).map(|_| next_normal(state)).collect()
    }

    fn dot(a: &[f32], b: &[f32]) -> f32 {
        a.iter().zip(b).map(|(&x, &y)| x * y).sum()
    }

    fn cosine_sim(a: &[f32], b: &[f32]) -> f32 {
        let denom = l2_norm(a) * l2_norm(b);
        if denom == 0.0 { 0.0 } else { dot(a, b) / denom }
    }

    #[test]
    fn fwht_and_precond_are_orthogonal_and_invertible() {
        let mut rng = 0x1234_5678_9ABC_DEF0;
        for d in [64, 128, 256] {
            let x = gaussian_vec(d, &mut rng);
            let y = gaussian_vec(d, &mut rng);
            let orig_norm = l2_norm(&x);
            let orig_dot = dot(&x, &y);

            let mut fx = x.clone();
            let mut fy = y.clone();
            fwht_normalized(&mut fx);
            fwht_normalized(&mut fy);
            assert!((l2_norm(&fx) - orig_norm).abs() < 1e-4);
            assert!((dot(&fx, &fy) - orig_dot).abs() < 1e-3);

            fwht_normalized(&mut fx);
            let max_err = x
                .iter()
                .zip(&fx)
                .map(|(a, b)| (a - b).abs())
                .fold(0.0_f32, f32::max);
            assert!(max_err < 1e-5, "FWHT round-trip error {max_err} for d={d}");

            let q = TurboQuantizer::new(d, TurboBits::Three, 42).unwrap();
            let mut px = x.clone();
            let mut py = y.clone();
            q.apply_precond(&mut px);
            q.apply_precond(&mut py);
            assert!((l2_norm(&px) - orig_norm).abs() < 1e-4);
            assert!((dot(&px, &py) - orig_dot).abs() < 1e-3);

            q.apply_precond_inverse(&mut px);
            let inv_err = x
                .iter()
                .zip(&px)
                .map(|(a, b)| (a - b).abs())
                .fold(0.0_f32, f32::max);
            assert!(inv_err < 1e-5, "precond inverse error {inv_err} for d={d}");
        }
    }

    #[test]
    fn bit_packing_round_trips_for_2_3_and_4_bits() {
        for bits in [2u8, 3, 4] {
            let levels = 1u8 << bits;
            for len in [1, 7, 8, 9, 64, 128, 256] {
                let codes: Vec<u8> = (0..len).map(|i| ((i * 5 + 3) as u8) % levels).collect();
                let mut packed = vec![0u8; (len * usize::from(bits)).div_ceil(8)];
                for (i, &c) in codes.iter().enumerate() {
                    write_code(&mut packed, i, c, bits);
                }
                for (i, &expected) in codes.iter().enumerate() {
                    let got = read_code(&packed, i, bits);
                    assert_eq!(
                        got,
                        usize::from(expected),
                        "mismatch for bits={bits} len={len} i={i}"
                    );
                }
            }
        }
    }

    #[test]
    fn handles_zero_vectors_without_nan_or_div_by_zero() {
        for bits in [TurboBits::Two, TurboBits::Three, TurboBits::Four] {
            let qtz = TurboQuantizer::new(128, bits, 7).unwrap();
            let zero = vec![0.0_f32; 128];
            let ones = vec![1.0_f32; 128];

            let pk = qtz.quantize_key(&zero).unwrap();
            assert_eq!(pk.norm, 0.0);
            assert_eq!(pk.res_norm, 0.0);
            let pq = qtz.prepare_query(&ones).unwrap();
            let est = qtz.dot_query_key(&pq, &pk);
            assert_eq!(est, 0.0);
            assert!(est.is_finite());

            let pq_zero = qtz.prepare_query(&zero).unwrap();
            let pk_ones = qtz.quantize_key(&ones).unwrap();
            assert_eq!(qtz.dot_query_key(&pq_zero, &pk_ones), 0.0);

            let pv = qtz.quantize_value(&zero).unwrap();
            assert_eq!(pv.norm, 0.0);
            let mut out = vec![123.0_f32; 128];
            qtz.dequantize_value(&pv, &mut out);
            assert!(out.iter().all(|&x| x == 0.0));

            let mut acc = vec![2.5_f32; 128];
            qtz.accumulate_value(0.75, &pv, &mut acc);
            assert!(acc.iter().all(|&x| x == 2.5));
        }
    }

    #[test]
    fn rejects_invalid_dims_and_slice_lengths() {
        for bad in [0, 3, 48, 96, 100, 127, 192] {
            assert!(TurboQuantizer::new(bad, TurboBits::Three, 0).is_err());
        }
        let qtz = TurboQuantizer::new(128, TurboBits::Three, 99).unwrap();
        let short = vec![0.1_f32; 127];
        let long = vec![0.1_f32; 129];
        assert!(qtz.prepare_query(&short).is_err());
        assert!(qtz.prepare_query(&long).is_err());
        assert!(qtz.quantize_key(&short).is_err());
        assert!(qtz.quantize_value(&long).is_err());

        let mut bad_nan = vec![0.0_f32; 128];
        bad_nan[5] = f32::NAN;
        assert!(qtz.prepare_query(&bad_nan).is_err());
        assert!(qtz.quantize_key(&bad_nan).is_err());
        assert!(qtz.quantize_value(&bad_nan).is_err());
    }

    #[test]
    fn statistical_accuracy_key_qjl_and_value_reconstruction() {
        const D: usize = 128;
        const N: usize = 256;

        let qtz3 = TurboQuantizer::new(D, TurboBits::Three, 2026).unwrap();
        let mut rng = 0xCAFE_BABE_DEAD_BEEF;

        let mut sum_err = 0.0_f64;
        let mut sum_sq_err = 0.0_f64;
        let mut sum_sq_true = 0.0_f64;
        let mut sum_xy = 0.0_f64;
        let mut sum_x2 = 0.0_f64;
        let mut sum_y2 = 0.0_f64;
        let mut val_cos3_sum = 0.0_f64;

        for _ in 0..N {
            let q = gaussian_vec(D, &mut rng);
            let k = gaussian_vec(D, &mut rng);
            let v = gaussian_vec(D, &mut rng);

            let truth = dot(&q, &k);
            let pq = qtz3.prepare_query(&q).unwrap();
            let pk = qtz3.quantize_key(&k).unwrap();
            let est = qtz3.dot_query_key(&pq, &pk);

            let err = f64::from(est - truth);
            sum_err += err;
            sum_sq_err += err * err;
            sum_sq_true += f64::from(truth) * f64::from(truth);
            sum_xy += f64::from(est) * f64::from(truth);
            sum_x2 += f64::from(est) * f64::from(est);
            sum_y2 += f64::from(truth) * f64::from(truth);

            let pv = qtz3.quantize_value(&v).unwrap();
            let mut v_hat = vec![0.0_f32; D];
            qtz3.dequantize_value(&pv, &mut v_hat);
            val_cos3_sum += f64::from(cosine_sim(&v, &v_hat));
        }

        let mean_err = sum_err / N as f64;
        let rmse = (sum_sq_err / N as f64).sqrt();
        let true_rms = (sum_sq_true / N as f64).sqrt();
        let rel_rmse = rmse / true_rms;
        let corr = sum_xy / (sum_x2.sqrt() * sum_y2.sqrt());
        let mean_val_cos3 = val_cos3_sum / N as f64;

        // Stage-2 QJL residual correction eliminates Stage-1 shrinkage bias
        // even on aligned (q = k) pairs.
        let mut self_bias_sum = 0.0_f64;
        let mut self_true_sum = 0.0_f64;
        for _ in 0..N {
            let k = gaussian_vec(D, &mut rng);
            let pq = qtz3.prepare_query(&k).unwrap();
            let pk = qtz3.quantize_key(&k).unwrap();
            let truth = f64::from(dot(&k, &k));
            let est = f64::from(qtz3.dot_query_key(&pq, &pk));
            self_bias_sum += est - truth;
            self_true_sum += truth;
        }
        let self_rel_bias = self_bias_sum / self_true_sum;

        // 4-bit value cosine similarity.
        let qtz4 = TurboQuantizer::new(D, TurboBits::Four, 2026).unwrap();
        let mut val_cos4_sum = 0.0_f64;
        for _ in 0..N {
            let v = gaussian_vec(D, &mut rng);
            let pv = qtz4.quantize_value(&v).unwrap();
            let mut v_hat = vec![0.0_f32; D];
            qtz4.dequantize_value(&pv, &mut v_hat);
            val_cos4_sum += f64::from(cosine_sim(&v, &v_hat));
        }
        let mean_val_cos4 = val_cos4_sum / N as f64;

        eprintln!(
            "TurboQuant d={D} N={N}: 3-bit K mean_err={mean_err:.4}, rmse={rmse:.4}, \
             rel_rmse={rel_rmse:.4}, corr={corr:.4}, self_rel_bias={self_rel_bias:.5}, \
             V cos3={mean_val_cos3:.5}, V cos4={mean_val_cos4:.5}"
        );

        assert!(
            mean_err.abs() < 0.05 * true_rms,
            "mean error too large: {mean_err} (true_rms={true_rms})"
        );
        assert!(
            self_rel_bias.abs() < 0.01,
            "aligned QJL relative bias too large: {self_rel_bias}"
        );
        assert!(rel_rmse < 0.25, "relative RMSE too large: {rel_rmse}");
        assert!(corr > 0.97, "correlation too low: {corr}");
        assert!(
            mean_val_cos3 > 0.96,
            "3-bit value cosine similarity too low: {mean_val_cos3}"
        );
        assert!(
            mean_val_cos4 > 0.99,
            "4-bit value cosine similarity too low: {mean_val_cos4}"
        );
    }

    #[test]
    fn accumulate_value_matches_weighted_dequantize() {
        let qtz = TurboQuantizer::new(128, TurboBits::Three, 11).unwrap();
        let mut rng = 999;
        let v1 = gaussian_vec(128, &mut rng);
        let v2 = gaussian_vec(128, &mut rng);
        let pv1 = qtz.quantize_value(&v1).unwrap();
        let pv2 = qtz.quantize_value(&v2).unwrap();

        let mut acc = vec![0.0_f32; 128];
        qtz.accumulate_value(0.3, &pv1, &mut acc);
        qtz.accumulate_value(0.7, &pv2, &mut acc);

        let mut d1 = vec![0.0_f32; 128];
        let mut d2 = vec![0.0_f32; 128];
        qtz.dequantize_value(&pv1, &mut d1);
        qtz.dequantize_value(&pv2, &mut d2);
        for i in 0..128 {
            let expected = 0.3 * d1[i] + 0.7 * d2[i];
            assert!((acc[i] - expected).abs() < 1e-5);
        }
    }

    #[test]
    fn compression_ratios_and_byte_counts_match_spec() {
        let d = 128;
        let q2 = TurboQuantizer::new(d, TurboBits::Two, 1).unwrap();
        assert_eq!((q2.head_dim(), q2.bits()), (d, TurboBits::Two));
        assert_eq!(q2.bytes_per_key(), 56);
        assert_eq!(q2.bytes_per_value(), 36);
        assert!((q2.compression_ratio_vs_fp16() - 512.0 / 92.0).abs() < 1e-5);

        let q3 = TurboQuantizer::new(d, TurboBits::Three, 1).unwrap();
        assert_eq!(q3.bytes_per_key(), 72);
        assert_eq!(q3.bytes_per_value(), 52);
        let kv_ratio3 = q3.compression_ratio_vs_fp16();
        let v_ratio3 = (d * 2) as f32 / q3.bytes_per_value() as f32;
        assert!((kv_ratio3 - 512.0 / 124.0).abs() < 1e-5);
        assert!(kv_ratio3 > 3.5 && kv_ratio3 < 4.5);
        assert!(v_ratio3 > 4.5);

        let q4 = TurboQuantizer::new(d, TurboBits::Four, 1).unwrap();
        assert_eq!(q4.bytes_per_key(), 88);
        assert_eq!(q4.bytes_per_value(), 68);
        assert!((q4.compression_ratio_vs_fp16() - 512.0 / 156.0).abs() < 1e-5);
    }

    #[test]
    fn raw_dequantize_key_matches_dot_query_key() {
        let mut rng = 0x55AA_1234_9988_7766;
        for bits in [TurboBits::Two, TurboBits::Three, TurboBits::Four] {
            let qtz = TurboQuantizer::new(128, bits, 77).unwrap();
            let q = gaussian_vec(128, &mut rng);
            let k = gaussian_vec(128, &mut rng);
            let pq = qtz.prepare_query(&q).unwrap();
            let pk = qtz.quantize_key(&k).unwrap();
            let expected = qtz.dot_query_key(&pq, &pk);

            let mut scratch = [0.0_f32; 128];
            let mut k_hat = [0.0_f32; 128];
            qtz.dequantize_key_raw(
                pk.norm,
                pk.res_norm,
                &pk.codes,
                &pk.qjl,
                &mut scratch,
                &mut k_hat,
            );
            let actual = dot(&q, &k_hat);
            assert!(
                (actual - expected).abs() < 1e-3,
                "bits={bits:?}: expected={expected}, actual={actual}"
            );
        }
    }

    #[test]
    fn lloyd_max_centroids_are_symmetric_and_monotonic() {
        for bits in [TurboBits::Two, TurboBits::Three, TurboBits::Four] {
            let c = bits.unit_centroids();
            let n = c.len();
            assert_eq!(n, 1usize << bits.bits());
            for i in 0..n - 1 {
                assert!(c[i] < c[i + 1]);
            }
            for i in 0..n / 2 {
                assert!((c[i] + c[n - 1 - i]).abs() < 1e-7);
            }
        }
    }
}
