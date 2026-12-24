//! Runtime-checked AVX2 kernels. Each float lane retains the scalar FMA order.
use super::packed::Block;
use crate::cpu::decode_half;
use std::arch::x86_64::*;

#[inline]
pub(super) fn enabled() -> bool {
    is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma")
}

#[target_feature(enable = "avx2,fma")]
fn reduce(v: __m256) -> f32 {
    let [a, b, c, d, e, f, g, h]: [f32; 8] = unsafe { std::mem::transmute(v) };
    ((a + e) + (c + g)) + ((b + f) + (d + h))
}

/// Q8_0 and Q4_0 add the whole block in i32 before its one FMA. Keep that sum
/// in lane 0. The other lanes stay zero, so `reduce` returns lane 0 unchanged.
#[target_feature(enable = "avx2,fma")]
#[inline]
fn block_sum<const WIDTH: usize>(lanes: __m256i) -> __m256i {
    if WIDTH == 22 {
        return lanes;
    }
    let s = _mm_add_epi32(
        _mm256_castsi256_si128(lanes),
        _mm256_extracti128_si256::<1>(lanes),
    );
    let s = _mm_add_epi32(s, _mm_shuffle_epi32::<0x4e>(s));
    let s = _mm_add_epi32(s, _mm_shuffle_epi32::<0xb1>(s));
    _mm256_zextsi128_si256(_mm_cvtsi32_si128(_mm_cvtsi128_si32(s)))
}

#[target_feature(enable = "avx2,fma")]
pub(super) unsafe fn dot<const WIDTH: usize>(x: &[u8], row: &[u8]) -> f32 {
    const { assert!(WIDTH == 18 || WIDTH == 22 || WIDTH == 34) }
    if is_x86_feature_detected!("f16c") {
        // SAFETY: AVX2/FMA are inherited, F16C checked above.
        return unsafe { dot_f16::<WIDTH, 1>([x], row) }[0];
    }
    let mut sum = _mm256_setzero_ps();
    for (x, b) in x.as_chunks::<34>().0.iter().zip(row.as_chunks::<WIDTH>().0) {
        // All unaligned loads stay inside one fixed-width block.
        unsafe {
            let w = unpack(b);
            let a = _mm256_loadu_si256(x.as_ptr().add(2).cast());
            // Packed activations are in [-127,127]. Move the sign onto them
            // so a weight of -128 is exact. Pair sums fit i16 (2*128*127).
            let pairs = _mm256_maddubs_epi16(_mm256_abs_epi8(w), _mm256_sign_epi8(a, w));
            let lanes = block_sum::<WIDTH>(_mm256_madd_epi16(pairs, _mm256_set1_epi16(1)));
            let d = decode_half([x[0], x[1]]) * decode_half([b[0], b[1]]);
            sum = _mm256_fmadd_ps(_mm256_set1_ps(d), _mm256_cvtepi32_ps(lanes), sum);
        }
    }
    reduce(sum)
}

#[target_feature(enable = "avx2,fma")]
#[inline]
fn unpack<const WIDTH: usize>(b: &[u8; WIDTH]) -> __m256i {
    const { assert!(WIDTH == 18 || WIDTH == 22 || WIDTH == 34) }
    let selectors = _mm256_set1_epi64x(0x8040201008040201u64 as i64);
    let expand = _mm256_set_epi64x(
        0x0303030303030303,
        0x0202020202020202,
        0x0101010101010101,
        0,
    );
    // SAFETY: the compile-time widths include all bytes of each load.
    unsafe {
        if WIDTH != 34 {
            let n = _mm_loadu_si128(b.as_ptr().add(WIDTH - 16).cast());
            let low = _mm256_and_si256(
                _mm256_set_m128i(_mm_srli_epi16::<4>(n), n),
                _mm256_set1_epi8(15),
            );
            if WIDTH == 18 {
                _mm256_sub_epi8(low, _mm256_set1_epi8(8))
            } else {
                let bits = _mm256_set1_epi32(i32::from_le_bytes([b[2], b[3], b[4], b[5]]));
                let high = _mm256_and_si256(_mm256_shuffle_epi8(bits, expand), selectors);
                let missing = _mm256_cmpeq_epi8(high, _mm256_setzero_si256());
                _mm256_sub_epi8(low, _mm256_and_si256(missing, _mm256_set1_epi8(16)))
            }
        } else {
            _mm256_loadu_si256(b.as_ptr().add(2).cast())
        }
    }
}

/// Share the unpack and the binary16 weight scale across token lanes.
/// Only convert the low 16 bits of each block, so arbitrary quantized
/// payload bytes can never enter a floating-point operation.
#[target_feature(enable = "avx2,fma,f16c")]
pub(super) unsafe fn dot_f16<const WIDTH: usize, const N: usize>(
    inputs: [&[u8]; N],
    row: &[u8],
) -> [f32; N] {
    const { assert!(N == 1 || N == 4) }
    let xs = inputs.map(|x| x.as_chunks::<34>().0);
    let mut sums = [_mm256_setzero_ps(); N];
    for (i, b) in row.as_chunks::<WIDTH>().0.iter().enumerate() {
        let w = unpack(b);
        let magnitude = _mm256_abs_epi8(w);
        let wd = _mm_cvtph_ps(_mm_cvtsi32_si128(i32::from(u16::from_le_bytes([
            b[0], b[1],
        ]))));
        for t in 0..N {
            let x = &xs[t][i];
            let xd = _mm_cvtph_ps(_mm_cvtsi32_si128(i32::from(u16::from_le_bytes([
                x[0], x[1],
            ]))));
            let d = _mm256_broadcastss_ps(_mm_mul_ss(wd, xd));
            // SAFETY: 32 packed activation bytes follow a two-byte scale.
            let a = unsafe { _mm256_loadu_si256(x.as_ptr().add(2).cast()) };
            let pairs = _mm256_maddubs_epi16(magnitude, _mm256_sign_epi8(a, w));
            let lanes = block_sum::<WIDTH>(_mm256_madd_epi16(pairs, _mm256_set1_epi16(1)));
            sums[t] = _mm256_fmadd_ps(d, _mm256_cvtepi32_ps(lanes), sums[t]);
        }
    }
    std::array::from_fn(|i| reduce(sums[i]))
}

/// Four independent GGUF Q5_0 rows share one Q8_0 input. The caller has
/// checked all four widths. Each FMA chain follows the single-row order.
#[target_feature(enable = "avx2,fma,f16c")]
pub(super) unsafe fn q5_rows(x: &[u8], rows: [&[u8]; 4]) -> [f32; 4] {
    let weights = rows.map(|r| r.as_chunks::<22>().0);
    let mut sums = [_mm256_setzero_ps(); 4];
    for (i, a) in x.as_chunks::<34>().0.iter().enumerate() {
        // SAFETY: each activation block holds two scale bytes and 32 lanes.
        let values = unsafe { _mm256_loadu_si256(a.as_ptr().add(2).cast()) };
        let scale = _mm_cvtph_ps(_mm_cvtsi32_si128(i32::from(u16::from_le_bytes([
            a[0], a[1],
        ]))));
        for r in 0..4 {
            let b = &weights[r][i];
            let w = unpack(b);
            let wd = _mm_cvtph_ps(_mm_cvtsi32_si128(i32::from(u16::from_le_bytes([
                b[0], b[1],
            ]))));
            let d = _mm256_broadcastss_ps(_mm_mul_ss(wd, scale));
            let pairs = _mm256_maddubs_epi16(_mm256_abs_epi8(w), _mm256_sign_epi8(values, w));
            let lanes = _mm256_madd_epi16(pairs, _mm256_set1_epi16(1));
            sums[r] = _mm256_fmadd_ps(d, _mm256_cvtepi32_ps(lanes), sums[r]);
        }
    }
    std::array::from_fn(|i| reduce(sums[i]))
}

#[target_feature(enable = "avx2,fma")]
fn total(v: __m256i) -> i32 {
    let a = _mm_add_epi32(_mm256_castsi256_si128(v), _mm256_extracti128_si256::<1>(v));
    let b = _mm_add_epi32(a, _mm_shuffle_epi32::<0x4e>(a));
    _mm_cvtsi128_si32(_mm_add_epi32(b, _mm_shuffle_epi32::<0xb1>(b)))
}

// The first eight bytes hold four scales and four minima. Their top
// two bits complete the nibbles in the final four bytes. Expand once
// per weight block, independent of the number of activation vectors.
#[target_feature(enable = "avx2,fma")]
#[inline]
fn q4_params(b: &[u8; 144]) -> (__m256i, __m256i) {
    // SAFETY: the 16-byte load ends inside the 144-byte block. The last
    // four bytes are payload and are discarded by unpacklo.
    let header = unsafe { _mm_loadu_si128(b.as_ptr().add(4).cast()) };
    let base = _mm_and_si128(header, _mm_set1_epi8(63));
    let tail = _mm_shuffle_epi32::<0xaa>(header);
    let nibbles = _mm_and_si128(
        _mm_unpacklo_epi32(tail, _mm_srli_epi16::<4>(tail)),
        _mm_set1_epi8(15),
    );
    let upper = _mm_and_si128(_mm_srli_epi16::<2>(header), _mm_set1_epi8(48));
    let params = _mm_unpacklo_epi32(base, _mm_or_si128(nibbles, upper));
    let scales = _mm256_broadcastsi128_si256(params);
    let minima = _mm256_cvtepu8_epi32(_mm_srli_si128::<8>(params));
    (scales, minima)
}

#[target_feature(enable = "avx2,fma")]
pub(super) unsafe fn q4k<const N: usize>(x: [&[Block]; N], row: &[u8]) -> [f32; N] {
    // Unpack a weight group once, then feed each independent token lane.
    // Integer accumulation and both floating-point FMA chains preserve the
    // per-token order. N=1 uses the same kernel for single-token decoding.
    const { assert!(N == 1 || N == 4) }
    let (mut acc, mut offset) = ([0f32; N], [0f32; N]);
    for (i, b) in row.as_chunks::<144>().0.iter().enumerate() {
        let a: [&Block; N] = std::array::from_fn(|t| &x[t][i]);
        let mut vals = [_mm256_setzero_si256(); N];
        let (scales, minima) = q4_params(b);
        for g in 0..8 {
            // PSHUFB selects one scale byte in both halves and
            // zero-extends it to every i16 lane.
            let scale = _mm256_shuffle_epi8(scales, _mm256_set1_epi16(i16::MIN | g as i16));
            // Four 32-byte planes after the 16-byte header.
            unsafe {
                let n = _mm256_loadu_si256(b.as_ptr().add(16 + 32 * (g / 2)).cast());
                let q = _mm256_and_si256(
                    if g % 2 == 0 {
                        n
                    } else {
                        _mm256_srli_epi16::<4>(n)
                    },
                    _mm256_set1_epi8(15),
                );
                for t in 0..N {
                    let act = _mm256_loadu_si256(a[t].values.as_ptr().add(g * 32).cast());
                    let p = _mm256_maddubs_epi16(q, act);
                    vals[t] = _mm256_add_epi32(vals[t], _mm256_madd_epi16(p, scale));
                }
            }
        }
        let d_min = decode_half([b[2], b[3]]);
        let d = decode_half([b[0], b[1]]);
        for t in 0..N {
            // SAFETY: one i32 sum for each of the eight 32-value groups.
            let sums = unsafe { _mm256_loadu_si256(a[t].sums.as_ptr().cast()) };
            let min = total(_mm256_mullo_epi32(minima, sums));
            offset[t] = (d_min * a[t].scale).mul_add(min as f32, offset[t]);
            acc[t] = (d * a[t].scale).mul_add(total(vals[t]) as f32, acc[t]);
        }
    }
    std::array::from_fn(|t| acc[t] - offset[t])
}

/// The x86 8x8 GEMM rounds after each 64-value plane, while GEMV
/// accumulates all four planes as integers before scaling once.
#[target_feature(enable = "avx2,fma")]
pub(super) unsafe fn q4k_gemm<const N: usize>(xs: [&[Block]; N], row: &[u8]) -> [f32; N] {
    const { assert!(N == 1 || N == 4) }
    let (mut acc, mut offset) = ([0f32; N], [0f32; N]);
    for (i, b) in row.as_chunks::<144>().0.iter().enumerate() {
        let d = decode_half([b[0], b[1]]);
        let m = decode_half([b[2], b[3]]);
        for (p, w) in b[16..].as_chunks::<32>().0.iter().enumerate() {
            let (sc0, m0) = super::scale_min(&b[4..16], 2 * p);
            let (sc1, m1) = super::scale_min(&b[4..16], 2 * p + 1);
            // SAFETY: each plane is 32 bytes and consumes consecutive
            // 32-byte activation vectors within a 256-value block.
            let raw = unsafe { _mm256_loadu_si256(w.as_ptr().cast()) };
            let lo = _mm256_and_si256(raw, _mm256_set1_epi8(15));
            let hi = _mm256_and_si256(_mm256_srli_epi16::<4>(raw), _mm256_set1_epi8(15));
            for t in 0..N {
                let a = &xs[t][i];
                let (u, v) = unsafe {
                    let ptr = a.values.as_ptr().add(64 * p);
                    (
                        _mm256_loadu_si256(ptr.cast()),
                        _mm256_loadu_si256(ptr.add(32).cast()),
                    )
                };
                let low =
                    _mm256_madd_epi16(_mm256_maddubs_epi16(lo, u), _mm256_set1_epi16(sc0.into()));
                let high =
                    _mm256_madd_epi16(_mm256_maddubs_epi16(hi, v), _mm256_set1_epi16(sc1.into()));
                let sum = total(_mm256_add_epi32(low, high));
                let min = i32::from(m0) * a.sums[2 * p] + i32::from(m1) * a.sums[2 * p + 1];
                acc[t] = (d * a.scale).mul_add(sum as f32, acc[t]);
                offset[t] = (m * a.scale).mul_add(min as f32, offset[t]);
            }
        }
    }
    std::array::from_fn(|t| acc[t] - offset[t])
}

#[target_feature(enable = "avx2,fma")]
pub(super) unsafe fn q6k<const TILED: bool>(x: &[Block], row: &[u8]) -> f32 {
    let mut acc = _mm256_setzero_ps();
    let mut scalar = 0f32;
    for (a, b) in x.iter().zip(row.as_chunks::<210>().0) {
        let mut vals = _mm256_setzero_si256();
        // Each pair of signed scales multiplies one pair of 16-value
        // activation sums. Apply the centering term once per output lane.
        // SAFETY: 16 signed bytes at offset 192 and 16 packed i16 sums.
        let (scale_bytes, sums) = unsafe {
            (
                _mm_loadu_si128(b.as_ptr().add(192).cast()),
                _mm256_loadu_si256(a.halves.as_ptr().cast()),
            )
        };
        let correction =
            _mm256_slli_epi32::<5>(_mm256_madd_epi16(sums, _mm256_cvtepi8_epi16(scale_bytes)));
        for g in 0..8 {
            // Both nibble and high-bit planes remain within the first 192 bytes.
            unsafe {
                let n = _mm256_loadu_si256(b.as_ptr().add(g / 4 * 64 + (g % 2) * 32).cast());
                let h = _mm256_loadu_si256(b.as_ptr().add(128 + g / 4 * 32).cast());
                let lo = _mm256_and_si256(
                    if g % 4 < 2 {
                        n
                    } else {
                        _mm256_srli_epi16::<4>(n)
                    },
                    _mm256_set1_epi8(15),
                );
                let shift = match g % 4 {
                    0 => _mm256_slli_epi16::<4>(h),
                    1 => _mm256_slli_epi16::<2>(h),
                    2 => h,
                    _ => _mm256_srli_epi16::<2>(h),
                };
                let q = _mm256_or_si256(lo, _mm256_and_si256(shift, _mm256_set1_epi8(48)));
                let act = _mm256_loadu_si256(a.values.as_ptr().add(g * 32).cast());
                // Replicate the two scale bytes into the low/high groups
                // of eight pairs, then sign-extend in parallel.
                let index = _mm_add_epi8(
                    _mm_set1_epi8((2 * g) as i8),
                    _mm_set_epi64x(0x0101010101010101, 0),
                );
                let scales = _mm256_cvtepi8_epi16(_mm_shuffle_epi8(scale_bytes, index));
                let p = _mm256_maddubs_epi16(q, act);
                vals = _mm256_add_epi32(vals, _mm256_madd_epi16(p, scales));
            }
        }
        let sums = _mm256_sub_epi32(vals, correction);
        let d = decode_half([b[208], b[209]]);
        if TILED {
            scalar = (d * total(sums) as f32).mul_add(a.scale, scalar);
        } else {
            acc = _mm256_fmadd_ps(_mm256_set1_ps(d * a.scale), _mm256_cvtepi32_ps(sums), acc);
        }
    }
    if TILED { scalar } else { reduce(acc) }
}

#[cfg(test)]
mod tests {
    use super::super::{Kind, Packed32};
    #[test]
    fn q8_negative_extreme_and_unaligned_loads() {
        if !super::enabled() {
            return;
        }
        let x = Packed32::new(&[127.; 576]).unwrap();
        let y = Packed32::new(&[-127.; 576]).unwrap();
        let mut storage = vec![0x80u8; 34 * 18 + 1];
        let row = &mut storage[1..];
        for block in row.as_chunks_mut::<34>().0 {
            block[..2].copy_from_slice(&0x3c00u16.to_le_bytes());
        }
        for packed in [&x, &y] {
            assert_eq!(
                packed.dot(Kind::Q8_0, row).unwrap().to_bits(),
                packed.scalar(Kind::Q8_0, row, 34).unwrap().to_bits()
            );
        }
    }
}
