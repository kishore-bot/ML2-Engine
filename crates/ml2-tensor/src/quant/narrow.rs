//! IQ4 codebook and affine Q4_1 projections without expanded weight matrices.
use super::{Kind, decode_half, packed::Block};
const TABLE: [i8; 16] = [
    -127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113,
];

fn scale(b: &[u8], g: usize) -> i32 {
    let high = u16::from_le_bytes([b[2], b[3]]) >> (2 * g);
    let low = b[4 + g / 2] >> (4 * (g % 2));
    i32::from(low & 15) + 16 * i32::from(high & 3) - 32
}
fn half(b: &[u8]) -> f32 {
    decode_half([b[0], b[1]])
}
fn value(q: &[u8], i: usize, affine: bool) -> i32 {
    let idx = (q[i % 16] >> (4 * (i / 16))) & 15;
    if affine {
        i32::from(idx)
    } else {
        i32::from(TABLE[idx as usize])
    }
}
pub(super) fn decode(kind: Kind, b: &[u8], row: &mut [f32]) {
    let affine = kind == Kind::Q4_1;
    let bias = if affine { half(&b[2..]) } else { 0. };
    for (g, dst) in row.as_chunks_mut::<32>().0.iter_mut().enumerate() {
        let (d, q) = if kind == Kind::IQ4XS {
            (half(b) * scale(b, g) as f32, &b[8 + 16 * g..])
        } else {
            (half(b), &b[if affine { 4 } else { 2 }..])
        };
        for (i, v) in dst.iter_mut().enumerate() {
            *v = d * value(q, i, affine) as f32 + bias;
        }
    }
}
#[inline]
fn scalar(q: &[u8], x: &[u8], affine: bool) -> i32 {
    (0..32)
        .map(|i| value(q, i, affine) * i32::from(x[i] as i8))
        .sum()
}

// Width checks at the dot entry points guarantee one 16-byte nibble array
// for each pair of 16-byte activation vectors. TBL never gathers from RAM.
#[cfg(all(target_arch = "aarch64", target_endian = "little"))]
#[inline(always)]
unsafe fn neon<const SDOT: bool>(q: &[u8; 16], x: &[u8; 32], affine: bool) -> i32 {
    use super::arm::integer_dot;
    use std::arch::aarch64::*;
    // SAFETY: array lengths cover each vector load. The caller detects
    // NEON and also DOTPROD before entering the SDOT specialization.
    unsafe {
        let packed = vld1q_u8(q.as_ptr());
        let lo = vandq_u8(packed, vdupq_n_u8(15));
        let hi = vshrq_n_u8::<4>(packed);
        let (lo, hi) = if affine {
            (vreinterpretq_s8_u8(lo), vreinterpretq_s8_u8(hi))
        } else {
            let table = vld1q_s8(TABLE.as_ptr());
            (vqtbl1q_s8(table, lo), vqtbl1q_s8(table, hi))
        };
        let a = integer_dot::<SDOT>(lo, vld1q_s8(x.as_ptr().cast()));
        let b = integer_dot::<SDOT>(hi, vld1q_s8(x.as_ptr().add(16).cast()));
        vaddvq_s32(vaddq_s32(a, b))
    }
}

#[cfg(all(target_arch = "aarch64", target_endian = "little"))]
#[target_feature(enable = "neon,dotprod")]
unsafe fn sdot(q: &[u8; 16], x: &[u8; 32], affine: bool) -> i32 {
    // SAFETY: both required features are enabled at this entry point.
    unsafe { neon::<true>(q, x, affine) }
}

#[inline]
pub(super) fn path() -> &'static str {
    #[cfg(all(target_arch = "aarch64", target_endian = "little"))]
    if crate::arm_isa::capabilities().neon {
        return crate::dispatch::arm_dot();
    }
    "scalar"
}

#[inline]
fn group(q: &[u8], x: &[u8; 32], affine: bool) -> i32 {
    #[cfg(all(target_arch = "aarch64", target_endian = "little"))]
    if crate::arm_isa::capabilities().neon {
        let q = q.first_chunk::<16>().expect("validated packed block");
        // SAFETY: ISA checks select either the signed dot or widening path.
        return unsafe {
            if crate::arm_isa::capabilities().dotprod {
                sdot(q, x, affine)
            } else {
                neon::<false>(q, x, affine)
            }
        };
    }
    scalar(q, x, affine)
}
pub(super) fn small(x: &[u8], kind: Kind, w: &[u8], width: usize) -> Result<f32, &'static str> {
    let affine = kind == Kind::Q4_1;
    let mut acc = 0f32;
    for (x, b) in x.as_chunks::<34>().0.iter().zip(w.chunks_exact(width)) {
        let dot = group(&b[width - 16..], x.last_chunk::<32>().unwrap(), affine);
        acc = (half(b) * half(x)).mul_add(dot as f32, acc);
        if affine {
            let sum: i32 = x[2..].iter().map(|&v| i32::from(v as i8)).sum();
            acc = (half(&b[2..]) * half(x)).mul_add(sum as f32, acc);
        }
    }
    acc.is_finite().then_some(acc).ok_or("nonfinite projection")
}
pub(super) fn xs(x: &[Block], row: &[u8]) -> Result<f32, &'static str> {
    let mut acc = 0f32;
    for (x, b) in x.iter().zip(row.as_chunks::<136>().0) {
        let mut total = 0;
        for g in 0..8 {
            total += scale(b, g)
                * group(
                    &b[8 + 16 * g..],
                    &x.values.as_chunks::<32>().0[g].map(|v| v as u8),
                    false,
                );
        }
        acc = (half(b) * x.scale).mul_add(total as f32, acc);
    }
    acc.is_finite().then_some(acc).ok_or("nonfinite projection")
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::quant::{Packed32, PackedK};

    #[test]
    fn all_codes_and_signed_extremes_match_reference() {
        let xs = std::array::from_fn(|i| (i * 79 + 128) as u8);
        let q: [u8; 16] = std::array::from_fn(|i| (i + 16 * (15 - i)) as u8);
        for affine in [false, true] {
            assert_eq!(group(&q, &xs, affine), scalar(&q, &xs, affine));
        }
    }

    #[test]
    fn signed_six_bit_group_scales_and_packed_dot() {
        let mut row = [0u8; 136];
        row[1] = 0x3c;
        row[2..4].fill(0xe4);
        row[4..8].fill(0xf0);
        row[8..].fill(0xf0);
        let mut out = [0.; 256];
        crate::quant::decode(Kind::IQ4XS, &row, &mut out).unwrap();
        for (g, expected) in [-32, -1, 0, 31, -32, -1, 0, 31].into_iter().enumerate() {
            assert_eq!(out[32 * g], (-127 * expected) as f32);
            assert_eq!(out[32 * g + 31], (113 * expected) as f32);
        }
        let x = PackedK::new(&[1.; 256]).unwrap();
        let y = x.dot(Kind::IQ4XS, &row).unwrap();
        assert!((y - out.iter().sum::<f32>()).abs() < 0.1);
        assert!(x.dot(Kind::IQ4XS, &row[1..]).is_err());
    }

    #[test]
    fn affine_and_nonlinear_small_blocks_are_distinct() {
        let mut w = [0u8; 20];
        w[1] = 0x3c;
        w[3] = 0xbc;
        w[4..].fill(0xf0);
        let x = Packed32::new(&[1.; 32]).unwrap();
        for (kind, n, expected) in [(Kind::Q4_1, 20, 208.), (Kind::IQ4NL, 18, -224.)] {
            let row = &w[..n];
            let mut values = [0.; 32];
            crate::quant::decode(kind, row, &mut values).unwrap();
            assert_eq!(values.iter().sum::<f32>(), expected);
            assert!((x.dot(kind, row).unwrap() - expected).abs() < 0.1);
            assert!(x.dot(kind, &row[1..]).is_err());
            w[2..].fill(0xf0);
        }
    }
}
