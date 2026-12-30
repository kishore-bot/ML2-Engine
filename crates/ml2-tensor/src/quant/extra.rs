//! Scalar reference projections for formats without a dedicated SIMD kernel:
//! F32/F16/BF16 weights, Q5_1, Q2_K and Q3_K.
//!
//! Every integer sum is exact. Float order is fixed and identical on every
//! target: eight interleaved lanes for the float formats (lane `i % 8`, folded
//! as `((0+4)+(2+6))+((1+5)+(3+7))`), and one fused multiply-add per block or
//! superblock, in block order, for the integer formats. There is no unsafe code
//! and no ISA dependent path, so results are bit-identical across machines.
use super::{Kind, decode_half, packed::Block};

#[path = "extra_lut.rs"]
mod lut;
#[allow(unused_imports, dead_code)]
pub(super) use lut::{lut_enabled, q2k_dot_lut, q3k_dot_lut};

fn half(b: &[u8], at: usize) -> f32 {
    decode_half([b[at], b[at + 1]])
}

/// Bytes per 32 weights of the formats handled by `block32`.
pub(super) fn block32_width(kind: Kind) -> Option<usize> {
    Some(match kind {
        Kind::F32 => 128,
        Kind::F16 | Kind::BF16 => 64,
        Kind::Q5_1 => 24,
        _ => return None,
    })
}

fn float_weight(kind: Kind, w: &[u8], i: usize) -> f32 {
    match kind {
        Kind::F32 => f32::from_le_bytes(w[4 * i..4 * i + 4].try_into().unwrap()),
        Kind::F16 => half(w, 2 * i),
        _ => f32::from_bits(u32::from(u16::from_le_bytes([w[2 * i], w[2 * i + 1]])) << 16),
    }
}

/// Q5_1 and unquantized weights against a Q8_0 activation row.
pub(super) fn block32(x: &[u8], kind: Kind, w: &[u8]) -> Result<f32, &'static str> {
    let width = block32_width(kind).ok_or("not a 32-channel block")?;
    if w.len() != x.len() / 34 * width {
        return Err("invalid packed row length");
    }
    let mut acc = 0f32;
    for (x, b) in x.as_chunks::<34>().0.iter().zip(w.chunks_exact(width)) {
        let dx = half(x, 0);
        let q = &x[2..];
        if kind == Kind::Q5_1 {
            let hi = u32::from_le_bytes(b[4..8].try_into().unwrap());
            let (mut dot, mut sum) = (0i32, 0i32);
            for (i, &xv) in q.iter().enumerate() {
                let lo = (b[8 + i % 16] >> (4 * (i / 16))) & 15;
                let v = i32::from(lo | (((hi >> i) & 1) as u8) << 4);
                dot += v * i32::from(xv as i8);
                sum += i32::from(xv as i8);
            }
            acc = (half(b, 0) * dx).mul_add(dot as f32, acc);
            acc = (half(b, 2) * dx).mul_add(sum as f32, acc);
        } else {
            let mut lane = [0f32; 8];
            for (i, &xv) in q.iter().enumerate() {
                lane[i % 8] = float_weight(kind, b, i).mul_add(f32::from(xv as i8), lane[i % 8]);
            }
            let [a, b, c, d, e, f, g, h] = lane;
            acc = dx.mul_add(((a + e) + (c + g)) + ((b + f) + (d + h)), acc);
        }
    }
    acc.is_finite().then_some(acc).ok_or("nonfinite projection")
}

/// Q2_K: 16 scale bytes, 64 bytes of 2-bit values, d at 80, dmin at 82.
fn q2(b: &[u8], i: usize) -> i32 {
    let (n, j, l) = (i / 128, i / 32 % 4, i % 32);
    i32::from((b[16 + 32 * n + l] >> (2 * j)) & 3)
}

/// Q3_K: six bit scales are split across 12 bytes, as in ggml's unpacking.
fn q3_scale(b: &[u8], g: usize) -> i32 {
    let s = &b[96..108];
    let low = if g < 8 { s[g] & 15 } else { s[g - 8] >> 4 };
    let high = (s[8 + g % 4] >> (2 * (g / 4))) & 3;
    i32::from(low | high << 4) - 32
}
/// Signed 3-bit value: two low bits plus a mask bit that is clear for -4.
fn q3(b: &[u8], i: usize) -> i32 {
    let (n, j, l) = (i / 128, i / 32 % 4, i % 32);
    let low = i32::from((b[32 + 32 * n + l] >> (2 * j)) & 3);
    low - if (b[l] >> (4 * n + j)) & 1 == 0 { 4 } else { 0 }
}

pub(super) fn decode(kind: Kind, b: &[u8], row: &mut [f32]) {
    match kind {
        Kind::BF16 => row[0] = float_weight(kind, b, 0),
        Kind::Q5_1 => {
            let (d, m) = (half(b, 0), half(b, 2));
            let hi = u32::from_le_bytes(b[4..8].try_into().unwrap());
            for (i, y) in row.iter_mut().enumerate() {
                let lo = (b[8 + i % 16] >> (4 * (i / 16))) & 15;
                *y = d * f32::from(lo | (((hi >> i) & 1) as u8) << 4) + m;
            }
        }
        Kind::Q2K => {
            let (d, dmin) = (half(b, 80), half(b, 82));
            for (i, y) in row.iter_mut().enumerate() {
                let sc = b[i / 16];
                *y = d * f32::from(sc & 15) * q2(b, i) as f32 - dmin * f32::from(sc >> 4);
            }
        }
        _ => {
            let d = half(b, 108);
            for (i, y) in row.iter_mut().enumerate() {
                *y = d * q3_scale(b, i / 16) as f32 * q3(b, i) as f32;
            }
        }
    }
}

/// Q2_K and Q3_K rows against a Q8_K activation.
pub(super) fn k(x: &[Block], kind: Kind, row: &[u8]) -> Result<f32, &'static str> {
    if lut::lut_enabled() {
        return if kind == Kind::Q2K {
            lut::q2k_blocks(x, row)
        } else {
            lut::q3k_blocks(x, row)
        };
    }
    let width = if kind == Kind::Q2K { 84 } else { 110 };
    if row.len() != x.len() * width {
        return Err("K width mismatch");
    }
    let mut acc = 0f32;
    for (a, b) in x.iter().zip(row.chunks_exact(width)) {
        if kind == Kind::Q2K {
            let (mut total, mut min) = (0i32, 0i32);
            for g in 0..16 {
                let sc = b[g];
                let sum: i32 = (16 * g..16 * g + 16)
                    .map(|i| q2(b, i) * i32::from(a.values[i]))
                    .sum();
                total += i32::from(sc & 15) * sum;
                min += i32::from(sc >> 4) * i32::from(a.halves[g]);
            }
            acc = (half(b, 80) * a.scale).mul_add(total as f32, acc);
            acc = (-(half(b, 82) * a.scale)).mul_add(min as f32, acc);
        } else {
            let total: i32 = (0..16)
                .map(|g| {
                    let sum: i32 = (16 * g..16 * g + 16)
                        .map(|i| q3(b, i) * i32::from(a.values[i]))
                        .sum();
                    q3_scale(b, g) * sum
                })
                .sum();
            acc = (half(b, 108) * a.scale).mul_add(total as f32, acc);
        }
    }
    acc.is_finite().then_some(acc).ok_or("nonfinite K dot")
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::quant::{Packed32, PackedK, decode as decode_row};

    fn bytes(n: usize, seed: u32) -> Vec<u8> {
        let mut s = seed;
        (0..n)
            .map(|_| {
                s = s.wrapping_mul(1664525).wrapping_add(1013904223);
                (s >> 24) as u8
            })
            .collect()
    }
    fn acts(n: usize, seed: u32) -> Vec<f32> {
        bytes(n, seed)
            .iter()
            .map(|&b| (f32::from(b) - 128.) / 37.)
            .collect()
    }
    /// Set the f16 scale fields of generated blocks to small finite values.
    fn fix(row: &mut [u8], width: usize, fields: &[usize]) {
        for (n, b) in row.chunks_exact_mut(width).enumerate() {
            for (k, &f) in fields.iter().enumerate() {
                b[f..f + 2].copy_from_slice(&(0x2c00u16 + (13 * n + 7 * k) as u16).to_le_bytes());
            }
        }
    }
    /// The oracle: dequantize the weights, then dot with the dequantized
    /// activation in f64. Returns the result and the sum of |terms|.
    fn oracle(kind: Kind, w: &[u8], act: impl Fn(usize) -> f32, cols: usize) -> (f64, f64) {
        let mut row = vec![0f32; cols];
        decode_row(kind, w, &mut row).unwrap();
        row.iter().enumerate().fold((0., 0.), |(s, m), (i, &v)| {
            let t = f64::from(v) * f64::from(act(i));
            (s + t, m + t.abs())
        })
    }

    #[test]
    fn hand_built_blocks_decode_to_known_values() {
        let mut out = [0f32; 256];
        // Q2_K: every value 3, scale 1, min 2, d = dmin = 1 -> 1*1*3 - 1*2.
        let mut b = vec![0u8; 84];
        b[..16].fill(0x21);
        b[16..80].fill(0xff);
        b[80..82].copy_from_slice(&0x3c00u16.to_le_bytes());
        b[82..84].copy_from_slice(&0x3c00u16.to_le_bytes());
        decode_row(Kind::Q2K, &b, &mut out).unwrap();
        assert!(out.iter().all(|&v| v == 1.));
        // Q3_K: low bits 3, mask clear (-4) -> -1; scale 1 - 32 = -31.
        let mut b = vec![0u8; 110];
        b[96..104].fill(0x11);
        b[32..96].fill(0xff);
        b[108..110].copy_from_slice(&0x3c00u16.to_le_bytes());
        decode_row(Kind::Q3K, &b, &mut out).unwrap();
        assert!(out.iter().all(|&v| v == 31.));
        b[..32].fill(0xff);
        decode_row(Kind::Q3K, &b, &mut out).unwrap();
        assert!(out.iter().all(|&v| v == -93.));
        // High scale bits come from bytes 104..108: group 15 gets 3 << 4.
        b[104..108].fill(0xc0);
        decode_row(Kind::Q3K, &b, &mut out).unwrap();
        assert_eq!(out[255], 51.);
        assert_eq!(out[0], -93.);
        // Q5_1: d=2, m=1, all high bits set, nibbles 0xF -> 2 * 31 + 1.
        let mut b = vec![0u8; 24];
        b[..2].copy_from_slice(&0x4000u16.to_le_bytes());
        b[2..4].copy_from_slice(&0x3c00u16.to_le_bytes());
        b[4..8].fill(0xff);
        b[8..].fill(0xff);
        let mut o = [0f32; 32];
        decode_row(Kind::Q5_1, &b, &mut o).unwrap();
        assert!(o.iter().all(|&v| v == 63.));
        // BF16 is the top half of an f32.
        let mut o = [0f32; 2];
        decode_row(Kind::BF16, &[0x80, 0x3f, 0x20, 0xc0], &mut o).unwrap();
        assert_eq!(o, [1., -2.5]);
    }

    fn check_block32(kind: Kind, width: usize, cols: usize) {
        for seed in 1..6 {
            let mut w = bytes(cols / 32 * width, seed);
            match kind {
                Kind::Q5_1 => fix(&mut w, 24, &[0, 2]),
                Kind::F16 => (1..w.len())
                    .step_by(2)
                    .for_each(|i| w[i] = 0x2c | (w[i] & 3)),
                Kind::F32 => (3..w.len()).step_by(4).for_each(|i| w[i] = 0x3c),
                _ => (1..w.len()).step_by(2).for_each(|i| w[i] &= 0x3f),
            }
            let x = acts(cols, seed + 100);
            let p = Packed32::new(&x).unwrap();
            let got = p.dot(kind, &w).unwrap();
            // Activation as actually quantized.
            let q: Vec<f32> =
                p.0.as_chunks::<34>()
                    .0
                    .iter()
                    .flat_map(|b| {
                        let d = half(b, 0);
                        b[2..].iter().map(move |&v| d * f32::from(v as i8))
                    })
                    .collect();
            let (want, mag) = oracle(kind, &w, |i| q[i], cols);
            assert!(
                (f64::from(got) - want).abs() <= 1e-4 * mag.max(1e-3),
                "{kind:?} {got} {want}"
            );
            // Repeatable, and token tiles agree bit for bit with single dots.
            assert_eq!(got.to_bits(), p.dot(kind, &w).unwrap().to_bits());
            let mut out = [0.; 1];
            Packed32::dot_tokens(std::slice::from_ref(&p), kind, &w, &mut out).unwrap();
            assert_eq!(out[0].to_bits(), got.to_bits());
            assert!(p.dot(kind, &w[1..]).is_err());
        }
    }
    #[test]
    fn block32_formats_match_dequantized_oracle() {
        for (kind, width) in [
            (Kind::Q5_1, 24),
            (Kind::F16, 64),
            (Kind::BF16, 64),
            (Kind::F32, 128),
        ] {
            check_block32(kind, width, 96);
        }
    }

    #[test]
    fn k_formats_match_dequantized_oracle_and_tiles() {
        for (kind, width, fields) in [(Kind::Q2K, 84, &[80, 82][..]), (Kind::Q3K, 110, &[108][..])]
        {
            for seed in 1..6 {
                let mut w = bytes(2 * width, seed);
                fix(&mut w, width, fields);
                let x = acts(512, seed + 50);
                let p = PackedK::new(&x).unwrap();
                let got = p.dot(kind, &w).unwrap();
                let q: Vec<f32> = p
                    .blocks()
                    .iter()
                    .flat_map(|b| b.values.iter().map(move |&v| b.scale * f32::from(v)))
                    .collect();
                let (want, mag) = oracle(kind, &w, |i| q[i], 512);
                assert!(
                    (f64::from(got) - want).abs() <= 1e-4 * mag.max(1e-3),
                    "{kind:?} {got} {want}"
                );
                assert!(p.dot(kind, &w[1..]).is_err());
                // dot_tile over several rows and tokens equals single dots.
                let tokens: Vec<PackedK> = (0..3)
                    .map(|t| PackedK::new(&acts(512, seed + t)).unwrap())
                    .collect();
                let mut rows = w.clone();
                let mut more = bytes(2 * width, seed + 9);
                fix(&mut more, width, fields);
                rows.extend(more);
                let mut seen = 0;
                PackedK::dot_tile(&tokens, kind, &rows, 2 * width, |r, s| {
                    for (t, v) in s.iter().enumerate() {
                        assert_eq!(
                            v.to_bits(),
                            tokens[t]
                                .dot(kind, &rows[r * 2 * width..][..2 * width])
                                .unwrap()
                                .to_bits()
                        );
                    }
                    seen += 1;
                })
                .unwrap();
                assert_eq!(seen, 2);
            }
        }
    }

    #[test]
    fn nonfinite_scales_and_bad_lengths_are_errors() {
        let x = Packed32::new(&[1.; 32]).unwrap();
        let mut w = vec![0u8; 24];
        w[1] = 0x7c; // infinite d
        assert!(x.dot(Kind::Q5_1, &w).is_err());
        assert!(decode_row(Kind::Q5_1, &w, &mut [0.; 32]).is_err());
        let k = PackedK::new(&[1.; 256]).unwrap();
        let mut w = vec![0u8; 84];
        w[81] = 0x7c;
        assert!(k.dot(Kind::Q2K, &w).is_err());
        assert!(decode_row(Kind::Q2K, &w, &mut [0.; 256]).is_err());
        assert!(k.dot(Kind::Q3K, &[0; 84]).is_err());
        assert!(decode_row(Kind::Q3K, &[0; 110], &mut [0.; 128]).is_err());
    }
}
