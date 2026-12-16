//! T-MAC-inspired decode: four one-bit selections over each group of
//! four Q8 activations. Preserve the GGUF Q4_K group affine correction.
//! Only one block of tables (2 KiB) lives on a worker stack at a time.
use super::{PackedK, decode_half};
use crate::quant::scale_min;

type Table = [[i16; 16]; 64];

fn table(x: &[i8; 256]) -> Table {
    let mut sums = [[0i16; 16]; 64];
    for (chunk, t) in x.as_chunks::<4>().0.iter().zip(&mut sums) {
        for mask in 1..16usize {
            let last = mask.trailing_zeros() as usize;
            t[mask] = t[mask & (mask - 1)] + i16::from(chunk[last]);
        }
    }
    sums
}
#[inline]
fn dot4(t: &[i16; 16], q: u32) -> i32 {
    let selection = |v: u32| {
        // Move bit 0 of each little-endian byte into four adjacent bits.
        let index = ((v & 1) | ((v >> 7) & 2) | ((v >> 14) & 4) | ((v >> 21) & 8)) as usize;
        i32::from(t[index])
    };
    selection(q) + (selection(q >> 1) << 1) + (selection(q >> 2) << 2) + (selection(q >> 3) << 3)
}

impl PackedK {
    pub(in crate::quant) fn lut_enabled(&self) -> bool {
        static LUT: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        !self.gemm && *LUT.get_or_init(|| std::env::var_os("ML2_TMAC").is_some_and(|v| v == "1"))
    }
    pub(in crate::quant) fn lut_rows(
        &self,
        rows: &[u8],
        stride: usize,
        mut consume: impl FnMut(usize, f32),
    ) -> Result<(), &'static str> {
        if stride != self.count * 144 || !rows.len().is_multiple_of(stride) {
            return Err("invalid LUT matrix");
        }
        let baseline = super::arm_reference();
        const ROWS: usize = 32;
        let n = rows.len() / stride;
        for first in (0..n).step_by(ROWS) {
            let take = (n - first).min(ROWS);
            crate::dispatch::record(crate::gguf::Kind::Q4K, "lut", take, 1, stride);
            let mut acc = [0f32; ROWS];
            let mut offset = [0f32; ROWS];
            for (b, x) in self.blocks().iter().enumerate() {
                let lut = table(&x.values);
                for r in 0..take {
                    let i = (first + r) * stride + b * 144;
                    let w = &rows[i..i + 144];
                    let mut sum = 0i32;
                    let mut bias = 0i32;
                    for g in 0..8 {
                        let (sc, m) = scale_min(&w[4..16], g);
                        let j = 16 + 32 * (g / 2);
                        let mut products = 0;
                        for (q, t) in w[j..j + 32]
                            .as_chunks::<4>()
                            .0
                            .iter()
                            .zip(&lut[g * 8..g * 8 + 8])
                        {
                            products += dot4(t, u32::from_le_bytes(*q) >> (4 * (g % 2)));
                        }
                        sum += i32::from(sc) * products;
                        bias += i32::from(m) * x.sums[g];
                    }
                    let d = decode_half([w[0], w[1]]) * x.scale;
                    let m = decode_half([w[2], w[3]]) * x.scale;
                    if baseline {
                        acc[r] = super::reference_affine(true, acc[r], d, m, sum, bias);
                    } else {
                        acc[r] = d.mul_add(sum as f32, acc[r]);
                        offset[r] = m.mul_add(bias as f32, offset[r]);
                    }
                }
            }
            for r in 0..take {
                let value = acc[r] - offset[r];
                if !value.is_finite() {
                    return Err("nonfinite LUT dot");
                }
                consume(first + r, value);
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::gguf::Kind;
    #[test]
    fn all_weight_nibbles_and_signed_inputs() {
        let mut x = [0i8; 256];
        x[..4].copy_from_slice(&[-127, 46, -12, 127]);
        let t = table(&x);
        for bits in 0..65536u32 {
            let q: [u8; 4] = std::array::from_fn(|i| ((bits >> (i * 4)) & 15) as u8);
            let expected = q
                .iter()
                .zip(x.iter())
                .map(|(&w, &v)| i32::from(w) * i32::from(v))
                .sum::<i32>();
            assert_eq!(dot4(&t[0], u32::from_le_bytes(q)), expected);
        }
    }
    #[test]
    fn multiple_blocks_and_odd_rows_match_packed_cpu() {
        let x = PackedK::new(
            &(0..768)
                .map(|i| ((i * 83) % 307) as f32 - 151.)
                .collect::<Vec<_>>(),
        )
        .unwrap();
        let mut w: Vec<u8> = (0..144 * 3 * 35)
            .map(|i| ((37 * i + 7) ^ (i / 23)) as u8)
            .collect();
        for (i, b) in w.as_chunks_mut::<144>().0.iter_mut().enumerate() {
            b[..4].copy_from_slice(&[i as u8, 0x35, 0x77, 0x2d]);
        }
        let mut seen = 0;
        x.lut_rows(&w, 432, |i, y| {
            assert_eq!(i, seen);
            let expected = x.dot_inner(Kind::Q4K, &w[i * 432..][..432], false).unwrap();
            assert_eq!(y.to_bits(), expected.to_bits());
            seen += 1;
        })
        .unwrap();
        assert_eq!(seen, 35);
        assert!(x.lut_rows(&w[..w.len() - 1], 432, |_, _| {}).is_err());
    }
}
