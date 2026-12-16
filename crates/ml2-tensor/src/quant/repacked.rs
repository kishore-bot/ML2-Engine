//! Decode-only Q5_0 expansion. Each panel holds four adjacent rows at the
//! same input offset, sharing a single Q8 activation load and scale decode.
use super::{Packed32, decode_half};

const ROWS: usize = 4;
const BLOCK: usize = 22;
#[repr(C, align(16))]
#[derive(Default)]
struct Panel {
    weights: [[i8; 32]; ROWS],
    scales: [f32; ROWS],
}

pub struct Matrix {
    panels: Vec<Panel>,
    rows: usize,
    blocks: usize,
}

impl Matrix {
    /// Includes padding of the last row group. Reject dimensions that cannot
    /// describe a complete input or an addressable Vec allocation.
    pub fn required(rows: usize, stride: usize) -> Option<usize> {
        if rows == 0 || stride == 0 || !stride.is_multiple_of(BLOCK) {
            return None;
        }
        let bytes = rows
            .div_ceil(ROWS)
            .checked_mul(stride / BLOCK)?
            .checked_mul(size_of::<Panel>())?;
        (bytes <= isize::MAX as usize).then_some(bytes)
    }

    pub fn new(data: &[u8], stride: usize) -> Result<Self, &'static str> {
        if stride == 0 || !data.len().is_multiple_of(stride) {
            return Err("invalid Q5 matrix length");
        }
        let rows = data.len() / stride;
        let blocks = stride / BLOCK;
        let bytes = Self::required(rows, stride).ok_or("invalid Q5 matrix dimensions")?;
        let mut panels = Vec::new();
        panels
            .try_reserve_exact(bytes / size_of::<Panel>())
            .map_err(|_| "Q5 panel allocation failed")?;
        for first in (0..rows).step_by(ROWS) {
            let active = (rows - first).min(ROWS);
            for b in 0..blocks {
                let mut panel = Panel::default();
                for r in 0..active {
                    let at = (first + r) * stride + b * BLOCK;
                    let w = &data[at..at + BLOCK];
                    let scale = decode_half([w[0], w[1]]);
                    if !scale.is_finite() {
                        return Err("nonfinite Q5 scale");
                    }
                    panel.scales[r] = scale;
                    let hi = u32::from_le_bytes(w[2..6].try_into().unwrap());
                    for (i, v) in panel.weights[r].iter_mut().enumerate() {
                        let low = (w[6 + i % 16] >> (4 * (i / 16))) & 15;
                        *v = (low | (((hi >> i) & 1) as u8) << 4) as i8 - 16;
                    }
                }
                panels.push(panel);
            }
        }
        Ok(Self {
            panels,
            rows,
            blocks,
        })
    }

    /// Output indices are relative to first. Adjacent parallel jobs can
    /// independently consume unaligned tails without writing each other's rows.
    pub fn dot_rows(
        &self,
        x: &Packed32,
        first: usize,
        count: usize,
        mut consume: impl FnMut(usize, f32),
    ) -> Result<(), &'static str> {
        let (xs, tail) = x.0.as_chunks::<34>();
        if xs.len() != self.blocks
            || !tail.is_empty()
            || first > self.rows
            || count > self.rows - first
        {
            return Err("invalid repacked projection range or width");
        }
        if count == 0 {
            return Ok(());
        }
        let end = first + count;
        #[cfg(target_arch = "x86_64")]
        let simd = super::x86::enabled();
        #[cfg(all(target_arch = "aarch64", target_endian = "little"))]
        let neon = std::arch::is_aarch64_feature_detected!("neon");
        #[cfg(all(target_arch = "aarch64", target_endian = "little"))]
        let dot = neon && std::arch::is_aarch64_feature_detected!("dotprod");
        #[cfg(target_arch = "x86_64")]
        let path = if simd { "avx2_panel" } else { "scalar_panel" };
        #[cfg(all(target_arch = "aarch64", target_endian = "little"))]
        let path = if dot {
            "dotprod_panel"
        } else if neon {
            "neon_panel"
        } else {
            "scalar_panel"
        };
        #[cfg(not(any(
            target_arch = "x86_64",
            all(target_arch = "aarch64", target_endian = "little")
        )))]
        let path = "scalar_panel";
        for index in first / ROWS..end.div_ceil(ROWS) {
            crate::dispatch::record(
                crate::gguf::Kind::Q5_0,
                path,
                ROWS,
                1,
                self.blocks * size_of::<Panel>() / ROWS,
            );
            let base = index * ROWS;
            let panels = &self.panels[index * self.blocks..(index + 1) * self.blocks];
            #[cfg(target_arch = "x86_64")]
            let scores = if simd {
                // SAFETY: enabled checked AVX2 and FMA; blocks are fixed arrays.
                unsafe { avx2(xs, panels) }
            } else {
                scalar(xs, panels)
            };
            #[cfg(all(target_arch = "aarch64", target_endian = "little"))]
            let scores = if dot {
                // SAFETY: both CPU features were detected before the panel loop.
                unsafe { sdot_panel(xs, panels) }
            } else if neon {
                // SAFETY: this variant only needs NEON.
                unsafe { neon_panel(xs, panels) }
            } else {
                scalar(xs, panels)
            };
            #[cfg(not(any(
                target_arch = "x86_64",
                all(target_arch = "aarch64", target_endian = "little")
            )))]
            let scores = scalar(xs, panels);
            for (r, score) in scores
                .into_iter()
                .enumerate()
                .take((end - base).min(ROWS))
                .skip(first.saturating_sub(base))
            {
                if !score.is_finite() {
                    return Err("nonfinite projection");
                }
                consume(base + r - first, score);
            }
        }
        Ok(())
    }
}

#[inline]
fn reduce([a, b, c, d, e, f, g, h]: [f32; 8]) -> f32 {
    ((a + e) + (c + g)) + ((b + f) + (d + h))
}

fn scalar(xs: &[[u8; 34]], panels: &[Panel]) -> [f32; ROWS] {
    let mut sums = [[0.; 8]; ROWS];
    for (x, p) in xs.iter().zip(panels) {
        let d = decode_half([x[0], x[1]]);
        for (r, sum) in sums.iter_mut().enumerate() {
            let scale = d * p.scales[r];
            for (i, lane) in sum.iter_mut().enumerate() {
                let mut dot = 0i32;
                for j in 4 * i..4 * i + 4 {
                    dot += i32::from(x[j + 2] as i8) * i32::from(p.weights[r][j]);
                }
                *lane = scale.mul_add(dot as f32, *lane);
            }
        }
    }
    sums.map(reduce)
}

// Four signed Q5 rows share the two Q8 loads and scale conversion. Keep
// eight independent FMA lanes per row to match the non-repacked dot.
#[cfg(all(target_arch = "aarch64", target_endian = "little"))]
#[inline(always)]
unsafe fn arm_panel<const SDOT: bool>(xs: &[[u8; 34]], panels: &[Panel]) -> [f32; ROWS] {
    use super::arm::integer_dot;
    use std::arch::aarch64::*;
    // SAFETY: called from the corresponding feature wrapper. Each Q8 block
    // holds a two-byte scale and 32 activations. Panel rows hold 32 weights.
    unsafe {
        let mut acc = [[vdupq_n_f32(0.); 2]; ROWS];
        for (x, panel) in xs.iter().zip(panels) {
            let d = decode_half([x[0], x[1]]);
            let a = vld1q_s8(x.as_ptr().add(2).cast());
            let b = vld1q_s8(x.as_ptr().add(18).cast());
            for (i, [lo, hi]) in acc.iter_mut().enumerate() {
                let w = panel.weights[i].as_ptr();
                let scale = d * panel.scales[i];
                let left = integer_dot::<SDOT>(vld1q_s8(w), a);
                let right = integer_dot::<SDOT>(vld1q_s8(w.add(16)), b);
                *lo = vfmaq_n_f32(*lo, vcvtq_f32_s32(left), scale);
                *hi = vfmaq_n_f32(*hi, vcvtq_f32_s32(right), scale);
            }
        }
        acc.map(|lanes| super::arm::reduce(lanes))
    }
}

#[cfg(all(target_arch = "aarch64", target_endian = "little"))]
#[target_feature(enable = "neon")]
unsafe fn neon_panel(xs: &[[u8; 34]], panels: &[Panel]) -> [f32; ROWS] {
    unsafe { arm_panel::<false>(xs, panels) }
}

#[cfg(all(target_arch = "aarch64", target_endian = "little"))]
#[target_feature(enable = "neon,dotprod")]
unsafe fn sdot_panel(xs: &[[u8; 34]], panels: &[Panel]) -> [f32; ROWS] {
    unsafe { arm_panel::<true>(xs, panels) }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn avx2(xs: &[[u8; 34]], panels: &[Panel]) -> [f32; ROWS] {
    use std::arch::x86_64::*;
    let mut sums = [_mm256_setzero_ps(); ROWS];
    for (x, p) in xs.iter().zip(panels) {
        // SAFETY: each activation contains two scale bytes followed by 32 values.
        let a = unsafe { _mm256_loadu_si256(x.as_ptr().add(2).cast()) };
        let abs = _mm256_abs_epi8(a);
        let scale = decode_half([x[0], x[1]]);
        for (r, sum) in sums.iter_mut().enumerate() {
            // SAFETY: each row holds exactly 32 signed bytes, no alignment assumed.
            let w = unsafe { _mm256_loadu_si256(p.weights[r].as_ptr().cast()) };
            // Moving signs onto Q5 values is exact, even for -16. Pair sums
            // are bounded by 2*128*16, so maddubs never saturates.
            let pairs = _mm256_maddubs_epi16(abs, _mm256_sign_epi8(w, a));
            let lanes = _mm256_madd_epi16(pairs, _mm256_set1_epi16(1));
            *sum = _mm256_fmadd_ps(
                _mm256_set1_ps(scale * p.scales[r]),
                _mm256_cvtepi32_ps(lanes),
                *sum,
            );
        }
    }
    sums.map(|v| {
        // SAFETY: an AVX float register holds eight f32 lanes in order.
        reduce(unsafe { std::mem::transmute::<__m256, [f32; 8]>(v) })
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::gguf::Kind;

    #[test]
    fn panels_match_scalar_bits_for_partial_ranges() {
        for blocks in [1, 3, 48] {
            let rows = 11;
            let stride = blocks * 22;
            let mut data: Vec<_> = (0..stride * rows).map(|i| (i * 193 + 17) as u8).collect();
            for (i, block) in data.as_chunks_mut::<22>().0.iter_mut().enumerate() {
                let scale = [0x1234u16, 0xb76a, 0x0001, 0x35ff][i % 4];
                block[..2].copy_from_slice(&scale.to_le_bytes());
            }
            let v: Vec<_> = (0..blocks * 32)
                .map(|i| ((i * 31) % 255) as f32 - 127.)
                .collect();
            let x = Packed32::new(&v).unwrap();
            let expected: Vec<_> = data
                .chunks_exact(stride)
                .map(|row| x.scalar(Kind::Q5_0, row, 22).unwrap().to_bits())
                .collect();
            let matrix = Matrix::new(&data, stride).unwrap();
            assert_eq!(Matrix::required(rows, stride), Some(3 * blocks * 144));
            let reference: Vec<_> = matrix
                .panels
                .chunks_exact(blocks)
                .flat_map(|ps| scalar(x.0.as_chunks::<34>().0, ps))
                .take(rows)
                .map(f32::to_bits)
                .collect();
            assert_eq!(reference, expected);
            for first in 0..=rows {
                for count in 0..=rows - first {
                    let mut got = Vec::new();
                    matrix
                        .dot_rows(&x, first, count, |i, y| {
                            assert_eq!(i, got.len());
                            got.push(y.to_bits());
                        })
                        .unwrap();
                    assert_eq!(got, expected[first..first + count]);
                }
            }
        }
    }

    #[cfg(all(target_arch = "aarch64", target_endian = "little"))]
    #[test]
    fn arm_panels_preserve_signed_activations_and_fused_lanes() {
        if !std::arch::is_aarch64_feature_detected!("neon") {
            return;
        }
        let mut xs = [[0u8; 34]; 7];
        let mut panels: [Panel; 7] = std::array::from_fn(|_| Panel::default());
        for (i, (x, p)) in xs.iter_mut().zip(&mut panels).enumerate() {
            x[..2].copy_from_slice(&(0x321au16 + i as u16).to_le_bytes());
            for (j, v) in x[2..].iter_mut().enumerate() {
                *v = [128, 127, 0, 255, 19, 31, 240][(i + j) % 7];
            }
            p.scales = [0.0003, -9.511, 1.0, -0.0];
            for (r, weights) in p.weights.iter_mut().enumerate() {
                for (j, weight) in weights.iter_mut().enumerate() {
                    *weight = ((i + 7 * j + 13 * r) % 32) as i8 - 16;
                }
            }
        }
        let expected = scalar(&xs, &panels).map(f32::to_bits);
        // SAFETY: the features for each call are explicitly checked.
        unsafe {
            assert_eq!(neon_panel(&xs, &panels).map(f32::to_bits), expected);
            if std::arch::is_aarch64_feature_detected!("dotprod") {
                assert_eq!(sdot_panel(&xs, &panels).map(f32::to_bits), expected);
            }
        }
    }

    #[test]
    fn rejects_bad_shapes_scales_and_ranges_before_output() {
        assert_eq!(Matrix::required(usize::MAX, 22), None);
        assert_eq!(Matrix::required(1, 0), None);
        assert_eq!(Matrix::required(0, 22), None);
        assert!(Matrix::new(&[0; 21], 22).is_err());
        assert!(Matrix::new(&[0; 21], 21).is_err());
        let mut data = [0; 22];
        data[..2].copy_from_slice(&0x7c00u16.to_le_bytes());
        assert!(Matrix::new(&data, 22).is_err());
        let m = Matrix::new(&[0; 22], 22).unwrap();
        for (width, first, count) in [
            (64, 0, 1),
            (32, 1, 1),
            (32, usize::MAX, 1),
            (32, 0, usize::MAX),
        ] {
            let x = Packed32::new(&vec![1.; width]).unwrap();
            assert!(m.dot_rows(&x, first, count, |_, _| panic!()).is_err());
        }
    }
}
