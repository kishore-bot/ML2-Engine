//! Checked row-major CPU operations. Quantized weights use GGUF Q4_0 blocks.
use crate::q8;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Shape {
    rows: usize,
    cols: usize,
}
impl Shape {
    pub fn new(rows: usize, cols: usize) -> Result<Self, &'static str> {
        if rows == 0 || cols == 0 || rows.checked_mul(cols).is_none() {
            return Err("invalid matrix dimensions");
        }
        Ok(Self { rows, cols })
    }
    pub fn elements(self) -> usize {
        self.rows * self.cols
    }
    pub fn bytes(self, block_bytes: usize) -> Result<usize, &'static str> {
        if !self.cols.is_multiple_of(32) || block_bytes == 0 {
            return Err("expected rows of whole quantization blocks");
        }
        (self.elements() / 32)
            .checked_mul(block_bytes)
            .ok_or("block byte overflow")
    }
}

/// Compute X times W transpose without allocating an intermediate transpose.
pub fn linear(x: &[f32], shape: Shape, w: &[f32], out: &mut [f32]) -> Result<(), &'static str> {
    let n = w.len() / shape.cols;
    if x.len() != shape.elements()
        || !w.len().is_multiple_of(shape.cols)
        || Shape::new(shape.rows, n)?.elements() != out.len()
    {
        return Err("linear shape mismatch");
    }
    // Reuse one weight row across four prompt tokens, preserving accumulation order.
    let mut rows = x.chunks_exact(shape.cols);
    let mut outputs = out.chunks_exact_mut(n);
    while rows.len() >= 4 {
        let inputs: [_; 4] = std::array::from_fn(|_| rows.next().unwrap());
        let mut group: [_; 4] = std::array::from_fn(|_| outputs.next().unwrap());
        for (i, weights) in w.chunks_exact(shape.cols).enumerate() {
            let mut sums = [0f32; 4];
            for (col, &weight) in weights.iter().enumerate() {
                for (sum, input) in sums.iter_mut().zip(inputs) {
                    *sum = input[col].mul_add(weight, *sum);
                }
            }
            for (dst, y) in group.iter_mut().zip(sums) {
                dst[i] = y;
            }
        }
    }
    for (row, dst) in rows.zip(outputs) {
        for (weights, y) in w.chunks_exact(shape.cols).zip(dst) {
            *y = row
                .iter()
                .zip(weights)
                .fold(0f32, |a, (&b, &c)| b.mul_add(c, a));
        }
    }
    Ok(())
}

#[test]
fn four_token_products_preserve_sequential_rounding_and_tails() {
    let weights: Vec<_> = (0..51).map(|i| (i as f32 - 20.1) / 7.).collect();
    for rows in 1..13 {
        let x: Vec<_> = (0..rows * 17)
            .map(|i| ((i % 13) as f32 - 6.2) * 1.07)
            .collect();
        let mut got = vec![0.; rows * 3];
        linear(&x, Shape::new(rows, 17).unwrap(), &weights, &mut got).unwrap();
        for (row, ys) in x.as_chunks::<17>().0.iter().zip(got.as_chunks::<3>().0) {
            for (w, y) in weights.as_chunks::<17>().0.iter().zip(ys) {
                let expected = row.iter().zip(w).fold(0f32, |s, (&a, &b)| a.mul_add(b, s));
                assert_eq!(expected.to_bits(), y.to_bits());
            }
        }
    }
}

pub fn rms_into(x: &[f32], weights: &[f32], out: &mut [f32]) -> Result<(), &'static str> {
    let width = weights.len();
    if width == 0 || x.is_empty() || !x.len().is_multiple_of(width) || out.len() != x.len() {
        return Err("RMSNorm shape mismatch");
    }
    for (row, dst) in x.chunks_exact(width).zip(out.chunks_exact_mut(width)) {
        let scale = (row.iter().map(|v| f64::from(*v).powi(2)).sum::<f64>() as f32 / width as f32
            + 1e-5)
            .sqrt()
            .recip();
        for ((y, &a), &b) in dst.iter_mut().zip(row).zip(weights) {
            *y = a * scale * b;
        }
    }
    Ok(())
}

pub fn swiglu(gate: &mut [f32], up: &[f32]) -> Result<(), &'static str> {
    if gate.is_empty() || gate.len() != up.len() {
        return Err("SwiGLU shape mismatch");
    }
    for (g, &u) in gate.iter_mut().zip(up) {
        *g = *g / (1. + (-*g).exp()) * u;
    }
    Ok(())
}

pub fn decode_half(b: [u8; 2]) -> f32 {
    let x = u16::from_le_bytes(b) as u32;
    let exp = (x >> 10) & 31;
    let mut bits = (x & 0x8000) << 16;
    bits |= match exp {
        0 => (((x & 1023) as f32) * 5.960_464_5e-8).to_bits(),
        31 => 0x7f800000 | ((x & 1023) << 13),
        _ => ((exp + 112) << 23) | ((x & 1023) << 13),
    };
    f32::from_bits(bits)
}
/// Hardware FP16 -> FP32 for the first two bytes of `b` (little endian).
/// Equal to `decode_half` for every value except that a signalling NaN comes
/// back quieted. Every caller multiplies the result at once, and that
/// multiplication quiets the NaN with the same payload, so results match.
#[cfg(target_arch = "aarch64")]
#[inline(always)]
pub fn decode_half_hw(b: &[u8]) -> f32 {
    use std::arch::{aarch64::float32x4_t, asm};
    assert!(b.len() >= 2);
    let v: float32x4_t;
    // SAFETY: the assert covers the two bytes read. FCVT H->S is base ARMv8.
    unsafe {
        asm!("ldr {t:h}, [{p}]", "fcvt {t:s}, {t:h}",
             p = in(reg) b.as_ptr(), t = out(vreg) v,
             options(pure, readonly, nostack, preserves_flags));
        std::arch::aarch64::vgetq_lane_f32::<0>(v)
    }
}

/// Two adjacent FP16 values (bytes 0..2 and 2..4) with one load and one FCVTL.
/// Same NaN note as `decode_half_hw`.
#[cfg(target_arch = "aarch64")]
#[inline(always)]
pub fn decode_half_pair_hw(b: &[u8]) -> (f32, f32) {
    use std::arch::{aarch64::float32x4_t, aarch64::vgetq_lane_f32, asm};
    assert!(b.len() >= 4);
    let v: float32x4_t;
    // SAFETY: the assert covers the four bytes read.
    unsafe {
        asm!("ldr {t:s}, [{p}]", "fcvtl {t:v}.4s, {t:v}.4h",
             p = in(reg) b.as_ptr(), t = out(vreg) v,
             options(pure, readonly, nostack, preserves_flags));
        (vgetq_lane_f32::<0>(v), vgetq_lane_f32::<1>(v))
    }
}

fn scalar(w: &[u8; 18], x: &[u8; 34]) -> i32 {
    let mut sum = 0;
    for j in 0..16 {
        let v = w[2 + j];
        sum += (i32::from(v & 15) - 8) * (x[2 + j] as i8 as i32)
            + (i32::from(v >> 4) - 8) * (x[18 + j] as i8 as i32);
    }
    sum
}
#[cfg(target_arch = "aarch64")]
fn dot(w: &[u8; 18], x: &[u8; 34]) -> i32 {
    use std::arch::aarch64::*;
    // Each unaligned load spans exactly 16 bytes inside a fixed-size block.
    unsafe {
        let b = vld1q_u8(w.as_ptr().add(2));
        let lo = vreinterpretq_s8_u8(vsubq_u8(vandq_u8(b, vdupq_n_u8(15)), vdupq_n_u8(8)));
        let hi = vreinterpretq_s8_u8(vsubq_u8(vshrq_n_u8::<4>(b), vdupq_n_u8(8)));
        let sum = |v, a| {
            let l = vmull_s8(vget_low_s8(v), vget_low_s8(a));
            let h = vmull_high_s8(v, a);
            vaddlvq_s16(vaddq_s16(l, h))
        };
        sum(lo, vld1q_s8(x.as_ptr().add(2).cast())) + sum(hi, vld1q_s8(x.as_ptr().add(18).cast()))
    }
}

#[cfg(target_arch = "aarch64")]
mod arm;
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Kernel {
    Scalar,
    Neon,
    Dotprod,
    I8mm,
}
impl Kernel {
    pub fn supported(self) -> bool {
        #[cfg(target_arch = "aarch64")]
        {
            match self {
                Self::Scalar => true,
                Self::Neon => crate::arm_isa::capabilities().neon,
                Self::Dotprod => crate::arm_isa::capabilities().dotprod,
                Self::I8mm => crate::arm_isa::capabilities().i8mm,
            }
        }
        #[cfg(not(target_arch = "aarch64"))]
        {
            self == Self::Scalar
        }
    }
}
#[inline(always)]
fn row(w: &[u8], x: &[u8], dot: impl Fn(&[u8; 18], &[u8; 34]) -> i32) -> f32 {
    let mut sum = 0f32;
    for (w, a) in w.as_chunks::<18>().0.iter().zip(x.as_chunks::<34>().0) {
        sum =
            (decode_half([w[0], w[1]]) * decode_half([a[0], a[1]])).mul_add(dot(w, a) as f32, sum);
    }
    sum
}

/// Borrow a batch of packed activations across multiple projections.
pub struct Packed<'a> {
    bytes: &'a [u8],
    shape: Shape,
}
impl<'a> Packed<'a> {
    pub fn from_bytes(shape: Shape, bytes: &'a [u8]) -> Result<Self, &'static str> {
        if bytes.len() != shape.bytes(34)? {
            return Err("wrong Q8 byte count");
        }
        Ok(Self { bytes, shape })
    }
    pub fn rows(&self) -> usize {
        self.shape.rows
    }
    pub fn cols(&self) -> usize {
        self.shape.cols
    }
    pub fn bytes(&self) -> &[u8] {
        self.bytes
    }

    pub fn pack(shape: Shape, input: &[f32], storage: &'a mut [u8]) -> Result<Self, &'static str> {
        if input.len() != shape.elements() || storage.len() != shape.bytes(34)? {
            return Err("packing shape mismatch");
        }
        q8::pack(input, storage)?;
        Ok(Self {
            bytes: storage,
            shape,
        })
    }
    pub fn project(&self, data: &[u8], result: &mut [f32]) -> Result<(), &'static str> {
        self.project_with(self.selected(), data, result)
    }
    pub fn selected(&self) -> Kernel {
        #[cfg(target_arch = "aarch64")]
        {
            use std::sync::OnceLock;
            static CACHE: [OnceLock<Kernel>; 4] = [const { OnceLock::new() }; 4];
            let key = usize::from(self.rows() > 1) * 2 + usize::from(self.cols() > 2048);
            *CACHE[key].get_or_init(|| {
                calibrate(
                    if self.rows() > 1 { 8 } else { 1 },
                    if self.cols() > 2048 { 6912 } else { 1536 },
                )
            })
        }
        #[cfg(not(target_arch = "aarch64"))]
        {
            Kernel::Scalar
        }
    }
    pub fn project_with(
        &self,
        kernel: Kernel,
        data: &[u8],
        result: &mut [f32],
    ) -> Result<(), &'static str> {
        if !kernel.supported() {
            return Err("unsupported CPU extension");
        }
        let stride = Shape::new(1, self.cols())?.bytes(18)?;
        let rows = data.len() / stride;
        if !data.len().is_multiple_of(stride)
            || Shape::new(self.rows(), rows)?.elements() != result.len()
        {
            return Err("projection shape mismatch");
        }
        if kernel == Kernel::Scalar {
            for (r, w) in data.chunks_exact(stride).enumerate() {
                for (t, a) in self.bytes.chunks_exact(self.cols() / 32 * 34).enumerate() {
                    result[t * rows + r] = row(w, a, scalar);
                }
            }
        } else {
            #[cfg(target_arch = "aarch64")]
            arm::run(kernel, data, self.bytes, stride, result);
        }
        if result.iter().any(|v| !v.is_finite()) {
            return Err("nonfinite projection");
        }
        Ok(())
    }
}

#[cfg(target_arch = "aarch64")]
fn calibrate(batch: usize, cols: usize) -> Kernel {
    use std::time::Instant;
    let mut weights = vec![0; 32 * cols / 32 * 18];
    for (i, b) in weights.as_chunks_mut::<18>().0.iter_mut().enumerate() {
        b[..2].copy_from_slice(&(0x2400 + (i % 127) as u16).to_le_bytes());
        for (j, x) in b[2..].iter_mut().enumerate() {
            *x = (i * 43 + j * 17) as u8;
        }
    }
    let mut input = vec![0; batch * cols / 32 * 34];
    for (i, b) in input.as_chunks_mut::<34>().0.iter_mut().enumerate() {
        b[..2].copy_from_slice(&(0x2000 + (i % 131) as u16).to_le_bytes());
        for (j, x) in b[2..].iter_mut().enumerate() {
            *x = (i * 31 + j * 11) as u8;
        }
    }
    let x = Packed::from_bytes(Shape::new(batch, cols).unwrap(), &input).unwrap();
    let mut reference = vec![0.; batch * 32];
    x.project_with(Kernel::Scalar, &weights, &mut reference)
        .unwrap();
    let mut y = reference.clone();
    let mut best = (u128::MAX, Kernel::Scalar);
    for k in [Kernel::Scalar, Kernel::Neon, Kernel::Dotprod, Kernel::I8mm] {
        if !k.supported() || (batch == 1 && k == Kernel::I8mm) {
            continue;
        }
        let mut times = [0; 5];
        for t in &mut times {
            let start = Instant::now();
            x.project_with(k, &weights, &mut y).unwrap();
            *t = start.elapsed().as_nanos();
            std::hint::black_box(&y);
        }
        times.sort_unstable();
        if y == reference && times[2] < best.0 {
            best = (times[2], k);
        }
    }
    best.1
}
pub fn project(data: &[u8], input: &[f32], batch: usize) -> Result<Vec<f32>, String> {
    let cols = input.len().checked_div(batch).ok_or("empty batch")?;
    let shape = Shape::new(batch, cols)?;
    let stride = Shape::new(1, cols)?.bytes(18)?;
    if shape.elements() != input.len() || !data.len().is_multiple_of(stride) {
        return Err("invalid projection dimensions".into());
    }
    let n = Shape::new(batch, data.len() / stride)?.elements();
    let mut packed = vec![0; shape.bytes(34)?];
    let mut out = Vec::new();
    out.try_reserve_exact(n)
        .map_err(|_| "projection allocation failed")?;
    out.resize(n, 0.);
    Packed::pack(shape, input, &mut packed)?.project(data, &mut out)?;
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Every FP16 pattern: finite and infinite values match bit for bit, and
    /// NaNs match once the quiet bit is set (the next multiplication does so).
    #[cfg(target_arch = "aarch64")]
    #[test]
    fn hardware_half_matches_software_for_all_patterns() {
        let same = |hw: f32, sw: f32| {
            if sw.is_nan() {
                assert!(hw.is_nan());
                assert_eq!(hw.to_bits() | 0x40_0000, sw.to_bits() | 0x40_0000);
                // The following multiplication gives identical bits.
                assert_eq!((hw * 1.5).to_bits(), (sw * 1.5).to_bits());
            } else {
                assert_eq!(hw.to_bits(), sw.to_bits());
            }
        };
        for x in 0..=u16::MAX {
            let b = x.to_le_bytes();
            same(decode_half_hw(&b), decode_half(b));
            let y = x.rotate_left(5).to_le_bytes();
            let pair = [b[0], b[1], y[0], y[1]];
            let (p, q) = decode_half_pair_hw(&pair);
            same(p, decode_half(b));
            same(q, decode_half(y));
        }
    }

    #[test]
    fn rectangular_linear() {
        let mut y = [0.; 4];
        linear(
            &[1., 2., 3., 4., 5., 6.],
            Shape::new(2, 3).unwrap(),
            &[1., 0., 1., 0., 2., 0.],
            &mut y,
        )
        .unwrap();
        assert_eq!(y, [4., 4., 10., 10.]);
    }
    #[test]
    fn reject_invalid_layouts() {
        assert!(Shape::new(usize::MAX, 2).is_err());
        assert!(project(&[0; 18], &[0.; 32], 0).is_err());
        assert!(project(&[0; 19], &[0.; 32], 1).is_err());
        assert!(project(&[0; 18], &[0.; 32], 2).is_err());
        assert!(project(&[0; 18], &[0.; 65], 2).is_err());
        assert!(rms_into(&[1.], &[], &mut [0.]).is_err());
    }
}
