//! Share the feed-forward activation pack and a single work distribution.
//! The contracted dimension and the reduction order of each row are unchanged.
use super::{
    GATE_RANGE, Model, Result, Span, gate_exp, gate_exp_core,
    phases::{Timer, kind_index, since},
    stream::{Placed, PlacedToken},
};
use ml_tensor::{
    gguf::Kind,
    quant::{Packed32, PackedK},
};

#[inline]
pub(super) fn silu_mul(g: f32, u: f32) -> f32 {
    g / (1. + gate_exp(-g)) * u
}

/// The gate's part of `silu_mul` for a row: multiplying the result by `u`
/// gives the same bits, as the division comes first there too.
fn silu_row(row: &mut [f32]) {
    let (chunks, tail) = row.as_chunks_mut::<16>();
    for chunk in chunks {
        if chunk.iter().all(|&g| GATE_RANGE.contains(&-g)) {
            for g in chunk {
                *g /= 1. + gate_exp_core(-*g);
            }
        } else {
            for g in chunk {
                *g /= 1. + gate_exp(-*g);
            }
        }
    }
    for g in tail {
        *g /= 1. + gate_exp(-*g);
    }
}

/// GELU with the tanh approximation, times `u`. Gemma 3's gated feed-forward.
///
/// Matches ggml's CPU build with `GGML_GELU_FP16` (its default): the gate is
/// rounded to FP16, looked up in a table of FP16-rounded GELU values built
/// from the f32 formula, and the table entry is used as f32. Gates at or
/// below -10 give 0 and gates at or above 10 pass through, as in ggml.
#[inline]
pub(super) fn gelu_mul(g: f32, u: f32) -> f32 {
    gelu_fp16(g) * u
}

const SQRT_2_OVER_PI: f32 = 0.797_884_6;
const GELU_COEF_A: f32 = 0.044715;

/// ggml's `ggml_gelu_f32`, evaluated in the same f32 operation order.
fn gelu_f32(x: f32) -> f32 {
    0.5 * x * (1. + (SQRT_2_OVER_PI * x * (1. + GELU_COEF_A * x * x)).tanh())
}

/// ggml's `ggml_table_gelu_f16`: entry `i` is `f16(gelu(f32(f16 bits i)))`.
fn gelu_table() -> &'static [f32] {
    static TABLE: std::sync::OnceLock<Box<[f32]>> = std::sync::OnceLock::new();
    TABLE.get_or_init(|| {
        (0..=u16::MAX)
            .map(|bits| {
                let x = ml_tensor::cpu::decode_half(bits.to_le_bytes());
                let y = gelu_f32(x);
                match ml_tensor::quant::encode_half(y) {
                    Ok(half) => ml_tensor::cpu::decode_half(half.to_le_bytes()),
                    Err(_) => y,
                }
            })
            .collect()
    })
}

#[inline]
fn gelu_fp16(g: f32) -> f32 {
    if g <= -10. {
        return 0.;
    }
    if g >= 10. {
        return g;
    }
    match ml_tensor::quant::encode_half(g) {
        Ok(bits) => gelu_table()[usize::from(bits)],
        // NaN: ggml's table gives NaN as well.
        Err(_) => g,
    }
}

impl Model {
    pub(super) fn feed_forward_residual(
        &mut self,
        shapes: [Span; 3],
        z: &[Vec<f32>],
        gate: &mut [Vec<f32>],
        x: &mut [Vec<f32>],
    ) -> Result<()> {
        let [g, u, d] = shapes;
        self.feed_forward(g, u, z, gate)?;
        self.residual(d, gate, x)
    }

    pub(super) fn feed_forward(
        &mut self,
        g: Span,
        u: Span,
        z: &[Vec<f32>],
        gate: &mut [Vec<f32>],
    ) -> Result<()> {
        // Gemma 3 uses GELU in place of SiLU. Branch once here, so the row
        // loops below are compiled for one activation each.
        if self.gemma.is_some() {
            self.feed_forward_with::<false>(g, u, z, gate, gelu_mul, gelu_mul)
        } else {
            self.feed_forward_with::<true>(g, u, z, gate, silu_mul, |g, u| g * u)
        }
    }

    /// With `PREPARE_SILU`, `finish` multiplies the prepared gate by the up value.
    fn feed_forward_with<const PREPARE_SILU: bool>(
        &mut self,
        g: Span,
        u: Span,
        z: &[Vec<f32>],
        gate: &mut [Vec<f32>],
        act: impl Fn(f32, f32) -> f32 + Sync + Copy,
        finish: impl Fn(f32, f32) -> f32 + Sync,
    ) -> Result<()> {
        if z.len() == 1
            && self.reader.held_rows(g).is_some()
            && self.reader.held_rows(u).is_some()
            && g.rows == u.rows
            && g.kind == u.kind
            && g.cols == u.cols
            && g.cols == z[0].len()
            && g.stride == u.stride
            && !self.reader.decodes_panels(g.kind)
            && self.pool.config.split_decode
        {
            gate[0].resize(g.rows, 0.);
            return self.fused_rows(g, u, &z[0], &mut gate[0], act);
        }
        if let [x] = z
            && (g.rows, g.cols, x.len()) == (u.rows, u.cols, u.cols)
            && self.pool.config.split_decode
            && self.pool.threads() > 1
            && let Some(matrices) = self.reader.placed_all([g, u])
        {
            // Gate, activation and product of a stripe in one job.
            let started = self.reader.timer.start();
            let token = PlacedToken::new(x, &matrices)?;
            let pack = since(started);
            let threads = self.pool.threads();
            gate[0].resize(g.rows, 0.);
            let mut gpu = self.reader.gpu.borrow_mut();
            let shared = gpu.as_mut().and_then(|gpu| {
                let (small, x) = super::gpu::small(&matrices, &token)?;
                Some((gpu.begin([g, u], x)?, gpu, small, x))
            });
            let cut = shared.as_ref().map_or(g.rows, |s| s.0[0]);
            let pool = &mut self.pool;
            let mut run = |out: &mut [f32], start: usize| {
                let chunk = Placed::chunk(out.len(), threads);
                pool.for_chunks(true, out, chunk, |i, y| {
                    let (first, count) = (start + i * chunk, y.len());
                    matrices[0].dot_one(&token, first, count, |j, value| y[j] = value)?;
                    if PREPARE_SILU {
                        silu_row(y);
                    }
                    matrices[1]
                        .dot_one(&token, first, count, |j, value| y[j] = finish(y[j], value))?;
                    Ok(())
                })
            };
            let (own, rest) = gate[0].split_at_mut(cut);
            run(own, 0)?;
            if let Some((cut, gpu, small, x)) = shared {
                if let Some(scores) = gpu.finish(small, [g.rows, u.rows], cut, x) {
                    let (left, right) = scores.split_at(rest.len());
                    rest.copy_from_slice(left);
                    if PREPARE_SILU {
                        silu_row(rest);
                    }
                    for (y, &value) in rest.iter_mut().zip(right) {
                        *y = finish(*y, value);
                    }
                } else {
                    run(rest, cut[0])?;
                }
            }
            drop(gpu);
            self.reader.record_job(&[g, u], started, pack, threads);
            if started.is_some() {
                self.reader.timer.phases.fused_cpu_calls += 1;
            }
            return Ok(());
        }
        self.linear(g, z, gate)?;
        if PREPARE_SILU {
            self.pool.for_each(gate.len() > 1, gate, |_, row| {
                silu_row(row);
                Ok(())
            })?;
        }
        self.reader
            .project_batch(&mut self.pool, u, z, gate, finish)
    }

    fn fused_rows<F>(&mut self, g: Span, u: Span, x: &[f32], out: &mut [f32], act: F) -> Result<()>
    where
        F: Fn(f32, f32) -> f32 + Sync + Copy,
    {
        let start = self.reader.timer.start();
        let (Some(left), Some(right)) = (self.reader.held_rows(g), self.reader.held_rows(u)) else {
            return Err("short matrix".into());
        };
        let threads = self.pool.threads();
        let chunk = g
            .rows
            .div_ceil(threads * super::pool::PARTS)
            .next_multiple_of(4);
        macro_rules! compute {
            ($ty:ty) => {{
                let a = <$ty>::new(x)?;
                let pack = since(start);
                self.pool.for_chunks(true, out, chunk, |i, dest| {
                    let first = i * chunk * g.stride;
                    let span = first..first + dest.len() * g.stride;
                    a.dot_rows(g.kind, &left[span.clone()], g.stride, |j, y| dest[j] = y)?;
                    a.dot_rows(u.kind, &right[span], u.stride, |j, y| {
                        dest[j] = act(dest[j], y)
                    })?;
                    Ok(())
                })?;
                pack
            }};
        }
        let pack = match g.kind {
            Kind::Q4K | Kind::Q5K | Kind::Q6K | Kind::IQ4XS | Kind::Q2K | Kind::Q3K => {
                compute!(PackedK)
            }
            _ => compute!(Packed32),
        };
        if start.is_some() {
            let elapsed = since(start);
            let bytes = left.len() + right.len();
            let p = &mut self.reader.timer.phases;
            p.projection += elapsed;
            p.pack += pack;
            p.kernel[kind_index(g.kind)] += elapsed.saturating_sub(pack);
            p.projection_bytes += bytes as u64;
            p.fused_cpu_calls += 1;
            for _ in 0..2 {
                Timer::threads(&mut p.projection_calls, threads);
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn silu_rows_keep_the_bits_of_single_values() {
        let mut row: Vec<f32> = (-9000..9001).map(|i| i as f32 / 97.).collect();
        row.extend([0., -0., 86., -86., 1e-40, f32::MAX, f32::MIN]);
        row.extend([f32::INFINITY, f32::NEG_INFINITY, f32::NAN]);
        let want: Vec<f32> = row.iter().map(|&g| silu_mul(g, -1.7)).collect();
        silu_row(&mut row);
        for (g, want) in row.iter().zip(want) {
            let got = g * -1.7;
            assert!(got.to_bits() == want.to_bits() || got.is_nan() && want.is_nan());
        }
    }

    #[test]
    fn gelu_table_is_the_f32_gelu_rounded_to_fp16_with_ggml_cutoffs() {
        assert_eq!(gelu_fp16(-10.), 0.);
        assert_eq!(gelu_fp16(-12.5), 0.);
        assert_eq!(gelu_fp16(10.), 10.);
        assert_eq!(gelu_fp16(12.5), 12.5);
        assert!(gelu_fp16(f32::NAN).is_nan());
        // Inside the cutoffs the table is FP16 gelu of the FP16 gate, as ggml builds it.
        let half = |x: f32| {
            let bits = ml_tensor::quant::encode_half(x).unwrap();
            ml_tensor::cpu::decode_half(bits.to_le_bytes())
        };
        for i in -999..1000 {
            let g = i as f32 / 100.;
            assert_eq!(gelu_fp16(g), half(gelu_f32(half(g))), "g={g}");
        }
        // The gate goes through the table and the up value multiplies after it.
        assert_eq!(gelu_mul(1., 3.), gelu_fp16(1.) * 3.);
    }
}
