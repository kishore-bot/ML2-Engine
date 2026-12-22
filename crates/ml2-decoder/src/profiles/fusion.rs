//! Share the feed-forward activation pack and a single work distribution.
//! The contracted dimension and the reduction order of each row are unchanged.
use super::{
    Model, Result, Span, gate_exp,
    phases::{Timer, kind_index, since},
};
use ml_tensor::{
    gguf::Kind,
    quant::{Packed32, PackedK},
};

#[inline]
pub(super) fn silu_mul(g: f32, u: f32) -> f32 {
    g / (1. + gate_exp(-g)) * u
}

/// GELU with the tanh approximation, times `u`. Gemma 3's gated feed-forward.
#[inline]
pub(super) fn gelu_mul(g: f32, u: f32) -> f32 {
    let inner = (2. / std::f32::consts::PI).sqrt() * (g + 0.044715 * g * g * g);
    0.5 * g * (1. + inner.tanh()) * u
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
        // Gemma 3 uses GELU in place of SiLU. Every other family is unchanged.
        let act: fn(f32, f32) -> f32 = if self.gemma.is_some() {
            gelu_mul
        } else {
            silu_mul
        };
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
        self.linear(g, z, gate)?;
        self.reader.project_batch(&mut self.pool, u, z, gate, act)
    }

    fn fused_rows(
        &mut self,
        g: Span,
        u: Span,
        x: &[f32],
        out: &mut [f32],
        act: fn(f32, f32) -> f32,
    ) -> Result<()> {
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
