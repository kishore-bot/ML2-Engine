//! Share the feed-forward activation pack and a single work distribution.
//! The contracted dimension and the reduction order of each row are unchanged.
use super::{
    Model, Result, Span,
    accelerator::rows,
    gate_exp,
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

impl Model {
    /// Run independent CPU K/V work while the device computes Q. Remove the
    /// backend from the reader so that nested projections never reuse its queue.
    pub(super) fn overlap_qkv(
        &mut self,
        a: super::Attention,
        z: &[Vec<f32>],
        q: &mut [Vec<f32>],
        k: &mut [Vec<f32>],
        v: &mut [Vec<f32>],
    ) -> Result<bool> {
        if z.len() != 1 || a.query.kind != Kind::Q5_0 {
            return Ok(false);
        }
        let Some(mut gpu) = self.reader.accelerator.take_if(|gpu| gpu.enabled) else {
            return Ok(false);
        };
        let started = self.reader.timer.start();
        let weights = rows(&self.reader.resident, a.query)?;
        match gpu
            .backend
            .start(a.query.start, weights, &z[0], a.query.rows)
        {
            Ok(false) => {
                self.reader.accelerator = Some(gpu);
                return Ok(false);
            }
            Err(_) => {
                self.reader.timer.phases.accelerator_failures += 1;
                return Ok(false);
            }
            Ok(true) => {}
        }
        self.linear(a.key, z, k)?;
        self.linear(a.value, z, v)?;
        q[0].resize(a.query.rows, 0.);
        if gpu
            .finish_query(a.query, &self.reader.resident, &z[0], &mut q[0])
            .is_err()
        {
            self.reader.timer.phases.accelerator_failures += 1;
            self.linear(a.query, z, q)?;
        } else {
            self.reader.accelerator = Some(gpu);
            let p = &mut self.reader.timer.phases;
            p.cooperative_calls += 1;
            p.accelerator_calls += 1;
            p.accelerator_time += since(started);
            p.projection_bytes += (a.query.rows * a.query.stride) as u64;
        }
        Ok(true)
    }

    // The CPU computes up while the accelerator executes gate.
    // With the backend borrowed out, nested CPU work cannot submit a second job.
    fn overlap_gate(
        &mut self,
        g: Span,
        u: Span,
        z: &[Vec<f32>],
        gate: &mut [Vec<f32>],
    ) -> Result<bool> {
        let Some(mut gpu) = self.reader.accelerator.take_if(|gpu| gpu.enabled) else {
            return Ok(false);
        };
        let t = self.reader.timer.start();
        match gpu.backend.start_k(
            g.kind,
            g.start,
            rows(&self.reader.resident, g)?,
            &z[0],
            g.rows,
        ) {
            Ok(false) => {
                self.reader.accelerator = Some(gpu);
                return Ok(false);
            }
            Err(_) => {
                self.reader.timer.phases.accelerator_failures += 1;
                return Ok(false);
            }
            Ok(true) => {}
        }
        self.linear(u, z, gate)?;
        let Ok(scores) = gpu.finish_k(g, &self.reader.resident, &z[0]) else {
            // The caller recomputes both projections before consuming gate.
            self.reader.timer.phases.accelerator_failures += 1;
            return Ok(false);
        };
        for (y, &a) in gate[0].iter_mut().zip(scores) {
            *y = silu_mul(a, *y);
        }
        self.reader.accelerator = Some(gpu);
        let p = &mut self.reader.timer.phases;
        p.cooperative_calls += 1;
        p.q4k_gpu_calls += 1;
        p.accelerator_calls += 1;
        p.accelerator_time += since(t);
        p.projection_bytes += (g.stride * g.rows) as u64;
        Ok(true)
    }

    pub(super) fn feed_forward_residual(
        &mut self,
        shapes: [Span; 3],
        z: &[Vec<f32>],
        gate: &mut [Vec<f32>],
        x: &mut [Vec<f32>],
    ) -> Result<()> {
        let [g, u, d] = shapes;
        if let Some(gpu) = self.reader.accelerator.as_mut().filter(|gpu| gpu.enabled)
            && !self.reader.resident.is_empty()
            && !z.is_empty()
            && z.len() == x.len()
            && x.iter().all(|residual| residual.len() == d.rows)
        {
            let t = self.reader.timer.start();
            match gpu.resident_ffn(shapes, &self.reader.resident, z) {
                Ok(Some(scores)) => {
                    for (residual, plane) in x.iter_mut().zip(scores.chunks_exact(d.rows)) {
                        for (dst, score) in residual.iter_mut().zip(plane) {
                            *dst += *score;
                        }
                    }
                    let p = &mut self.reader.timer.phases;
                    let elapsed = since(t);
                    p.accelerator_calls += 1;
                    p.fused_gpu_calls += 1;
                    p.q4k_gpu_calls +=
                        2 * usize::from(g.kind == Kind::Q4K) + usize::from(d.kind == Kind::Q4K);
                    p.q6k_gpu_calls += usize::from(d.kind == Kind::Q6K);
                    p.accelerator_time += elapsed;
                    p.projection += elapsed;
                    p.projection_bytes += shapes
                        .iter()
                        .map(|s| (s.rows * s.stride) as u64)
                        .sum::<u64>();
                    return Ok(());
                }
                Ok(None) => {}
                Err(_) => {
                    self.reader.timer.phases.accelerator_failures += 1;
                    self.reader.accelerator = None;
                }
            }
        }
        self.feed_forward(g, u, z, gate)?;
        self.residual(d, gate, x)
    }

    fn feed_forward(
        &mut self,
        g: Span,
        u: Span,
        z: &[Vec<f32>],
        gate: &mut [Vec<f32>],
    ) -> Result<()> {
        if z.len() == 1
            && !self.reader.resident.is_empty()
            && g.rows == u.rows
            && g.kind == u.kind
            && g.cols == u.cols
            && g.cols == z[0].len()
            && g.stride == u.stride
        {
            gate[0].resize(g.rows, 0.);
            if g.kind == Kind::Q4K && self.overlap_gate(g, u, z, gate)? {
                return Ok(());
            }
            // One GPU dispatch and read for both matrices. Keep SiLU on the
            // CPU so devices without correctly rounded divide are eligible.
            if g.kind == Kind::Q5_0
                && let Some(gpu) = self.reader.accelerator.as_mut().filter(|gpu| gpu.enabled)
                && gpu.backend.supports_group(true)
            {
                let t = self.reader.timer.start();
                match gpu.group(g, Some(u), &self.reader.resident, z) {
                    Ok(Some(scores)) => {
                        let (left, right) = scores.split_at(g.rows);
                        for ((dst, &a), &b) in gate[0].iter_mut().zip(left).zip(right) {
                            *dst = silu_mul(a, b);
                        }
                        let p = &mut self.reader.timer.phases;
                        let elapsed = since(t);
                        p.accelerator_calls += 1;
                        p.fused_gpu_calls += 1;
                        p.accelerator_time += elapsed;
                        p.projection += elapsed;
                        p.projection_bytes += (g.rows * g.stride * 2) as u64;
                        return Ok(());
                    }
                    Ok(None) => {}
                    Err(_) => {
                        self.reader.timer.phases.accelerator_failures += 1;
                        self.reader.accelerator = None;
                    }
                }
            }
            if g.kind == Kind::Q5_0
                && let Some(gpu) = self.reader.accelerator.as_mut().filter(|gpu| gpu.enabled)
            {
                let t = self.reader.timer.start();
                match gpu.gate_up(g, u, &self.reader.resident, &z[0], &mut gate[0]) {
                    Ok(true) => {
                        let p = &mut self.reader.timer.phases;
                        let elapsed = since(t);
                        p.accelerator_calls += 1;
                        p.fused_gpu_calls += 1;
                        p.accelerator_time += elapsed;
                        p.projection += elapsed;
                        p.projection_bytes += (g.rows * g.stride * 2) as u64;
                        return Ok(());
                    }
                    Ok(false) => {}
                    Err(_) => {
                        self.reader.timer.phases.accelerator_failures += 1;
                        self.reader.accelerator = None;
                    }
                }
            }
            if (self
                .reader
                .accelerator
                .as_ref()
                .is_none_or(|gpu| !gpu.enabled)
                || g.kind == Kind::Q4K)
                && !self.reader.panels.enabled()
                && self.pool.config.split_decode
            {
                return self.fused_rows(g, u, &z[0], &mut gate[0]);
            }
        }
        self.linear(g, z, gate)?;
        self.reader
            .project_batch(&mut self.pool, u, z, gate, silu_mul)
    }

    fn fused_rows(&mut self, g: Span, u: Span, x: &[f32], out: &mut [f32]) -> Result<()> {
        let start = self.reader.timer.start();
        let left = rows(&self.reader.resident, g)?;
        let right = rows(&self.reader.resident, u)?;
        let threads = self.pool.threads();
        let chunk = g.rows.div_ceil(threads * 8).next_multiple_of(4);
        macro_rules! compute {
            ($ty:ty) => {{
                let a = <$ty>::new(x)?;
                let pack = since(start);
                self.pool.for_chunks(true, out, chunk, |i, dest| {
                    let first = i * chunk * g.stride;
                    let span = first..first + dest.len() * g.stride;
                    a.dot_rows(g.kind, &left[span.clone()], g.stride, |j, y| dest[j] = y)?;
                    a.dot_rows(u.kind, &right[span], u.stride, |j, y| {
                        dest[j] = silu_mul(dest[j], y)
                    })?;
                    Ok(())
                })?;
                pack
            }};
        }
        let pack = match g.kind {
            Kind::Q4K | Kind::Q5K | Kind::Q6K | Kind::IQ4XS => compute!(PackedK),
            _ => compute!(Packed32),
        };
        if start.is_some() {
            let elapsed = since(start);
            let p = &mut self.reader.timer.phases;
            p.projection += elapsed;
            p.pack += pack;
            p.kernel[kind_index(g.kind)] += elapsed.saturating_sub(pack);
            p.projection_bytes += (left.len() + right.len()) as u64;
            p.fused_cpu_calls += 1;
            for _ in 0..2 {
                Timer::threads(&mut p.projection_calls, threads);
            }
        }
        Ok(())
    }
}
