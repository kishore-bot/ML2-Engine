//! Session-local Snapdragon GPU decode. One in-order queue and at most
//! one outstanding matrix. Weights are keyed by verified GGUF byte offset.
#![cfg(any(target_os = "android", target_os = "linux"))]
mod opencl;

/// Probe the driver and device before spending time on CPU calibration.
pub fn available() -> Result<(), String> {
    opencl::Device::available()
}

use ml2_runtime::{Q5Backend, Session};
use ml2_tensor::{
    gguf::{Kind, Span},
    q8,
    quant::PackedK,
};
use opencl::{Buffer, Device};
use std::collections::HashMap;

#[derive(PartialEq, Eq, Clone, Copy)]
struct Shape {
    args: [u32; 3],
    input: usize,
    output: usize,
}
impl Shape {
    fn checked(kind: Kind, cols: usize, rows: usize, bytes: usize) -> Result<Self, String> {
        let (id, block, stride, activation) = match kind {
            Kind::Q5_0 => (6, 32, 22, 34),
            Kind::Q4K => (12, 256, 144, 260),
            Kind::Q6K => (14, 256, 210, 260),
            _ => return Err("unsupported Adreno format".into()),
        };
        let n = cols / block;
        if n == 0
            || rows == 0
            || !cols.is_multiple_of(block)
            || n.checked_mul(stride).and_then(|v| v.checked_mul(rows)) != Some(bytes)
        {
            return Err("invalid Adreno matrix extent".into());
        }
        Ok(Self {
            args: [
                u32::try_from(cols).map_err(|_| "too many columns")?,
                u32::try_from(rows).map_err(|_| "too many rows")?,
                id,
            ],
            input: n.checked_mul(activation).ok_or("activation overflow")?,
            output: rows.checked_mul(4).ok_or("result overflow")?,
        })
    }
}

struct Scratch {
    x: Buffer,
    y: Buffer,
    up: Option<Buffer>,
    staging: opencl::Slot,
    output: usize,
}
struct Backend {
    cache: HashMap<usize, (Shape, Buffer)>,
    scratch: Option<Scratch>,
    gpu: Device,
    limit: usize,
    weight_bytes: usize,
    pending: Option<usize>,
    batch: bool,
    pair: bool,
}

impl Backend {
    fn open(limit: usize) -> Result<Self, String> {
        let flag = |key: &str| match std::env::var_os(key) {
            None => Ok(false),
            Some(v) if v == "0" => Ok(false),
            Some(v) if v == "1" => Ok(true),
            _ => Err(format!("{key} expects 0 or 1")),
        };
        Self::open_with_groups(limit, flag("ML2_ADRENO_BATCH")?, flag("ML2_ADRENO_PAIR")?)
    }

    fn open_with_groups(limit: usize, batch: bool, pair: bool) -> Result<Self, String> {
        Ok(Self {
            batch,
            pair,
            cache: HashMap::new(),
            scratch: None,
            gpu: Device::open(batch || pair)?,
            limit,
            weight_bytes: 0,
            pending: None,
        })
    }

    fn prepare(
        &mut self,
        jobs: &[(usize, Shape, &[u8])],
        chain: bool,
        tokens: usize,
        planes: usize,
    ) -> Result<bool, String> {
        if self.pending.is_some() {
            return Err("Adreno queue busy".into());
        }
        let mut total = self.weight_bytes;
        let mut input = self.scratch.as_ref().map_or(0, |s| s.staging.capacity());
        let mut output = self.scratch.as_ref().map_or(0, |s| s.output);
        let needs_up = chain || self.scratch.as_ref().is_some_and(|s| s.up.is_some());
        for &(offset, shape, w) in jobs {
            match self.cache.get(&offset) {
                Some((old, _)) if *old != shape => return Err("matrix shape changed".into()),
                Some(_) => {}
                None => total = total.checked_add(w.len()).ok_or("weight budget overflow")?,
            }
            input = input.max(
                shape
                    .input
                    .checked_mul(tokens)
                    .ok_or("batch input overflow")?,
            );
            output = output.max(
                shape
                    .output
                    .checked_mul(planes)
                    .ok_or("batch output overflow")?,
            );
        }
        // Admit all weights, both input spans and device outputs together.
        // On a miss nothing was uploaded or evicted.
        let required = [
            total,
            input,
            input,
            output,
            if needs_up { output } else { 0 },
            if self.gpu.asynchronous { output } else { 0 },
        ]
        .into_iter()
        .try_fold(0usize, usize::checked_add)
        .ok_or("Adreno budget overflow")?;
        if required > self.limit {
            return Ok(false);
        }
        if self.scratch.as_ref().is_none_or(|s| {
            s.staging.capacity() != input || s.output != output || s.up.is_some() != needs_up
        }) {
            self.scratch = None;
            self.scratch = Some(Scratch {
                x: self.gpu.buffer(input, None)?,
                y: self.gpu.buffer(output, None)?,
                up: if needs_up {
                    Some(self.gpu.buffer(output, None)?)
                } else {
                    None
                },
                staging: self.gpu.slot(input, output),
                output,
            });
        }
        for &(offset, shape, w) in jobs {
            if let std::collections::hash_map::Entry::Vacant(e) = self.cache.entry(offset) {
                let buffer = self.gpu.buffer(w.len(), Some(w))?;
                e.insert((shape, buffer));
                self.weight_bytes += w.len();
            }
        }
        Ok(true)
    }

    fn resident_chain<T: AsRef<[f32]>>(
        &mut self,
        spans: [Span; 3],
        weights: [&[u8]; 3],
        inputs: &[T],
        out: &mut [f32],
    ) -> Result<bool, String> {
        let [g, u, d] = spans;
        let tokens = inputs.len();
        if !self.supports_resident_ffn()
            || !(1..=128).contains(&tokens)
            || (tokens > 1 && !self.batch)
            || !matches!(g.kind, Kind::Q4K | Kind::Q5_0)
            || g.kind != u.kind
            || !matches!(d.kind, Kind::Q4K | Kind::Q6K)
        {
            return Ok(false);
        }
        if inputs.iter().any(|x| x.as_ref().len() != g.cols)
            || g.cols != u.cols
            || g.rows != u.rows
            || g.rows != d.cols
            || d.rows.checked_mul(tokens) != Some(out.len())
            || g.start == u.start
            || g.start == d.start
            || u.start == d.start
        {
            return Err("invalid Adreno FFN dimensions or offsets".into());
        }
        let job = |i: usize| -> Result<_, String> {
            let s = spans[i];
            Ok((
                s.start,
                Shape::checked(s.kind, s.cols, s.rows, weights[i].len())?,
                weights[i],
            ))
        };
        let jobs = [job(0)?, job(1)?, job(2)?];
        if !self.prepare(&jobs, true, tokens, tokens)? {
            return Ok(false);
        }
        let scratch = self.scratch.as_mut().ok_or("missing resident scratch")?;
        // prepare checked both packed widths times tokens. Input storage
        // becomes the packed activation buffer only after both gate reads.
        let width = jobs[0].1.input;
        let packed = scratch.staging.pack(width * tokens)?;
        for (x, dst) in inputs.iter().zip(packed.chunks_exact_mut(width)) {
            match g.kind {
                Kind::Q5_0 => q8::pack(x.as_ref(), dst)?,
                _ => PackedK::pack_gpu(x.as_ref(), dst)?,
            }
        }
        let up = scratch.up.as_ref().ok_or("missing up buffer")?;
        self.gpu.resident(
            spans.map(|s| &self.cache[&s.start].1),
            [&scratch.x, &scratch.y, up],
            &mut scratch.staging,
            jobs.map(|(_, shape, _)| shape.args),
            out,
        )?;
        Ok(true)
    }

    fn submit(
        &mut self,
        kind: Kind,
        offset: usize,
        weights: &[u8],
        x: &[f32],
        rows: usize,
    ) -> Result<bool, String> {
        let shape = Shape::checked(kind, x.len(), rows, weights.len())?;
        if !self.prepare(&[(offset, shape, weights)], false, 1, 1)? {
            return Ok(false);
        }
        let scratch = self.scratch.as_mut().ok_or("missing scratch")?;
        let packed = scratch.staging.pack(shape.input)?;
        match kind {
            Kind::Q5_0 => q8::pack(x, packed)?,
            _ => PackedK::pack_gpu(x, packed)?,
        }
        self.gpu.submit(
            [&self.cache[&offset].1, &scratch.x, &scratch.y],
            &mut scratch.staging,
            shape.args,
        )?;
        self.pending = Some(rows);
        Ok(true)
    }
}

impl Q5Backend for Backend {
    fn supports_group(&self, pair: bool) -> bool {
        if pair { self.pair } else { self.batch }
    }

    fn project_group(
        &mut self,
        s: Span,
        weights: &[u8],
        second: Option<(usize, &[u8])>,
        inputs: &[Vec<f32>],
        dst: &mut [f32],
    ) -> Result<bool, String> {
        let pair = second.is_some();
        if !self.supports_group(pair) {
            return Ok(false);
        }
        let planes = if pair { 2 } else { inputs.len() };
        if !(2..=32).contains(&planes)
            || (pair && inputs.len() != 1)
            || inputs.iter().any(|x| x.len() != s.cols)
            || s.rows.checked_mul(planes) != Some(dst.len())
        {
            return Err("invalid grouped projection shape".into());
        }
        let shape = Shape::checked(s.kind, s.cols, s.rows, weights.len())?;
        let first = (s.start, shape, weights);
        let admitted = if let Some((offset, data)) = second {
            if data.len() != weights.len() || offset == s.start {
                return Err("invalid second matrix".into());
            }
            self.prepare(&[first, (offset, shape, data)], false, 1, planes)?
        } else {
            self.prepare(&[first], false, inputs.len(), planes)?
        };
        if !admitted {
            return Ok(false);
        }
        let scratch = self.scratch.as_mut().ok_or("missing batch scratch")?;
        let packed = scratch.staging.pack(shape.input * inputs.len())?;
        for (x, buf) in inputs.iter().zip(packed.chunks_exact_mut(shape.input)) {
            match s.kind {
                Kind::Q5_0 => q8::pack(x, buf)?,
                _ => PackedK::pack_gpu(x, buf)?,
            }
        }
        self.gpu.grouped(
            [&self.cache[&s.start].1, &scratch.x, &scratch.y],
            &mut scratch.staging,
            shape.args,
            second.map(|(o, _)| &self.cache[&o].1),
            dst,
        )?;
        Ok(true)
    }

    fn supports_resident_ffn(&self) -> bool {
        self.gpu.supports_ffn()
    }

    fn resident_ffn(
        &mut self,
        spans: [Span; 3],
        weights: [&[u8]; 3],
        x: &[f32],
        out: &mut [f32],
    ) -> Result<bool, String> {
        self.resident_chain(spans, weights, &[x], out)
    }

    fn resident_ffn_batch(
        &mut self,
        spans: [Span; 3],
        weights: [&[u8]; 3],
        inputs: &[Vec<f32>],
        out: &mut [f32],
    ) -> Result<bool, String> {
        self.resident_chain(spans, weights, inputs, out)
    }

    fn budget(&self) -> usize {
        self.limit
    }
    fn bytes(&self) -> usize {
        self.weight_bytes
            + self.scratch.as_ref().map_or(0, |s| {
                s.staging.capacity()
                    + s.staging.bytes()
                    + s.output * if s.up.is_some() { 2 } else { 1 }
            })
    }
    fn start(
        &mut self,
        offset: usize,
        weights: &[u8],
        x: &[f32],
        rows: usize,
    ) -> Result<bool, String> {
        self.submit(Kind::Q5_0, offset, weights, x, rows)
    }
    fn start_k(
        &mut self,
        kind: Kind,
        offset: usize,
        weights: &[u8],
        x: &[f32],
        rows: usize,
    ) -> Result<bool, String> {
        if !matches!(kind, Kind::Q4K | Kind::Q6K) {
            return Ok(false);
        }
        self.submit(kind, offset, weights, x, rows)
    }
    fn finish(&mut self, out: &mut [f32]) -> Result<(), String> {
        if self.pending != Some(out.len()) {
            return Err("unexpected Adreno read".into());
        }
        let s = self.scratch.as_mut().ok_or("missing scratch")?;
        self.gpu.read(&s.y, &mut s.staging, out)?;
        self.pending = None;
        Ok(())
    }
    fn project(
        &mut self,
        offset: usize,
        weights: &[u8],
        x: &[f32],
        out: &mut [f32],
    ) -> Result<bool, String> {
        if !self.start(offset, weights, x, out.len())? {
            return Ok(false);
        }
        self.finish(out)?;
        Ok(true)
    }
}

/// Create a fresh backend for a single verified model. The decoder checks
/// first-use numerical parity and can drop the backend under memory pressure.
pub fn attach(session: &mut Session, budget: usize) -> Result<String, String> {
    if budget == 0 || budget > 1024 << 20 {
        return Err("Adreno budget must be 1 byte to 1 GiB".into());
    }
    let backend = Backend::open(budget)?;
    let name = backend.gpu.name.clone();
    session.set_q5_backend(Box::new(backend));
    Ok(name)
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn exact_packed_extents_and_malformed_inputs() {
        for (kind, n, stride, packed, id) in [
            (Kind::Q5_0, 32, 22, 34, 6),
            (Kind::Q4K, 256, 144, 260, 12),
            (Kind::Q6K, 256, 210, 260, 14),
        ] {
            let shape = Shape::checked(kind, n * 9, 3, stride * 27).unwrap();
            assert_eq!(shape.args, [(n * 9) as u32, 3, id]);
            assert_eq!((shape.input, shape.output), (9 * packed, 12));
            assert!(Shape::checked(kind, n, 3, stride * 3 - 1).is_err());
            assert!(Shape::checked(kind, n + 1, 3, stride * 3).is_err());
            assert!(Shape::checked(kind, 0, 3, 0).is_err());
            assert!(Shape::checked(kind, n, usize::MAX, 0).is_err());
        }
        assert!(Shape::checked(Kind::F32, 1, 1, 4).is_err());
    }

    #[test]
    #[ignore = "requires a Qualcomm Adreno OpenCL driver"]
    fn device_matches_packed_reference_across_reuse_and_tails() -> Result<(), String> {
        use ml2_tensor::quant::Packed32;
        let mut backend = Backend::open(1)?;
        let mut grouped = Backend::open_with_groups(1 << 20, true, true)?;
        let mut offset = 0;
        for (kind, n, bytes, scale) in [
            (Kind::Q5_0, 32, 22, 0),
            (Kind::Q4K, 256, 144, 0),
            (Kind::Q6K, 256, 210, 208),
        ] {
            for blocks in [1, 8, 9] {
                let stride = bytes * blocks;
                let mut weights: Vec<u8> = (0..stride * 3)
                    .map(|i| ((i * 101 + 31) ^ (i / 7)) as u8)
                    .collect();
                for (i, w) in weights.chunks_exact_mut(bytes).enumerate() {
                    let bits = if i % 2 == 0 { 0x3051u16 } else { 0xb813u16 };
                    w[scale..scale + 2].copy_from_slice(&bits.to_le_bytes());
                    if kind == Kind::Q4K {
                        w[2..4].copy_from_slice(&0x2d11u16.to_le_bytes());
                    }
                }
                for pass in 0..2 {
                    let x: Vec<_> = (0..n * blocks)
                        .map(|i| ((i * 53 + pass * 17) % 257) as f32 - 128.0)
                        .collect();
                    if offset == 0 && pass == 0 {
                        assert!(!backend.submit(kind, offset, &weights, &x, 3)?);
                        assert_eq!(backend.bytes(), 0);
                        backend.limit = 1 << 20;
                    }
                    let old = backend.bytes();
                    assert!(backend.submit(kind, offset, &weights, &x, 3)?);
                    assert!(backend.submit(kind, offset, &weights, &x, 3).is_err());
                    let mut result = [f32::NAN; 3];
                    backend.finish(&mut result)?;
                    if pass == 1 {
                        assert_eq!(old, backend.bytes());
                    }
                    let shape = Span {
                        start: offset,
                        kind,
                        cols: x.len(),
                        rows: 3,
                        stride,
                    };
                    let batch = [x.clone(), vec![0.; x.len()]];
                    let mut output = [f32::NAN; 6];
                    assert!(grouped.project_group(shape, &weights, None, &batch, &mut output)?);
                    assert_eq!(&output[..3], &result);
                    assert_eq!(&output[3..], &[0.; 3]);
                    let other = vec![0; weights.len()];
                    output.fill(f32::NAN);
                    assert!(grouped.project_group(
                        shape,
                        &weights,
                        Some((offset + weights.len(), &other)),
                        &batch[..1],
                        &mut output
                    )?);
                    assert_eq!(&output[..3], &result);
                    assert_eq!(&output[3..], &[0.; 3]);
                    assert!(grouped.bytes() <= grouped.budget());
                    for (row, y) in weights.chunks_exact(stride).zip(result) {
                        let expected = match kind {
                            Kind::Q5_0 => Packed32::new(&x)?.dot(kind, row)?,
                            _ => PackedK::new(&x)?.dot(kind, row)?,
                        };
                        assert_eq!(
                            expected.to_bits(),
                            y.to_bits(),
                            "{kind:?} blocks={blocks} pass={pass}"
                        );
                    }
                }
                offset += weights.len() * 2;
            }
        }
        Ok(())
    }
}
