//! A single owner for the optional resident-weight projection backend.
use super::Span;
use ml_tensor::{
    gguf::Kind,
    quant::{Packed32, PackedK},
};
use std::collections::HashSet;

/// One freshly constructed instance per Session. Implementations must cap
/// device allocations at budget() and release them on drop. Only supply
/// trusted implementations, which receive verified model weights.
pub trait Q5Backend: Send {
    fn budget(&self) -> usize;
    fn bytes(&self) -> usize;
    /// Either one input for gate and up (pair) or several inputs for one matrix.
    fn supports_group(&self, _pair: bool) -> bool {
        false
    }
    fn project_group(
        &mut self,
        _shape: Span,
        _weights: &[u8],
        _second: Option<(usize, &[u8])>,
        _inputs: &[Vec<f32>],
        _dst: &mut [f32],
    ) -> Result<bool, String> {
        Ok(false)
    }

    /// Optional single-token Q4_K gate/up, packed SwiGLU and K-quant down.
    /// Return only the down result. The decoder owns the residual update.
    fn resident_ffn(
        &mut self,
        _shapes: [Span; 3],
        _weights: [&[u8]; 3],
        _x: &[f32],
        _out: &mut [f32],
    ) -> Result<bool, String> {
        Ok(false)
    }
    /// Token-major input and output. A backend without grouped execution
    /// may still handle a single token using its original decode entry point.
    fn resident_ffn_batch(
        &mut self,
        shapes: [Span; 3],
        weights: [&[u8]; 3],
        inputs: &[Vec<f32>],
        out: &mut [f32],
    ) -> Result<bool, String> {
        match inputs {
            [x] if shapes[0].kind == Kind::Q4K => self.resident_ffn(shapes, weights, x, out),
            _ => Ok(false),
        }
    }

    fn supports_resident_ffn(&self) -> bool {
        false
    }

    /// Optional resident gate/up chain. False leaves the CPU path active.
    fn swiglu(
        &mut self,
        _offsets: [usize; 2],
        _weights: [&[u8]; 2],
        _x: &[f32],
        _out: &mut [f32],
    ) -> Result<bool, String> {
        Ok(false)
    }
    /// Optional K-quant projection. A declined job must leave no work pending.
    fn start_k(
        &mut self,
        _kind: Kind,
        _offset: usize,
        _weights: &[u8],
        _x: &[f32],
        _rows: usize,
    ) -> Result<bool, String> {
        Ok(false)
    }
    /// Submit an independent projection. Only one request may be outstanding.
    fn start(
        &mut self,
        _offset: usize,
        _weights: &[u8],
        _x: &[f32],
        _rows: usize,
    ) -> Result<bool, String> {
        Ok(false)
    }
    fn finish(&mut self, _out: &mut [f32]) -> Result<(), String> {
        Err("no outstanding projection".into())
    }
    /// False declines this matrix. Errors disable the route for the session.
    fn project(
        &mut self,
        offset: usize,
        weights: &[u8],
        x: &[f32],
        out: &mut [f32],
    ) -> Result<bool, String>;
}

pub(super) struct Accelerator {
    pub backend: Box<dyn Q5Backend>,
    pub enabled: bool,
    verified: HashSet<usize>,
    fused: HashSet<usize>,
    chains: HashSet<([usize; 3], usize)>,
    groups: HashSet<(usize, Option<usize>, usize)>,
    scores: Vec<f32>,
    pub floor: u64,
}
impl Accelerator {
    pub fn new(backend: Box<dyn Q5Backend>) -> Self {
        Self {
            backend,
            enabled: true,
            verified: HashSet::new(),
            fused: HashSet::new(),
            chains: HashSet::new(),
            groups: HashSet::new(),
            scores: Vec::new(),
            floor: 0,
        }
    }
    /// Validate every plane on first use. A grouped dispatch has a separate
    /// verification key from the existing sequential decode launches.
    pub fn group(
        &mut self,
        s: Span,
        second: Option<Span>,
        data: &[u8],
        inputs: &[Vec<f32>],
    ) -> Result<Option<&[f32]>, String> {
        if !self.backend.supports_group(second.is_some())
            || !matches!(s.kind, Kind::Q5_0 | Kind::Q4K | Kind::Q6K)
        {
            return Ok(None);
        }
        let planes = if let Some(t) = second {
            if t.kind != s.kind
                || t.rows != s.rows
                || t.stride != s.stride
                || t.cols != s.cols
                || t.start == s.start
                || inputs.len() != 1
            {
                return Err("invalid paired projection".into());
            }
            2
        } else {
            inputs.len()
        };
        // Bound host-side staging even if a caller submits an oversized batch.
        let Some(count) = s
            .rows
            .checked_mul(planes)
            .filter(|n| (1..=1_048_576).contains(n))
        else {
            return Ok(None);
        };
        if !(2..=32).contains(&planes) {
            return Ok(None);
        }
        if s.stride == 0 || inputs.iter().any(|v| v.len() != s.cols) {
            return Err("invalid grouped projection".into());
        }
        let weights = rows(data, s)?;
        let other = second
            .map(|t| rows(data, t).map(|w| (t.start, w)))
            .transpose()?;
        self.scores.resize(count, f32::NAN);
        self.scores.fill(f32::NAN);
        if !self
            .backend
            .project_group(s, weights, other, inputs, &mut self.scores)?
        {
            return Ok(None);
        }
        if self.backend.bytes() > self.backend.budget()
            || self.scores.iter().any(|y| !y.is_finite())
        {
            return Err("invalid grouped scores".into());
        }
        let key = (s.start, second.map(|t| t.start), planes);
        if !self.groups.contains(&key) {
            for (plane, scores) in self.scores.chunks_exact(s.rows).enumerate() {
                let (x, w) = match (plane, other) {
                    (1, Some((_, up))) => (&inputs[0], up),
                    _ => (&inputs[plane], weights),
                };
                macro_rules! check {
                    ($packed:ty) => {{
                        let a = <$packed>::new(x)?;
                        for (row, y) in w.chunks_exact(s.stride).zip(scores) {
                            if a.dot(s.kind, row)?.to_bits() != y.to_bits() {
                                return Err("grouped projection parity failure".into());
                            }
                        }
                    }};
                }
                match s.kind {
                    Kind::Q5_0 => check!(Packed32),
                    _ => check!(PackedK),
                }
            }
            self.groups.insert(key);
        }
        Ok(Some(&self.scores))
    }
    pub fn project(&mut self, s: Span, data: &[u8], x: &[f32]) -> Result<Option<&[f32]>, String> {
        let end = s
            .rows
            .checked_mul(s.stride)
            .and_then(|b| s.start.checked_add(b))
            .ok_or("invalid matrix")?;
        let weights = data.get(s.start..end).ok_or("short matrix")?;
        self.scores.resize(s.rows, f32::NAN);
        self.scores.fill(f32::NAN);
        if !self
            .backend
            .project(s.start, weights, x, &mut self.scores)?
        {
            return Ok(None);
        }
        if self.backend.bytes() > self.backend.budget()
            || self.scores.iter().any(|v| !v.is_finite())
        {
            return Err("invalid accelerator result".into());
        }
        // Validate before touching the residual or fused gate destination.
        if !self.verified.contains(&s.start) {
            let a = Packed32::new(x)?;
            for (row, score) in weights.chunks_exact(s.stride).zip(&self.scores) {
                if a.dot(Kind::Q5_0, row)?.to_bits() != score.to_bits() {
                    return Err("accelerator parity failure".into());
                }
            }
            self.verified.insert(s.start);
        }
        Ok(Some(&self.scores))
    }
}

pub(super) fn rows(data: &[u8], s: Span) -> Result<&[u8], String> {
    let end = s
        .rows
        .checked_mul(s.stride)
        .and_then(|n| s.start.checked_add(n))
        .ok_or("matrix extent overflow")?;
    data.get(s.start..end).ok_or_else(|| "short matrix".into())
}

impl Accelerator {
    pub fn finish_k(&mut self, s: Span, data: &[u8], x: &[f32]) -> Result<&[f32], String> {
        self.scores.resize(s.rows, f32::NAN);
        self.scores.fill(f32::NAN);
        self.backend.finish(&mut self.scores)?;
        if self.backend.bytes() > self.backend.budget()
            || self.scores.iter().any(|y| !y.is_finite())
        {
            return Err("invalid K projection".into());
        }
        if !self.verified.contains(&s.start) {
            let a = PackedK::new(x)?;
            for (w, y) in rows(data, s)?.chunks_exact(s.stride).zip(&self.scores) {
                if a.dot(s.kind, w)?.to_bits() != y.to_bits() {
                    return Err("K projection parity failure".into());
                }
            }
            self.verified.insert(s.start);
        }
        Ok(&self.scores)
    }

    pub fn project_k(&mut self, s: Span, data: &[u8], x: &[f32]) -> Result<Option<&[f32]>, String> {
        if !self
            .backend
            .start_k(s.kind, s.start, rows(data, s)?, x, s.rows)?
        {
            return Ok(None);
        }
        self.finish_k(s, data, x).map(Some)
    }

    pub fn finish_query(
        &mut self,
        s: Span,
        data: &[u8],
        x: &[f32],
        out: &mut [f32],
    ) -> Result<(), String> {
        out.fill(f32::NAN);
        self.backend.finish(out)?;
        if self.backend.bytes() > self.backend.budget() || !out.iter().all(|y| y.is_finite()) {
            return Err("invalid asynchronous result".into());
        }
        if !self.verified.contains(&s.start) {
            let a = Packed32::new(x)?;
            for (w, &y) in rows(data, s)?.chunks_exact(s.stride).zip(out.iter()) {
                if a.dot(s.kind, w)?.to_bits() != y.to_bits() {
                    return Err("query parity failure".into());
                }
            }
            self.verified.insert(s.start);
        }
        Ok(())
    }

    pub fn resident_ffn(
        &mut self,
        shapes: [Span; 3],
        data: &[u8],
        inputs: &[Vec<f32>],
    ) -> Result<Option<&[f32]>, String> {
        let [g, u, d] = shapes;
        let tokens = inputs.len();
        if !self.backend.supports_resident_ffn()
            || !(1..=128).contains(&tokens)
            || (tokens > 1 && !self.backend.supports_group(false))
            || !matches!(g.kind, Kind::Q4K | Kind::Q5_0)
            || g.kind != u.kind
            || !matches!(d.kind, Kind::Q4K | Kind::Q6K)
        {
            return Ok(None);
        }
        if g.rows != u.rows
            || g.cols != u.cols
            || g.stride != u.stride
            || d.cols != g.rows
            || [g.stride, d.stride, g.rows, d.rows].contains(&0)
            || inputs.iter().any(|x| x.len() != g.cols)
        {
            return Err("invalid resident FFN shape".into());
        }
        let Some(count) = d.rows.checked_mul(tokens).filter(|&n| n <= 1_048_576) else {
            return Ok(None);
        };
        let weights = [rows(data, g)?, rows(data, u)?, rows(data, d)?];
        self.scores.resize(count, f32::NAN);
        self.scores.fill(f32::NAN);
        if !self
            .backend
            .resident_ffn_batch(shapes, weights, inputs, &mut self.scores)?
        {
            return Ok(None);
        }
        if self.backend.bytes() > self.backend.budget()
            || self.scores.iter().any(|y| !y.is_finite())
        {
            return Err("invalid resident FFN result".into());
        }
        // Verify every output plane before mutating even one residual. A
        // successful decode launch cannot qualify a different prefill layout.
        let key = (shapes.map(|s| s.start), tokens);
        if !self.chains.contains(&key) {
            let mut activated = Vec::with_capacity(g.rows);
            for (x, scores) in inputs.iter().zip(self.scores.chunks_exact(d.rows)) {
                activated.clear();
                macro_rules! verify_gate {
                    ($packed:ty) => {{
                        let a = <$packed>::new(x)?;
                        for (gate, up) in weights[0]
                            .chunks_exact(g.stride)
                            .zip(weights[1].chunks_exact(u.stride))
                        {
                            activated.push(super::fusion::silu_mul(
                                a.dot(g.kind, gate)?,
                                a.dot(u.kind, up)?,
                            ));
                        }
                    }};
                }
                match g.kind {
                    Kind::Q5_0 => verify_gate!(Packed32),
                    _ => verify_gate!(PackedK),
                }
                let packed = PackedK::new(&activated)?;
                for (w, score) in weights[2].chunks_exact(d.stride).zip(scores) {
                    if packed.dot(d.kind, w)?.to_bits() != score.to_bits() {
                        return Err("resident FFN parity failure".into());
                    }
                }
            }
            self.chains.insert(key);
        }
        Ok(Some(&self.scores))
    }

    pub fn gate_up(
        &mut self,
        gate: Span,
        up: Span,
        data: &[u8],
        x: &[f32],
        out: &mut [f32],
    ) -> Result<bool, String> {
        let weights = [rows(data, gate)?, rows(data, up)?];
        out.fill(f32::NAN);
        if !self
            .backend
            .swiglu([gate.start, up.start], weights, x, out)?
        {
            return Ok(false);
        }
        if self.backend.bytes() > self.backend.budget() || !out.iter().all(|y| y.is_finite()) {
            return Err("invalid fused result".into());
        }
        if !self.fused.contains(&gate.start) {
            let a = Packed32::new(x)?;
            for ((g, u), &y) in weights[0]
                .chunks_exact(gate.stride)
                .zip(weights[1].chunks_exact(up.stride))
                .zip(out.iter())
            {
                let expected = super::fusion::silu_mul(a.dot(gate.kind, g)?, a.dot(up.kind, u)?);
                if expected.to_bits() != y.to_bits() {
                    return Err("fused parity failure".into());
                }
            }
            self.fused.insert(gate.start);
        }
        Ok(true)
    }
}

#[cfg(test)]
mod chain_tests {
    use super::*;

    struct Chain {
        scores: std::vec::IntoIter<f32>,
    }
    impl Q5Backend for Chain {
        fn budget(&self) -> usize {
            0
        }
        fn bytes(&self) -> usize {
            0
        }
        fn supports_resident_ffn(&self) -> bool {
            true
        }
        fn supports_group(&self, pair: bool) -> bool {
            !pair
        }
        fn resident_ffn_batch(
            &mut self,
            shapes: [Span; 3],
            weights: [&[u8]; 3],
            inputs: &[Vec<f32>],
            out: &mut [f32],
        ) -> Result<bool, String> {
            for (x, row) in inputs.iter().zip(out.chunks_exact_mut(shapes[2].rows)) {
                if !self.resident_ffn(shapes, weights, x, row)? {
                    return Ok(false);
                }
            }
            Ok(true)
        }
        fn project(
            &mut self,
            _: usize,
            _: &[u8],
            _: &[f32],
            _: &mut [f32],
        ) -> Result<bool, String> {
            unreachable!()
        }
        fn resident_ffn(
            &mut self,
            _: [Span; 3],
            _: [&[u8]; 3],
            _: &[f32],
            out: &mut [f32],
        ) -> Result<bool, String> {
            if let Some(value) = self.scores.next() {
                out.fill(value);
                Ok(true)
            } else {
                Ok(false)
            }
        }
    }

    #[test]
    fn resident_prefill_validates_every_plane_even_after_decode() {
        for (kind, stride) in [(Kind::Q5_0, 176), (Kind::Q4K, 144)] {
            let gate = Span {
                start: 0,
                kind,
                cols: 256,
                rows: 256,
                stride,
            };
            let up = Span {
                start: 256 * stride,
                ..gate
            };
            let down = Span {
                start: 512 * stride,
                kind: Kind::Q4K,
                cols: 256,
                rows: 1,
                stride: 144,
            };
            let shapes = [gate, up, down];
            let data = vec![0; down.start + down.stride];
            let x = [vec![1.; 256], vec![2.; 256]];
            let mut engine = Accelerator::new(Box::new(Chain {
                scores: vec![0., 0., 1., 0., 0.].into_iter(),
            }));
            assert_eq!(
                engine
                    .resident_ffn(shapes, &data, &x[..1])
                    .unwrap()
                    .unwrap(),
                &[0.]
            );
            assert!(engine.resident_ffn(shapes, &data, &x).is_err());
            assert_eq!(engine.chains.len(), 1);
            assert_eq!(
                engine.resident_ffn(shapes, &data, &x).unwrap().unwrap(),
                &[0., 0.]
            );
            assert_eq!(engine.chains.len(), 2);
            assert!(
                engine
                    .resident_ffn(shapes, &data, &[vec![0.; 255]])
                    .is_err()
            );
            let too_many = vec![vec![0.; 256]; 129];
            assert!(
                engine
                    .resident_ffn(shapes, &data, &too_many)
                    .unwrap()
                    .is_none()
            );
        }
    }

    #[test]
    fn resident_chain_guards_distinct_from_individual_projections() {
        let g = Span {
            start: 0,
            cols: 256,
            rows: 256,
            kind: Kind::Q4K,
            stride: 144,
        };
        let u = Span {
            start: g.rows * g.stride,
            ..g
        };
        let d = Span {
            start: 2 * u.start,
            rows: 2,
            kind: Kind::Q6K,
            stride: 210,
            ..g
        };
        let shapes = [g, u, d];
        let data = vec![0u8; d.start + d.rows * d.stride];
        let x = [vec![1.; 256]];
        let mut engine = Accelerator::new(Box::new(Chain {
            scores: vec![1., 0., f32::NAN].into_iter(),
        }));
        engine.verified.extend(shapes.map(|s| s.start));
        assert!(engine.resident_ffn(shapes, &data, &x).is_err());
        assert!(engine.chains.is_empty());
        assert_eq!(
            engine.resident_ffn(shapes, &data, &x).unwrap().unwrap(),
            &[0., 0.]
        );
        assert_eq!(engine.chains.len(), 1);
        assert!(engine.resident_ffn(shapes, &data, &x).is_err());
        assert!(engine.resident_ffn(shapes, &data, &x).unwrap().is_none());
    }
}
