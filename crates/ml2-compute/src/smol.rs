//! Fixed SmolLM2-135M forward graph. No device addresses enter the public API.
//! All spans use f32 element offsets within one per-request arena.
use std::time::{Duration, Instant};

pub const CONTEXT: usize = 16;
pub const VOCAB: usize = 49152;
const D: usize = 576;
const KV: usize = 192;
const FF: usize = 1536;
const LAYERS: usize = 30;
pub(crate) const LANES: usize = 64;
const CHUNK: usize = 4096;
pub(crate) const GUARD: u32 = 0x7fc0_51a7;

#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct Span {
    pub start: usize,
    pub len: usize,
}
impl Span {
    fn part(self, i: usize, len: usize) -> Self {
        assert!(i <= self.len && len <= self.len - i);
        Self {
            start: self.start + i,
            len,
        }
    }
    pub fn end(self) -> usize {
        self.start + self.len
    }
    pub fn get(self, x: &[f32]) -> &[f32] {
        &x[self.start..self.end()]
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(crate) enum Kind {
    Dot(usize),
    Reduce(usize),
    Norm,
    Rope,
    Add,
    SiluGate,
    Scores,
    Softmax,
    Values,
}
#[derive(Clone, Copy, Debug)]
pub(crate) struct Op {
    pub kind: Kind,
    pub a: Span,
    pub b: Span,
    pub aux: Span,
    pub out: Span,
}
impl Op {
    fn new(kind: Kind, a: Span, b: Span, out: Span) -> Self {
        Self {
            kind,
            a,
            b,
            aux: Span::default(),
            out,
        }
    }
    // Check the complete read and write regions before emitting any packet.
    pub fn valid(self, len: usize) -> bool {
        let Self {
            kind,
            a,
            b,
            aux,
            out,
        } = self;
        if out.len == 0
            || out.len > CHUNK * LANES
            || out.end() > len
            || [a, b, aux]
                .iter()
                .any(|s| s.end() > len || (s.start < out.end() && out.start < s.end()))
        {
            return false;
        }
        let n = out.len;
        match kind {
            Kind::Dot(w) => {
                matches!(w, D | FF)
                    && a.len == n * (w / LANES)
                    && b.len == w
                    && n.is_multiple_of(LANES)
                    && n / LANES <= CHUNK
            }
            Kind::Reduce(k) => k == LANES && a.len == n * k && n <= CHUNK,
            Kind::Norm => a.len == D && b.len == D && aux.len == 1 && n == D,
            Kind::Rope => matches!(n, 64 | D) && a.len == n && b.len == n,
            Kind::Add => a.len == D && b.len == D && n == D,
            Kind::SiluGate => a.len == FF && b.len == FF && n == FF,
            Kind::Scores => {
                n.is_multiple_of(3) && n <= 3 * CONTEXT && a.len == 64 * (n / 3) && b.len == 192
            }
            Kind::Softmax => n.is_multiple_of(3) && n <= 3 * CONTEXT && a.len == n,
            Kind::Values => {
                n == 192
                    && b.len.is_multiple_of(3)
                    && (1..=CONTEXT).contains(&(b.len / 3))
                    && a.len == (b.len / 3 - 1) * KV + 64
            }
        }
    }
}

struct Layout {
    len: usize,
    guards: Vec<usize>,
}
impl Layout {
    fn alloc(&mut self, len: usize) -> Span {
        let start = (self.len + 1).next_multiple_of(16);
        self.len = start + len + 1;
        self.guards.extend([start - 1, start + len]);
        Span { start, len }
    }
}
struct Layer {
    norm: Span,
    q: Span,
    k: Span,
    v: Span,
    o: Span,
    ff_norm: Span,
    gate: Span,
    up: Span,
    down: Span,
    keys: Span,
    values: Span,
}
struct Scratch {
    partial: Span,
    sum: Span,
    norm: Span,
    q: Span,
    k: Span,
    rotated: Span,
    scores: Span,
    prob: Span,
    attn: Span,
    mix: Span,
    residual: Span,
    gate: Span,
    up: Span,
    hidden: Span,
    down: Span,
    x: Span,
    logits: Span,
}
pub struct Model {
    pub(crate) memory: Vec<f32>,
    pub(crate) guards: Vec<usize>,
    embedding: Span,
    norm: Span,
    layers: Vec<Layer>,
    angles: Span,
    s: Scratch,
}
impl Model {
    /// The caller verifies the checkpoint and decodes each tensor exactly once.
    pub fn load(
        mut tensor: impl FnMut(&str, usize, &mut [f32]) -> Result<(), String>,
    ) -> Result<Self, String> {
        let mut layout = Layout {
            len: 0,
            guards: vec![],
        };
        let mut weights = vec![];
        let mut weight = |name: String, rows, cols| {
            let span = layout.alloc(rows * cols);
            weights.push((name, cols, span));
            span
        };
        let embedding = weight("token_embd.weight".into(), VOCAB, D);
        let norm = weight("output_norm.weight".into(), 1, D);
        let mut layers: Vec<_> = (0..LAYERS)
            .map(|i| {
                let mut w = |name: &str, r, c| weight(format!("blk.{i}.{name}.weight"), r, c);
                Layer {
                    norm: w("attn_norm", 1, D),
                    q: w("attn_q", D, D),
                    k: w("attn_k", KV, D),
                    v: w("attn_v", KV, D),
                    o: w("attn_output", D, D),
                    ff_norm: w("ffn_norm", 1, D),
                    gate: w("ffn_gate", FF, D),
                    up: w("ffn_up", FF, D),
                    down: w("ffn_down", D, FF),
                    keys: Span::default(),
                    values: Span::default(),
                }
            })
            .collect();
        for l in &mut layers {
            l.keys = layout.alloc(CONTEXT * KV);
            l.values = layout.alloc(CONTEXT * KV);
        }
        let angles = layout.alloc(CONTEXT * D);
        let mut buf = |n| layout.alloc(n);
        let s = Scratch {
            partial: buf(CHUNK * LANES),
            sum: buf(1),
            norm: buf(D),
            q: buf(D),
            k: buf(KV),
            rotated: buf(D),
            scores: buf(3 * CONTEXT),
            prob: buf(3 * CONTEXT),
            attn: buf(D),
            mix: buf(D),
            residual: buf(D),
            gate: buf(FF),
            up: buf(FF),
            hidden: buf(FF),
            down: buf(D),
            x: buf(D),
            logits: buf(VOCAB),
        };
        let mut memory = Vec::new();
        memory
            .try_reserve_exact(layout.len)
            .map_err(|_| "Smol arena allocation failed")?;
        memory.resize(layout.len, f32::from_bits(GUARD));
        for (name, cols, span) in weights {
            let dst = &mut memory[span.start..span.end()];
            tensor(&name, cols, dst)?;
            if !dst.iter().all(|v| v.is_finite()) {
                return Err(format!("invalid tensor {name}"));
            }
        }
        let inc = 100000f32.powf(-2. / 64.);
        for pos in 0..CONTEXT {
            for head in 0..9 {
                let mut theta = pos as f32;
                for i in 0..32 {
                    let j = angles.start + pos * D + head * 64 + i * 2;
                    let (sin, cos) = theta.sin_cos();
                    memory[j] = cos;
                    memory[j + 1] = sin;
                    theta *= inc;
                }
            }
        }
        Ok(Self {
            memory,
            guards: layout.guards,
            embedding,
            norm,
            layers,
            angles,
            s,
        })
    }
    pub fn bytes(&self) -> usize {
        self.memory.len() * 4
    }
}

impl Scratch {
    fn project(&self, ops: &mut Vec<Op>, weights: Span, x: Span, y: Span) {
        let tiles = LANES;
        let p = self.partial.part(0, tiles * y.len);
        ops.push(Op::new(Kind::Dot(x.len), weights, x, p));
        ops.push(Op::new(Kind::Reduce(tiles), p, Span::default(), y));
    }
    fn normalize(&self, ops: &mut Vec<Op>, x: Span, weight: Span) {
        self.project(ops, x, x, self.sum);
        let mut op = Op::new(Kind::Norm, x, weight, self.norm);
        op.aux = self.sum;
        ops.push(op);
    }
    fn layer(&self, l: &Layer, x: Span, angles: Span, pos: usize) -> Vec<Op> {
        let mut ops = Vec::with_capacity(56);
        let n = pos + 1;
        self.normalize(&mut ops, x, l.norm);
        self.project(&mut ops, l.q, self.norm, self.q);
        self.project(&mut ops, l.k, self.norm, self.k);
        self.project(&mut ops, l.v, self.norm, l.values.part(pos * KV, KV));
        ops.push(Op::new(Kind::Rope, self.q, angles, self.rotated));
        for h in 0..3 {
            ops.push(Op::new(
                Kind::Rope,
                self.k.part(h * 64, 64),
                angles.part(0, 64),
                l.keys.part((h * CONTEXT + pos) * 64, 64),
            ));
        }
        // Three query heads share each KV head. Issue one set of packets
        // per KV head and keep each query's softmax independent.
        for kv in 0..3 {
            let scores = self.scores.part(0, 3 * n);
            let prob = self.prob.part(0, 3 * n);
            ops.push(Op::new(
                Kind::Scores,
                l.keys.part(kv * CONTEXT * 64, n * 64),
                self.rotated.part(kv * 192, 192),
                scores,
            ));
            ops.push(Op::new(Kind::Softmax, scores, Span::default(), prob));
            ops.push(Op::new(
                Kind::Values,
                l.values.part(kv * 64, pos * KV + 64),
                prob,
                self.attn.part(kv * 192, 192),
            ));
        }
        self.project(&mut ops, l.o, self.attn, self.mix);
        ops.push(Op::new(Kind::Add, x, self.mix, self.residual));
        self.normalize(&mut ops, self.residual, l.ff_norm);
        self.project(&mut ops, l.gate, self.norm, self.gate);
        self.project(&mut ops, l.up, self.norm, self.up);
        ops.push(Op::new(Kind::SiluGate, self.gate, self.up, self.hidden));
        self.project(&mut ops, l.down, self.hidden, self.down);
        ops.push(Op::new(Kind::Add, self.residual, self.down, self.x));
        ops
    }
}

pub struct Run {
    pub tokens: Vec<usize>,
    pub logits: Vec<Vec<f32>>,
    pub layers: Vec<Vec<f32>>,
    pub dispatches: usize,
    pub first: Duration,
    pub elapsed: Duration,
}

impl Model {
    pub(crate) fn infer(
        &self,
        prompt: &[usize],
        limit: usize,
        trace: bool,
        mut batch: impl FnMut(&[Op], Option<Span>) -> Result<Vec<f32>, String>,
    ) -> Result<Run, String> {
        if prompt.is_empty()
            || prompt.iter().any(|&t| t >= VOCAB)
            || limit == 0
            || prompt.len() > CONTEXT
            || limit > CONTEXT + 1 - prompt.len()
        {
            return Err("invalid token or context limit".into());
        }
        let started = Instant::now();
        let mut r = Run {
            tokens: vec![],
            logits: vec![],
            layers: vec![],
            dispatches: 0,
            first: Duration::ZERO,
            elapsed: Duration::ZERO,
        };
        let s = &self.s;
        for pos in 0..prompt.len() + limit - 1 {
            let token = if pos < prompt.len() {
                prompt[pos]
            } else {
                *r.tokens.last().unwrap()
            };
            let mut x = self.embedding.part(token * D, D);
            let angles = self.angles.part(pos * D, D);
            for (i, l) in self.layers.iter().enumerate() {
                let ops = s.layer(l, x, angles, pos);
                r.dispatches += ops.len();
                let result = batch(&ops, trace.then_some(s.x))
                    .map_err(|e| format!("position {pos} layer {i}: {e}"))?;
                if trace {
                    r.layers.push(result);
                }
                x = s.x;
            }
            if pos + 1 < prompt.len() {
                continue;
            }
            let mut ops = Vec::new();
            s.normalize(&mut ops, x, self.norm);
            let mut logits = Vec::with_capacity(VOCAB);
            for first in (0..VOCAB).step_by(CHUNK) {
                let out = s.logits.part(first, CHUNK);
                s.project(
                    &mut ops,
                    self.embedding.part(first * D, CHUNK * D),
                    s.norm,
                    out,
                );
                r.dispatches += ops.len();
                logits.extend(batch(&ops, Some(out))?);
                ops.clear();
            }
            if logits.len() != VOCAB || !logits.iter().all(|v| v.is_finite()) {
                return Err("invalid logits".into());
            }
            let mut best = 0;
            for j in 1..VOCAB {
                if logits[j] > logits[best] {
                    best = j;
                }
            }
            r.tokens.push(best);
            r.logits.push(logits);
            if r.tokens.len() == 1 {
                r.first = started.elapsed();
            }
            if best == 2 {
                break;
            }
        }
        r.elapsed = started.elapsed();
        Ok(r)
    }
}

impl Model {
    /// Dispatch only on the verified Android path. There is no implicit CPU fallback.
    pub fn adreno(mut self, prompt: &[usize], limit: usize) -> Result<Run, String> {
        self.run_device(prompt, limit, false)
    }
    /// Keep a pristine host copy for the subsequent scalar reference.
    pub fn adreno_traced(&mut self, prompt: &[usize], limit: usize) -> Result<Run, String> {
        self.run_device(prompt, limit, true)
    }
    fn run_device(&mut self, prompt: &[usize], limit: usize, trace: bool) -> Result<Run, String> {
        #[cfg(all(target_os = "android", target_arch = "aarch64"))]
        return crate::device::run_smol(self, prompt, limit, trace);
        #[cfg(not(all(target_os = "android", target_arch = "aarch64")))]
        {
            let _ = (prompt, limit, trace);
            Err("Adreno requires Android ARM64".into())
        }
    }
    /// Independent scalar arithmetic for offline tests and explicit validation.
    /// Consume the host arena so reference data cannot seed a device run.
    pub fn reference(mut self, prompt: &[usize], limit: usize) -> Result<Run, String> {
        let mut data = std::mem::take(&mut self.memory);
        let mut run = self.infer(prompt, limit, true, |ops, read| {
            for &op in ops {
                if !op.valid(data.len()) {
                    return Err(format!("invalid op {op:?}"));
                }
                op.reference(&mut data);
            }
            Ok(read.map_or_else(Vec::new, |s| s.get(&data).to_vec()))
        })?;
        if self.guards.iter().any(|&i| data[i].to_bits() != GUARD) {
            return Err("arena guard changed".into());
        }
        run.dispatches = 0;
        Ok(run)
    }
}

impl Op {
    fn reference(self, data: &mut [f32]) {
        let a = self.a.get(data);
        let b = self.b.get(data);
        let mut out = vec![0.; self.out.len];
        match self.kind {
            Kind::Dot(w) => {
                for (i, v) in out.iter_mut().enumerate() {
                    let step = w / LANES;
                    let base = i * step;
                    let col = base % w;
                    *v = a[base..base + step]
                        .iter()
                        .zip(&b[col..col + step])
                        .map(|(x, y)| x * y)
                        .sum();
                }
            }
            Kind::Reduce(k) => {
                for (v, items) in out.iter_mut().zip(a.chunks_exact(k)) {
                    *v = items.iter().sum()
                }
            }
            Kind::Norm => {
                let scale = (data[self.aux.start] / 576. + 1e-5).sqrt().recip();
                for i in 0..out.len() {
                    out[i] = a[i] * scale * b[i]
                }
            }
            Kind::Rope => {
                for i in (0..out.len()).step_by(2) {
                    out[i] = a[i] * b[i] - a[i + 1] * b[i + 1];
                    out[i + 1] = a[i] * b[i + 1] + a[i + 1] * b[i];
                }
            }
            Kind::SiluGate => {
                for i in 0..out.len() {
                    out[i] = a[i] / (1. + (-a[i]).exp()) * b[i]
                }
            }
            Kind::Add => {
                for i in 0..out.len() {
                    out[i] = a[i] + b[i]
                }
            }
            Kind::Scores => {
                let n = out.len() / 3;
                for (row, q) in out.chunks_exact_mut(n).zip(b.as_chunks::<64>().0) {
                    for (v, k) in row.iter_mut().zip(a.as_chunks::<64>().0) {
                        *v = k.iter().zip(q).map(|(x, y)| x * y).sum::<f32>() * 0.125;
                    }
                }
            }
            Kind::Softmax => {
                let n = a.len() / 3;
                for (row, x) in out.chunks_exact_mut(n).zip(a.chunks_exact(n)) {
                    let max = x.iter().copied().fold(f32::NEG_INFINITY, f32::max);
                    for (v, x) in row.iter_mut().zip(x) {
                        *v = (x - max).exp()
                    }
                    let sum = row.iter().sum::<f32>();
                    for v in row {
                        *v /= sum
                    }
                }
            }
            Kind::Values => {
                for (row, prob) in out
                    .as_chunks_mut::<64>()
                    .0
                    .iter_mut()
                    .zip(b.chunks_exact(b.len() / 3))
                {
                    for (i, v) in row.iter_mut().enumerate() {
                        *v = prob
                            .iter()
                            .enumerate()
                            .map(|(j, p)| a[j * KV + i] * p)
                            .sum();
                    }
                }
            }
        }
        data[self.out.start..self.out.end()].copy_from_slice(&out);
    }
}

impl Run {
    /// Validate all residual states and the complete vocabulary at every
    /// generated position. A matching top token alone is insufficient.
    pub fn verify(&self, reference: &Run) -> Result<f32, String> {
        if self.dispatches == 0
            || reference.dispatches != 0
            || self.tokens != reference.tokens
            || self.layers.is_empty()
            || self.logits.is_empty()
            || self.logits.len() != self.tokens.len()
            || !self.layers.len().is_multiple_of(LAYERS)
            || self.layers.len() != reference.layers.len()
            || self.logits.len() != reference.logits.len()
        {
            return Err(format!(
                "token or trace mismatch: {:?} vs {:?}",
                self.tokens, reference.tokens
            ));
        }
        let mut worst = 0f32;
        for (kind, width, device, cpu) in [
            ("layer", D, &self.layers, &reference.layers),
            ("logits", VOCAB, &self.logits, &reference.logits),
        ] {
            for (i, (x, y)) in device.iter().zip(cpu).enumerate() {
                if x.len() != y.len() || x.len() != width {
                    return Err("trace size mismatch".into());
                }
                let mut err = 0f64;
                let mut norm = 0f64;
                for (&a, &b) in x.iter().zip(y) {
                    err += f64::from(a - b).powi(2);
                    norm += f64::from(b).powi(2);
                }
                let rel = (err / norm.max(1e-24)).sqrt() as f32;
                if !rel.is_finite() || rel > 0.001 {
                    return Err(format!("{kind} {i} relative L2 {rel}"));
                }
                worst = worst.max(rel);
            }
        }
        Ok(worst)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::kernel::a8xx::{Image, inference::smol::build};
    include!("../tests/common/execute.rs");

    fn check(kind: Kind, a_len: usize, b_len: usize, n: usize) {
        let mut layout = Layout {
            len: 0,
            guards: vec![],
        };
        let mut op = Op::new(
            kind,
            layout.alloc(a_len),
            layout.alloc(b_len),
            layout.alloc(n),
        );
        if kind == Kind::Norm {
            op.aux = layout.alloc(1);
        }
        let base = 0x1_ffff_ff00;
        let d = build(op, base, layout.len).unwrap();
        assert!(build(op, base, op.out.end() - 1).is_err());
        assert!(
            build(
                Op {
                    out: Span {
                        start: op.a.start,
                        len: n
                    },
                    ..op
                },
                base,
                layout.len
            )
            .is_err()
        );
        let mut data: Vec<_> = (0..layout.len)
            .map(|i| ((i * 71 % 397) as f32 - 198.) * 0.005)
            .collect();
        if kind == Kind::Norm {
            data[op.aux.start] = 12.;
        }
        let mut expected = data.clone();
        op.reference(&mut expected);
        // The device uses interleaved column groups for coalesced reads.
        if let Kind::Dot(w) = kind {
            for i in 0..n {
                let k = LANES;
                expected[op.out.start + i] = (0..w / LANES)
                    .map(|j| {
                        let col = i % k + j * k;
                        data[op.a.start + (i / k) * w + col] * data[op.b.start + col]
                    })
                    .sum();
            }
        }
        let mut written = vec![false; n];
        for group in 0..d.groups {
            for local in 0..64 {
                let idx = if matches!(kind, Kind::Dot(_) | Kind::Scores) {
                    local
                } else {
                    group * 64 + local
                };
                execute_lane(&d.image, &d.constants, group, local, idx, |addr, store| {
                    assert_eq!(addr % 4, 0);
                    let i = ((addr - base) / 4) as usize;
                    let contains = |s: Span| (s.start..s.end()).contains(&i);
                    if let Some(v) = store {
                        assert!(contains(op.out));
                        assert!(!std::mem::replace(&mut written[i - op.out.start], true));
                        data[i] = f32::from_bits(v);
                        0
                    } else {
                        assert!([op.a, op.b, op.aux].into_iter().any(contains));
                        data[i].to_bits()
                    }
                });
            }
        }
        assert!(written.into_iter().all(|v| v));
        for (&got, &want) in op.out.get(&data).iter().zip(op.out.get(&expected)) {
            assert!((got - want).abs() < 1e-5, "{kind:?}: {got} vs {want}");
        }
    }
    #[test]
    fn verifier_rejects_missing_layers_drift_and_wrong_tokens() {
        let make = |dispatches| Run {
            tokens: vec![7],
            layers: vec![vec![1.; D]; LAYERS],
            logits: vec![vec![1.; VOCAB]],
            first: Duration::ZERO,
            elapsed: Duration::ZERO,
            dispatches,
        };
        let cpu = make(0);
        let mut gpu = make(1);
        assert_eq!(gpu.verify(&cpu), Ok(0.));
        gpu.tokens[0] = 8;
        assert!(gpu.verify(&cpu).is_err());
        gpu.tokens[0] = 7;
        gpu.logits[0][0] = f32::NAN;
        assert!(gpu.verify(&cpu).is_err());
        gpu.logits[0][0] = 9.;
        assert!(gpu.verify(&cpu).is_err());
        gpu.logits[0][0] = 1.;
        gpu.layers.pop();
        assert!(gpu.verify(&cpu).is_err());
    }

    #[test]
    fn model_kernels_cover_all_lanes_and_only_valid_spans() {
        for w in [D, FF] {
            check(Kind::Dot(w), w * 3, w, 3 * LANES);
            check(Kind::Reduce(LANES), LANES * 129, 0, 129);
        }
        check(Kind::Norm, D, D, D);
        check(Kind::Rope, D, D, D);
        check(Kind::Rope, 64, 64, 64);
        check(Kind::Add, D, D, D);
        check(Kind::SiluGate, FF, FF, FF);
        for n in [1, 2, 3, 7, CONTEXT] {
            check(Kind::Scores, n * 64, 192, 3 * n);
            check(Kind::Softmax, 3 * n, 0, 3 * n);
            check(Kind::Values, (n - 1) * KV + 64, 3 * n, 192);
        }
    }
}
