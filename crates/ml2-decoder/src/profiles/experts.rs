//! Mixture-of-experts feed-forward for `lfm2moe`. The math is llama.cpp's
//! sigmoid-gated top-k routing: the bias changes which experts are chosen,
//! but the weights come from the unbiased probabilities.
//!
//! Determinism: every token's result depends only on that token's own
//! logits and on expert outputs accumulated in ascending expert order, so the
//! same token gives the same bits at any batch size and thread count.
use super::{Result, Span, fusion::silu_mul, plan::Experts};

/// The clamp llama.cpp applies to the sum of the selected probabilities.
const WEIGHT_FLOOR: f32 = 1. / 16384.;

/// Choose the experts for one token. Returns `(expert, weight)` in selection
/// order: highest biased score first, lowest index on a tie.
pub(super) fn route(logits: &[f32], bias: &[f32], used: usize) -> Result<Vec<(usize, f32)>> {
    let n = logits.len();
    if n == 0 || bias.len() != n || used == 0 || used > n {
        return Err("invalid expert routing shape".into());
    }
    if logits.iter().chain(bias).any(|v| !v.is_finite()) {
        return Err("invalid expert routing values".into());
    }
    let p: Vec<f32> = logits.iter().map(|&l| 1. / (1. + (-l).exp())).collect();
    let score = |e: usize| p[e] + bias[e];
    let mut order: Vec<usize> = (0..n).collect();
    order.sort_by(|&a, &b| score(b).total_cmp(&score(a)).then(a.cmp(&b)));
    order.truncate(used);
    let total: f32 = order.iter().map(|&e| p[e]).sum();
    let denom = total.max(WEIGHT_FLOOR);
    Ok(order.into_iter().map(|e| (e, p[e] / denom)).collect())
}

/// Fixed-order dot product: the same accumulation for every call.
fn dot(a: &[f32], b: &[f32]) -> f32 {
    a.iter().zip(b).fold(0., |sum, (x, y)| sum + x * y)
}

/// Add the expert mixture to `x` for each row of `z` (already normalized).
/// `project(span, inputs, out, gated)` computes `out = span · input`, or with
/// `gated` multiplies the activation already in `out` by it (SwiGLU). Every
/// projection reads one expert's rows in file layout.
pub(super) fn mixture<P>(
    layer: &Experts,
    router: &[f32],
    bias: &[f32],
    z: &[Vec<f32>],
    x: &mut [Vec<f32>],
    project: &mut P,
) -> Result<()>
where
    P: FnMut(Span, &[Vec<f32>], &mut [Vec<f32>], bool) -> Result<()>,
{
    let width = layer.router.cols;
    if z.len() != x.len()
        || z.iter().chain(x.iter()).any(|row| row.len() != width)
        || router.len() != layer.count * width
        || bias.len() != layer.count
    {
        return Err("expert input shape mismatch".into());
    }
    // Route each token from its own logits, with experts in index order.
    let mut routes = Vec::with_capacity(z.len());
    for row in z {
        let logits: Vec<f32> = router.chunks_exact(width).map(|r| dot(r, row)).collect();
        let mut picks = route(&logits, bias, layer.used)?;
        picks.sort_by_key(|&(e, _)| e);
        routes.push(picks);
    }
    let mut groups: Vec<Vec<(usize, f32)>> = vec![Vec::new(); layer.count];
    for (t, picks) in routes.iter().enumerate() {
        for &(e, w) in picks {
            groups[e].push((t, w));
        }
    }
    // Expert outputs are summed per token in ascending expert order, then
    // added to the residual once.
    let mut acc = vec![vec![0f32; width]; z.len()];
    for (e, group) in groups.iter().enumerate() {
        if group.is_empty() {
            continue;
        }
        let inputs: Vec<Vec<f32>> = group.iter().map(|&(t, _)| z[t].clone()).collect();
        let gate = layer.part(layer.gate, e);
        let up = layer.part(layer.up, e);
        let down = layer.part(layer.down, e);
        let mut hidden = vec![vec![0f32; gate.rows]; group.len()];
        project(gate, &inputs, &mut hidden, false)?;
        project(up, &inputs, &mut hidden, true)?;
        let mut outputs = vec![vec![0f32; down.rows]; group.len()];
        project(down, &hidden, &mut outputs, false)?;
        for (&(t, w), y) in group.iter().zip(&outputs) {
            for (a, v) in acc[t].iter_mut().zip(y) {
                *a += w * v;
            }
        }
    }
    for (row, a) in x.iter_mut().zip(&acc) {
        for (v, add) in row.iter_mut().zip(a) {
            *v += add;
        }
    }
    Ok(())
}

impl super::Model {
    /// The expert feed-forward of one block, added to `x`. Expert stacks are
    /// read in file layout through `project_file`, never a repacked copy.
    pub(super) fn expert_residual(
        &mut self,
        layer: Experts,
        z: &[Vec<f32>],
        x: &mut [Vec<f32>],
    ) -> Result<()> {
        let router = self.tensor(layer.router)?;
        let bias = self.tensor(layer.bias)?;
        let reader = &mut self.reader;
        let pool = &mut self.pool;
        mixture(
            &layer,
            &router,
            &bias,
            z,
            x,
            &mut |span, input, out, gated| {
                if gated {
                    reader.project_file(pool, span, input, out, silu_mul)
                } else {
                    reader.project_file(pool, span, input, out, |_, v| v)
                }
            },
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use ml_tensor::gguf::Kind;
    use std::collections::HashMap;

    #[test]
    fn bias_changes_the_choice_but_not_the_weight_source() {
        // Expert 0 has the larger probability. The bias on expert 1 makes it
        // the one selected, and its weight is its own probability over the
        // selected sum, so one expert gets weight 1.
        let picked = route(&[2.0, 0.0, -3.0], &[0.0, 0.5, 0.0], 1).unwrap();
        assert_eq!(picked.len(), 1);
        assert_eq!(picked[0].0, 1);
        assert!((picked[0].1 - 1.0).abs() < 1e-6);
        // Without the bias the larger probability wins.
        assert_eq!(route(&[2.0, 0.0, -3.0], &[0.0; 3], 1).unwrap()[0].0, 0);
        // Two picks: weights are the probabilities over their sum.
        let two = route(&[2.0, 0.0, -3.0], &[0.0, 0.5, 0.0], 2).unwrap();
        let sum: f32 = two.iter().map(|p| p.1).sum();
        assert!((sum - 1.0).abs() < 1e-6);
        assert_eq!(two[0].0, 1);
    }

    #[test]
    fn exact_ties_go_to_the_lower_index() {
        let picked = route(&[0.0, 0.0, -5.0, 0.0], &[0.0; 4], 2).unwrap();
        let order: Vec<usize> = picked.iter().map(|p| p.0).collect();
        assert_eq!(order, [0, 1]);
        assert_eq!(route(&[1.0, 1.0], &[0.25, 0.25], 1).unwrap()[0].0, 0);
    }

    #[test]
    fn tiny_probability_mass_is_clamped() {
        let picked = route(&[-30.0, -30.0], &[0.0; 2], 2).unwrap();
        let sum: f32 = picked.iter().map(|p| p.1).sum();
        assert!(sum.is_finite() && sum < 1e-3, "{sum}");
        assert!(route(&[f32::NAN, 0.0], &[0.0; 2], 1).is_err());
        assert!(route(&[0.0, 0.0], &[0.0, f32::INFINITY], 1).is_err());
        assert!(route(&[0.0, 0.0], &[0.0; 2], 3).is_err());
    }

    /// A row-major f32 matrix standing in for one expert projection.
    fn matrix_span(start: usize, rows: usize, cols: usize) -> Span {
        Span {
            start,
            cols,
            rows,
            kind: Kind::F32,
            stride: cols * 4,
        }
    }

    fn lcg(state: &mut u64) -> f32 {
        *state = state
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        ((*state >> 40) as f32 / (1u64 << 24) as f32) - 0.5
    }

    /// Scalar reference: per token, per selected expert, no grouping.
    fn reference(
        mats: &HashMap<usize, Vec<f32>>,
        layer: &Experts,
        router: &[f32],
        bias: &[f32],
        z: &[Vec<f32>],
        x: &mut [Vec<f32>],
    ) {
        let width = layer.router.cols;
        let matvec = |s: Span, v: &[f32]| -> Vec<f32> {
            let m = &mats[&s.start];
            (0..s.rows)
                .map(|r| (0..s.cols).map(|c| m[r * s.cols + c] * v[c]).sum())
                .collect()
        };
        for (t, row) in z.iter().enumerate() {
            let mut logits = Vec::new();
            for e in 0..layer.count {
                logits.push(
                    (0..width)
                        .map(|c| router[e * width + c] * row[c])
                        .sum::<f32>(),
                );
            }
            // Brute-force selection, independent of `route`.
            let p: Vec<f32> = logits.iter().map(|l| 1. / (1. + (-l).exp())).collect();
            let mut idx: Vec<usize> = (0..layer.count).collect();
            idx.sort_by(|&a, &b| {
                (p[b] + bias[b])
                    .partial_cmp(&(p[a] + bias[a]))
                    .unwrap()
                    .then(a.cmp(&b))
            });
            let chosen = &idx[..layer.used];
            let denom = chosen.iter().map(|&e| p[e]).sum::<f32>().max(WEIGHT_FLOOR);
            for &e in chosen {
                let gate = layer.part(layer.gate, e);
                let up = layer.part(layer.up, e);
                let down = layer.part(layer.down, e);
                let g = matvec(gate, row);
                let u = matvec(up, row);
                let h: Vec<f32> = g.iter().zip(&u).map(|(&g, &u)| silu_mul(g, u)).collect();
                let y = matvec(down, &h);
                let w = p[e] / denom;
                for (xv, yv) in x[t].iter_mut().zip(&y) {
                    *xv += w * yv;
                }
            }
        }
    }

    #[test]
    fn mixture_matches_the_scalar_reference_for_any_grouping() {
        let (width, hidden, count, used) = (8usize, 4usize, 6usize, 2usize);
        let mut state = 7u64;
        let mut mats: HashMap<usize, Vec<f32>> = HashMap::new();
        let stacks = [
            (0usize, hidden, width),
            (1 << 20, hidden, width),
            (2 << 20, width, hidden),
        ];
        let mut layer_spans = Vec::new();
        for (base, rows, cols) in stacks {
            let stack = matrix_span(base, rows * count, cols);
            layer_spans.push(stack);
            for e in 0..count {
                let part = Experts {
                    router: stack,
                    bias: stack,
                    gate: stack,
                    up: stack,
                    down: stack,
                    count,
                    used,
                    hidden,
                }
                .part(stack, e);
                mats.insert(
                    part.start,
                    (0..part.rows * cols).map(|_| lcg(&mut state)).collect(),
                );
            }
        }
        let router: Vec<f32> = (0..count * width).map(|_| lcg(&mut state) * 4.).collect();
        // Expert 5 gets a bias that moves it into the chosen set.
        let bias: Vec<f32> = (0..count).map(|e| if e == 5 { 0.6 } else { 0.0 }).collect();
        let z: Vec<Vec<f32>> = (0..7)
            .map(|_| (0..width).map(|_| lcg(&mut state)).collect())
            .collect();
        let layer = Experts {
            router: matrix_span(3 << 20, count, width),
            bias: matrix_span(4 << 20, count, 1),
            gate: layer_spans[0],
            up: layer_spans[1],
            down: layer_spans[2],
            count,
            used,
            hidden,
        };
        let start: Vec<Vec<f32>> = (0..z.len()).map(|t| vec![t as f32 * 0.01; width]).collect();
        let mut got = start.clone();
        let mut project =
            |s: Span, input: &[Vec<f32>], out: &mut [Vec<f32>], gated: bool| -> Result<()> {
                let m = &mats[&s.start];
                for (x, y) in input.iter().zip(out.iter_mut()) {
                    for (r, slot) in y.iter_mut().enumerate() {
                        let v: f32 = (0..s.cols).map(|c| m[r * s.cols + c] * x[c]).sum();
                        *slot = if gated { silu_mul(*slot, v) } else { v };
                    }
                }
                Ok(())
            };
        mixture(&layer, &router, &bias, &z, &mut got, &mut project).unwrap();
        let mut want = start;
        reference(&mats, &layer, &router, &bias, &z, &mut want);
        for (g, w) in got.iter().zip(&want) {
            for (a, b) in g.iter().zip(w) {
                assert!((a - b).abs() < 1e-4, "{a} vs {b}");
            }
        }
        // Single-token calls give the same bits as the batched call.
        for (t, row) in z.iter().enumerate() {
            let mut one = vec![vec![t as f32 * 0.01; width]];
            mixture(
                &layer,
                &router,
                &bias,
                std::slice::from_ref(row),
                &mut one,
                &mut project,
            )
            .unwrap();
            assert_eq!(one[0], got[t], "token {t}");
        }
    }
}
