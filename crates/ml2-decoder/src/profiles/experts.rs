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

/// Scalar reference for the router: one dot per expert row.
#[cfg(any(test, not(target_arch = "aarch64")))]
fn scalar_logits(router: &[f32], count: usize, width: usize, row: &[f32]) -> Vec<f32> {
    (0..count)
        .map(|e| dot(&router[e * width..(e + 1) * width], row))
        .collect()
}

/// NEON router: four experts per pass, one per lane. Each lane adds its
/// products in column order, as `dot` does. Multiply and add are separate
/// instructions, so no fused rounding.
#[cfg(target_arch = "aarch64")]
fn router_logits(router: &[f32], count: usize, width: usize, row: &[f32]) -> Vec<f32> {
    use std::arch::aarch64::{vaddq_f32, vdupq_n_f32, vld1q_f32, vmulq_f32, vst1q_f32};
    let mut out = vec![0f32; count];
    let blocks = count / 4 * 4;
    for e in (0..blocks).step_by(4) {
        let mut lanes = [0f32; 4];
        // SAFETY: the loads read `lanes`, and the store writes `out[e..e + 4]`,
        // which is inside `out` because `e + 4 <= blocks <= count`.
        unsafe {
            let mut acc = vdupq_n_f32(0.);
            for (c, &x) in row.iter().enumerate() {
                for (l, lane) in lanes.iter_mut().enumerate() {
                    *lane = router[(e + l) * width + c];
                }
                acc = vaddq_f32(acc, vmulq_f32(vld1q_f32(lanes.as_ptr()), vdupq_n_f32(x)));
            }
            vst1q_f32(out[e..e + 4].as_mut_ptr(), acc);
        }
    }
    for e in blocks..count {
        out[e] = dot(&router[e * width..(e + 1) * width], row);
    }
    out
}

/// Off aarch64 the router uses the scalar path.
#[cfg(not(target_arch = "aarch64"))]
fn router_logits(router: &[f32], count: usize, width: usize, row: &[f32]) -> Vec<f32> {
    scalar_logits(router, count, width, row)
}

/// Resize `buf` to `rows` zeroed rows of `width`, keeping row allocations.
fn shape(buf: &mut Vec<Vec<f32>>, rows: usize, width: usize) {
    buf.resize_with(rows, Vec::new);
    for row in buf.iter_mut() {
        row.clear();
        row.resize(width, 0.);
    }
}

/// Add the expert mixture to `x` for each row of `z` (already normalized).
/// `project(spans, inputs, outs)` computes `outs[i] = spans[i] · input` for
/// one or two spans that share the same inputs, reading each expert's rows in
/// file layout. Gate and up go in one call, so the input is packed once.
pub(super) fn mixture<P>(
    layer: &Experts,
    router: &[f32],
    bias: &[f32],
    z: &[Vec<f32>],
    x: &mut [Vec<f32>],
    project: &mut P,
) -> Result<()>
where
    P: FnMut(&[Span], &[Vec<f32>], &mut [&mut [Vec<f32>]]) -> Result<()>,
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
        let logits = router_logits(router, layer.count, width, row);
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
    // Scratch rows reused by every expert in this call.
    let (mut inputs, mut gate_rows, mut up_rows, mut outputs) =
        (Vec::new(), Vec::new(), Vec::new(), Vec::new());
    for (e, group) in groups.iter().enumerate() {
        if group.is_empty() {
            continue;
        }
        let gate = layer.part(layer.gate, e);
        let up = layer.part(layer.up, e);
        let down = layer.part(layer.down, e);
        let n = group.len();
        shape(&mut inputs, n, width);
        for (dst, &(t, _)) in inputs.iter_mut().zip(group) {
            dst.copy_from_slice(&z[t]);
        }
        shape(&mut gate_rows, n, gate.rows);
        shape(&mut up_rows, n, up.rows);
        project(
            &[gate, up],
            &inputs,
            &mut [gate_rows.as_mut_slice(), up_rows.as_mut_slice()],
        )?;
        // SwiGLU: gate row activated, then multiplied by the up row.
        for (g, u) in gate_rows.iter_mut().zip(&up_rows) {
            for (a, &b) in g.iter_mut().zip(u) {
                *a = silu_mul(*a, b);
            }
        }
        shape(&mut outputs, n, down.rows);
        project(&[down], &gate_rows, &mut [outputs.as_mut_slice()])?;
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
        reader.partial.visit();
        mixture(&layer, &router, &bias, z, x, &mut |spans, input, outs| {
            reader.project_file(pool, spans, input, outs, |_, v| v)
        })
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

    #[test]
    fn router_logits_match_the_scalar_dot_bit_for_bit() {
        // Counts that are not multiples of four exercise the scalar tail.
        let mut state = 11u64;
        for (count, width) in [(1usize, 3usize), (4, 8), (6, 13), (32, 64)] {
            let router: Vec<f32> = (0..count * width).map(|_| lcg(&mut state) * 9.).collect();
            let row: Vec<f32> = (0..width).map(|_| lcg(&mut state) * 3.).collect();
            let want = scalar_logits(&router, count, width, &row);
            let got = router_logits(&router, count, width, &row);
            let bits = |v: &[f32]| v.iter().map(|x| x.to_bits()).collect::<Vec<_>>();
            assert_eq!(bits(&got), bits(&want), "count {count} width {width}");
        }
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
            |spans: &[Span], input: &[Vec<f32>], outs: &mut [&mut [Vec<f32>]]| -> Result<()> {
                for (s, out) in spans.iter().zip(outs.iter_mut()) {
                    let m = &mats[&s.start];
                    for (x, y) in input.iter().zip(out.iter_mut()) {
                        for (r, slot) in y.iter_mut().enumerate() {
                            *slot = (0..s.cols).map(|c| m[r * s.cols + c] * x[c]).sum();
                        }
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
