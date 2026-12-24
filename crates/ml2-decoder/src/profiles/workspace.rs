/// Request-local. Rows grow only to the active batch size. Truncating to
/// one token drops every excess activation buffer while retaining row zero.
#[derive(Default)]
pub(super) struct BatchWorkspace {
    pub x: Vec<Vec<f32>>,
    pub z: Vec<Vec<f32>>,
    pub scratch: Workspace,
    pub memory: MemorySample,
    /// Whether the next pass fills `trail`.
    pub keep_trail: bool,
    /// For each convolution layer its two saved rows before the pass and the
    /// row every position added. Neighbors are the state after a position.
    pub trail: Vec<f32>,
}

impl BatchWorkspace {
    pub fn prepare(
        &mut self,
        batch: usize,
        width: usize,
        projection_rows: usize,
        kv_rows: usize,
        head: usize,
    ) {
        fn resize(rows: &mut Vec<Vec<f32>>, count: usize, capacity: usize, initialized: bool) {
            rows.reserve_exact(count.saturating_sub(rows.len()));
            rows.resize_with(count, || {
                if initialized {
                    vec![0.; capacity]
                } else {
                    Vec::with_capacity(capacity)
                }
            });
        }
        resize(&mut self.x, batch, width, true);
        resize(&mut self.z, batch, width, true);
        resize(&mut self.scratch.projection, batch, projection_rows, false);
        resize(&mut self.scratch.keys, batch, kv_rows, false);
        resize(&mut self.scratch.values, batch, kv_rows, false);
        self.scratch.angles.clear();
        self.scratch.local_angles.clear();
        self.scratch.angles.reserve_exact(batch * (head / 2));
        self.scratch.outputs.resize_with(batch, Vec::new);
    }

    /// Return the final row transferred to the caller by Model::hidden.
    /// The next embedding read overwrites every element, even after RMSNorm.
    pub fn recycle(&mut self, row: Vec<f32>) {
        self.x.push(row);
    }
}

/// The gate, convolution input and queries never overlap in lifetime.
#[derive(Default)]
pub(super) struct Workspace {
    pub projection: Vec<Vec<f32>>,
    pub keys: Vec<Vec<f32>>,
    pub values: Vec<Vec<f32>>,
    pub angles: Vec<(f32, f32)>,
    /// Gemma 3 local layers' rotations. Built with `angles`, empty otherwise.
    pub local_angles: Vec<(f32, f32)>,
    pub outputs: Vec<Vec<f32>>,
}

/// Preserve the original f32 recurrence and pairing, sharing sin/cos
/// between every query and key head at the same token position.
/// `factors` divides each pair's angle, as the llama3 `rope_freqs` tensor
/// does. Without it the angles are the plain RoPE angles.
pub(super) fn append_angles(
    out: &mut Vec<(f32, f32)>,
    head: usize,
    pos: usize,
    inc: f32,
    factors: Option<&[f32]>,
) {
    append_angles_at(out, head, pos as f32, inc, factors);
}

/// The same at a float position. Gemma 3 global layers pass `pos * scale`.
pub(super) fn append_angles_at(
    out: &mut Vec<(f32, f32)>,
    head: usize,
    position: f32,
    inc: f32,
    factors: Option<&[f32]>,
) {
    let mut angle = position;
    for j in 0..head / 2 {
        let a = match factors {
            Some(f) => angle / f[j],
            None => angle,
        };
        out.push(a.sin_cos());
        angle *= inc;
    }
}
/// `split` pairs element `j` with `j + half` (NEOX). Otherwise neighbors pair.
pub(super) fn rotate(
    x: &mut [f32],
    weights: Option<&[f32]>,
    eps: f32,
    angles: &[(f32, f32)],
    fused: bool,
    split: bool,
) {
    let half = angles.len();
    for head in x.chunks_exact_mut(2 * half) {
        if let Some(w) = weights {
            super::norm(head, w, eps);
        }
        // The x86 reference contracts the first product in each pair.
        // Moving the FMA to the other product changes FP16 boundaries.
        let turn = |left: f32, right: f32, (s, c): (f32, f32)| {
            if fused {
                (left.mul_add(c, -right * s), left.mul_add(s, right * c))
            } else {
                (left * c - right * s, left * s + right * c)
            }
        };
        // Two separate halves let the compiler use vectors.
        if split {
            let (left, right) = head.split_at_mut(half);
            for ((a, b), &angle) in left.iter_mut().zip(right).zip(angles) {
                (*a, *b) = turn(*a, *b, angle);
            }
        } else {
            for (pair, &angle) in head.as_chunks_mut::<2>().0.iter_mut().zip(angles) {
                *pair = turn(pair[0], pair[1], angle).into();
            }
        }
    }
}

// Request-local only. Admission and the governor always take independent samples.
// Missing measurements and pressure never prolong the life of cached weights.
#[derive(Default)]
pub(super) struct MemorySample {
    healthy: Option<(std::time::Instant, usize)>,
}
impl MemorySample {
    pub fn available(&mut self) -> Option<usize> {
        if crate::ablation::disabled("memory") {
            self.healthy = None;
        }
        self.sample(std::time::Instant::now(), || {
            crate::resources::available_memory().and_then(|n| usize::try_from(n).ok())
        })
    }
    fn sample(
        &mut self,
        now: std::time::Instant,
        read: impl FnOnce() -> Option<usize>,
    ) -> Option<usize> {
        if let Some((when, bytes)) = self.healthy
            && now.duration_since(when) < std::time::Duration::from_millis(250)
        {
            return Some(bytes);
        }
        let bytes = read();
        self.healthy = bytes.filter(|&n| n >= 1024 << 20).map(|n| (now, n));
        bytes
    }
}

#[test]
fn refresh_memory_on_expiry_or_pressure() {
    use std::time::{Duration, Instant};
    let mut sample = MemorySample::default();
    let t = Instant::now();
    assert_eq!(sample.sample(t, || Some(1500 << 20)), Some(1500 << 20));
    assert_eq!(
        sample.sample(t + Duration::from_millis(249), || panic!()),
        Some(1500 << 20)
    );
    let t = t + Duration::from_millis(250);
    assert_eq!(sample.sample(t, || Some(400 << 20)), Some(400 << 20));
    assert_eq!(sample.sample(t, || None), None);
    assert_eq!(sample.sample(t, || Some(2048 << 20)), Some(2048 << 20));
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn position_scale_gives_the_same_angles_as_a_scaled_position() {
        // Gemma 3 global layers at position 8 with a 1/8 scale rotate as position 1.
        let (mut scaled, mut plain) = (Vec::new(), Vec::new());
        append_angles_at(&mut scaled, 8, 8. * 0.125, 0.5, None);
        append_angles(&mut plain, 8, 1, 0.5, None);
        assert_eq!(scaled, plain);
        // A different increment, such as the local base, gives different angles.
        let mut local = Vec::new();
        append_angles(&mut local, 8, 1, 0.25, None);
        assert_ne!(local, plain);
    }

    #[test]
    fn direct_norm_matches_copy_then_norm_on_reused_rows() {
        use super::super::{norm, norm_rows};
        for width in [1, 17, 576, 2048] {
            let weights: Vec<_> = (0..width).map(|i| (i as f32 * 0.01).cos()).collect();
            let src = vec![
                vec![-0.; width],
                (0..width).map(|i| (i as f32 * 7.31).sin()).collect(),
            ];
            let mut expected = src.clone();
            let mut dst = vec![vec![f32::NAN; width]; 2];
            for row in &mut expected {
                norm(row, &weights, 1e-5);
            }
            norm_rows(&src, &mut dst, &weights, 1e-5).unwrap();
            for (a, b) in dst.iter().flatten().zip(expected.iter().flatten()) {
                assert_eq!(a.to_bits(), b.to_bits());
            }
            assert!(norm_rows(&src, &mut dst[..1], &weights, 1e-5).is_err());
            dst[0].pop();
            assert!(norm_rows(&src, &mut dst, &weights, 1e-5).is_err());
        }
    }

    #[test]
    fn switching_to_decode_releases_extra_rows_and_recycles_output() {
        let mut work = BatchWorkspace::default();
        work.prepare(32, 16, 48, 8, 8);
        let first = work.x[0].as_ptr();
        let projection = work.scratch.projection[0].as_ptr();
        let last = work.x.pop().unwrap();
        work.recycle(last);
        work.prepare(1, 16, 48, 8, 8);
        for matrix in [
            &work.x,
            &work.z,
            &work.scratch.keys,
            &work.scratch.values,
            &work.scratch.projection,
        ] {
            assert_eq!(matrix.len(), 1);
        }
        let result = work.x.pop().unwrap();
        assert_eq!(first, result.as_ptr());
        work.recycle(result);
        work.prepare(1, 16, 48, 8, 8);
        assert_eq!(first, work.x[0].as_ptr());
        assert_eq!(projection, work.scratch.projection[0].as_ptr());
        work.prepare(12, 16, 48, 8, 8);
        assert_eq!(work.x.len(), 12);
        assert_eq!(work.scratch.keys[11].capacity(), 8);
    }

    #[test]
    fn rope_factors_divide_only_their_pair() {
        let (mut plain, mut scaled) = (Vec::new(), Vec::new());
        append_angles(&mut plain, 8, 3, 0.5, None);
        append_angles(&mut scaled, 8, 3, 0.5, Some(&[2., 1., 1., 1.]));
        // Pair 0 is halved. The unit factors leave the others bit-identical.
        assert_eq!(scaled[0], (1.5f32).sin_cos());
        assert_eq!(plain[1..], scaled[1..]);
    }

    #[test]
    fn shared_angles_preserve_per_head_recurrence() {
        let inc = 10000_f32.powf(-2. / 8.);
        let mut table = Vec::new();
        let norm_weights = [0.75; 8];
        for pos in [0, 1, 113, 8191] {
            table.clear();
            append_angles(&mut table, 8, pos, inc, None);
            for weights in [None, Some(norm_weights.as_slice())] {
                let mut actual: Vec<_> = (0..24).map(|i| i as f32 * 0.3 - 1.).collect();
                let mut expected = actual.clone();
                for head in expected.as_chunks_mut::<8>().0 {
                    if let Some(w) = weights {
                        super::super::norm(head, w, 1e-5);
                    }
                    let mut angle = pos as f32;
                    for j in 0..4 {
                        let (a, b) = if weights.is_some() {
                            (j, j + 4)
                        } else {
                            (2 * j, 2 * j + 1)
                        };
                        let (s, c) = angle.sin_cos();
                        angle *= inc;
                        (head[a], head[b]) = (head[a] * c - head[b] * s, head[a] * s + head[b] * c);
                    }
                }
                rotate(&mut actual, weights, 1e-5, &table, false, weights.is_some());
                assert!(
                    actual
                        .iter()
                        .zip(expected)
                        .all(|(a, b)| a.to_bits() == b.to_bits())
                );
            }
        }
    }
}
