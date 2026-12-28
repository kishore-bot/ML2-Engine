use crate::Error;

// A single pass with no temporary score vector. Keep the lowest ID on ties.
/// Reference greedy sampler for callers using full logits.
pub fn greedy(scores: &[f32]) -> Result<usize, Error> {
    greedy_unmasked(scores, |_| true)
}

pub(crate) fn greedy_unmasked(
    scores: &[f32],
    allowed: impl Fn(usize) -> bool,
) -> Result<usize, Error> {
    let mut best = None;
    let mut value = f32::NEG_INFINITY;
    for (id, &score) in scores.iter().enumerate() {
        if score.is_nan() || score == f32::INFINITY {
            return Err(Error::InvalidLogits);
        }
        if score > value && allowed(id) {
            best = Some(id);
            value = score;
        }
    }
    best.ok_or(Error::InvalidLogits)
}

/// Controls stochastic decoding, filtering, and repetition penalties.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SamplingParams {
    /// Sampling temperature. `0.0` selects greedy decoding.
    pub temperature: f32,
    /// Keep only the top `top_k` candidates before softmax. `0` disables it.
    pub top_k: usize,
    /// Nucleus sampling threshold in `(0.0, 1.0]`. `1.0` disables it.
    pub top_p: f32,
    /// Relative probability floor in `[0.0, 1.0]`. `0.0` disables it.
    pub min_p: f32,
    /// Repetition penalty (`> 0.0`). `1.0` disables it.
    pub repeat_penalty: f32,
    /// Number of trailing history tokens checked for repetition penalty.
    pub repeat_last_n: usize,
    /// Deterministic PRNG seed.
    pub seed: u64,
}

impl Default for SamplingParams {
    fn default() -> Self {
        Self {
            temperature: 0.0,
            top_k: 0,
            top_p: 1.0,
            min_p: 0.0,
            repeat_penalty: 1.0,
            repeat_last_n: 64,
            seed: 0,
        }
    }
}

impl SamplingParams {
    /// Reject non-finite or out-of-range sampling settings.
    pub fn validate(&self) -> Result<(), Error> {
        if !self.temperature.is_finite() || self.temperature < 0.0 {
            return Err(Error::Invalid("temperature must be finite and >= 0"));
        }
        if !self.top_p.is_finite() || self.top_p <= 0.0 || self.top_p > 1.0 {
            return Err(Error::Invalid("top_p must be finite and in (0, 1]"));
        }
        if !self.min_p.is_finite() || self.min_p < 0.0 || self.min_p > 1.0 {
            return Err(Error::Invalid("min_p must be finite and in [0, 1]"));
        }
        if !self.repeat_penalty.is_finite() || self.repeat_penalty <= 0.0 {
            return Err(Error::Invalid("repeat_penalty must be finite and > 0"));
        }
        Ok(())
    }

    /// True when decoding should pick the highest-scoring allowed token.
    pub fn is_greedy(&self) -> bool {
        self.temperature <= 0.0
    }
}

/// Deterministic SplitMix64 PRNG.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Rng {
    state: u64,
}

impl Rng {
    pub fn new(seed: u64) -> Self {
        Self { state: seed }
    }

    pub fn next_u64(&mut self) -> u64 {
        self.state = self.state.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.state;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }

    /// Uniform float in `[0.0, 1.0)`.
    pub fn next_f32(&mut self) -> f32 {
        (self.next_u64() >> 40) as f32 * (1.0 / 16_777_216.0)
    }
}

/// Compute `log_z = max + ln(sum(exp(x - max)))` over raw unmasked scores in `f64`.
fn raw_log_norm(raw_scores: &[f32], max_val: f32) -> f64 {
    let max_f = max_val as f64;
    let mut sum_exp = 0.0f64;
    for &score in raw_scores {
        if score != f32::NEG_INFINITY {
            sum_exp += (score as f64 - max_f).exp();
        }
    }
    max_f + sum_exp.ln()
}

/// Numerically stable exact log-softmax of `token` from raw unmasked logits.
pub fn log_softmax_of(raw_scores: &[f32], token: usize) -> Result<f32, Error> {
    if token >= raw_scores.len() {
        return Err(Error::Invalid("token index out of bounds"));
    }
    let mut max_val = f32::NEG_INFINITY;
    for &score in raw_scores {
        if score.is_nan() || score == f32::INFINITY {
            return Err(Error::InvalidLogits);
        }
        if score > max_val {
            max_val = score;
        }
    }
    if max_val == f32::NEG_INFINITY {
        return Err(Error::InvalidLogits);
    }
    let target = raw_scores[token];
    if target == f32::NEG_INFINITY {
        return Ok(f32::NEG_INFINITY);
    }
    let log_z = raw_log_norm(raw_scores, max_val);
    Ok((target as f64 - log_z) as f32)
}

fn recent_penalized_ids(recent: &[i32], repeat_last_n: usize, vocab_len: usize) -> Vec<usize> {
    if repeat_last_n == 0 || recent.is_empty() {
        return Vec::new();
    }
    let start = recent.len().saturating_sub(repeat_last_n);
    let mut ids: Vec<usize> = recent[start..]
        .iter()
        .filter_map(|&id| usize::try_from(id).ok().filter(|&u| u < vocab_len))
        .collect();
    ids.sort_unstable();
    ids.dedup();
    ids
}

#[inline]
fn apply_repeat_penalty(score: f32, penalty: f32) -> f32 {
    if score == f32::NEG_INFINITY {
        return score;
    }
    if score > 0.0 {
        score / penalty
    } else {
        score * penalty
    }
}

/// Sample a token ID and always return its raw unmasked log-probability.
pub fn sample_with(
    raw_scores: &[f32],
    recent: &[i32],
    params: &SamplingParams,
    allowed: impl Fn(usize) -> bool,
    rng: &mut Rng,
) -> Result<(usize, f32), Error> {
    let (id, lp) = sample_with_logprob(raw_scores, recent, params, true, allowed, rng)?;
    Ok((id, lp.ok_or(Error::InvalidLogits)?))
}

/// Sample a token ID, optionally computing its raw unmasked log-probability.
///
/// When `want_logprob` is `false` and `params.is_greedy()`, no full-vocab `exp()`
/// pass is executed.
pub fn sample_with_logprob(
    raw_scores: &[f32],
    recent: &[i32],
    params: &SamplingParams,
    want_logprob: bool,
    allowed: impl Fn(usize) -> bool,
    rng: &mut Rng,
) -> Result<(usize, Option<f32>), Error> {
    params.validate()?;
    if raw_scores.is_empty() {
        return Err(Error::InvalidLogits);
    }

    let use_penalty =
        params.repeat_penalty != 1.0 && params.repeat_last_n > 0 && !recent.is_empty();
    let penalized = if use_penalty {
        recent_penalized_ids(recent, params.repeat_last_n, raw_scores.len())
    } else {
        Vec::new()
    };

    if params.is_greedy() {
        let mut best: Option<usize> = None;
        let mut best_score = f32::NEG_INFINITY;
        let mut raw_max = f32::NEG_INFINITY;
        let mut p_idx = 0;

        for (id, &raw) in raw_scores.iter().enumerate() {
            if raw.is_nan() || raw == f32::INFINITY {
                return Err(Error::InvalidLogits);
            }
            if raw > raw_max {
                raw_max = raw;
            }
            let is_pen = if p_idx < penalized.len() && penalized[p_idx] == id {
                p_idx += 1;
                true
            } else {
                false
            };
            let score = if is_pen {
                apply_repeat_penalty(raw, params.repeat_penalty)
            } else {
                raw
            };
            if score > best_score && allowed(id) {
                best = Some(id);
                best_score = score;
            }
        }
        let chosen = best.ok_or(Error::InvalidLogits)?;
        let lp = if want_logprob {
            let log_z = raw_log_norm(raw_scores, raw_max);
            let target = raw_scores[chosen];
            Some(if target == f32::NEG_INFINITY {
                f32::NEG_INFINITY
            } else {
                (target as f64 - log_z) as f32
            })
        } else {
            None
        };
        return Ok((chosen, lp));
    }

    let mut raw_max = f32::NEG_INFINITY;
    let mut candidates: Vec<(usize, f32)> = Vec::new();
    let mut p_idx = 0;

    for (id, &raw) in raw_scores.iter().enumerate() {
        if raw.is_nan() || raw == f32::INFINITY {
            return Err(Error::InvalidLogits);
        }
        if raw > raw_max {
            raw_max = raw;
        }
        let is_pen = if p_idx < penalized.len() && penalized[p_idx] == id {
            p_idx += 1;
            true
        } else {
            false
        };
        let score = if is_pen {
            apply_repeat_penalty(raw, params.repeat_penalty)
        } else {
            raw
        };
        if score.is_finite() && allowed(id) {
            candidates.push((id, score));
        }
    }

    if candidates.is_empty() || raw_max == f32::NEG_INFINITY {
        return Err(Error::InvalidLogits);
    }

    // Sort descending by penalized score; break ties by ascending token ID.
    candidates.sort_unstable_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));

    if params.top_k > 0 && params.top_k < candidates.len() {
        candidates.truncate(params.top_k);
    }

    // Temperature-scaled softmax in f64 relative to the top candidate.
    let inv_temp = 1.0 / params.temperature as f64;
    let max_cand = candidates[0].1 as f64;
    let mut probs: Vec<f64> = Vec::with_capacity(candidates.len());
    let mut sum = 0.0f64;
    for &(_, score) in &candidates {
        let p = ((score as f64 - max_cand) * inv_temp).exp();
        probs.push(p);
        sum += p;
    }
    if !sum.is_finite() || sum <= 0.0 {
        return Err(Error::InvalidLogits);
    }
    let inv_sum = 1.0 / sum;
    for p in &mut probs {
        *p *= inv_sum;
    }

    // Apply min_p relative to the highest probability.
    if params.min_p > 0.0 {
        let threshold = params.min_p as f64 * probs[0];
        let mut keep = 1usize;
        for &p in &probs[1..] {
            if p >= threshold {
                keep += 1;
            } else {
                break;
            }
        }
        candidates.truncate(keep);
        probs.truncate(keep);

        // Renormalize remaining mass before nucleus filtering.
        let rem: f64 = probs.iter().sum();
        if rem > 0.0 && rem.is_finite() {
            let inv_rem = 1.0 / rem;
            for p in &mut probs {
                *p *= inv_rem;
            }
        }
    }

    // Apply top_p nucleus filter, always keeping at least the top candidate.
    if params.top_p < 1.0 {
        let target_p = params.top_p as f64;
        let mut cum = 0.0f64;
        let mut keep = 0usize;
        for &p in &probs {
            cum += p;
            keep += 1;
            if cum >= target_p {
                break;
            }
        }
        keep = keep.max(1);
        candidates.truncate(keep);
        probs.truncate(keep);
    }

    // Deterministic draw using rng.
    let total: f64 = probs.iter().sum();
    let target = rng.next_f32() as f64 * total;
    let mut cum = 0.0f64;
    let mut chosen = candidates[candidates.len() - 1].0;
    for (&(id, _), &p) in candidates.iter().zip(&probs) {
        cum += p;
        if cum > target {
            chosen = id;
            break;
        }
    }

    let lp = if want_logprob {
        let log_z = raw_log_norm(raw_scores, raw_max);
        let raw_target = raw_scores[chosen];
        Some(if raw_target == f32::NEG_INFINITY {
            f32::NEG_INFINITY
        } else {
            (raw_target as f64 - log_z) as f32
        })
    } else {
        None
    };

    Ok((chosen, lp))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ties_and_masked_tokens() {
        assert_eq!(greedy_unmasked(&[3., 2., 2.], |id| id != 0).unwrap(), 1);
        assert!(greedy_unmasked(&[1.], |_| false).is_err());
        assert!(greedy_unmasked(&[f32::NAN, 1.], |id| id != 0).is_err());
        assert_eq!(greedy(&[f32::NEG_INFINITY, 1., 1.]).unwrap(), 1);
        for invalid in [
            &[][..],
            &[f32::NEG_INFINITY],
            &[0., f32::NAN],
            &[f32::INFINITY],
        ] {
            assert!(greedy(invalid).is_err());
        }
    }

    #[test]
    fn params_validation() {
        assert!(SamplingParams::default().validate().is_ok());
        assert!(SamplingParams::default().is_greedy());

        for bad in [
            SamplingParams {
                temperature: -0.1,
                ..Default::default()
            },
            SamplingParams {
                temperature: f32::NAN,
                ..Default::default()
            },
            SamplingParams {
                temperature: f32::INFINITY,
                ..Default::default()
            },
            SamplingParams {
                top_p: 0.0,
                ..Default::default()
            },
            SamplingParams {
                top_p: 1.01,
                ..Default::default()
            },
            SamplingParams {
                top_p: f32::NAN,
                ..Default::default()
            },
            SamplingParams {
                min_p: -0.01,
                ..Default::default()
            },
            SamplingParams {
                min_p: 1.01,
                ..Default::default()
            },
            SamplingParams {
                repeat_penalty: 0.0,
                ..Default::default()
            },
            SamplingParams {
                repeat_penalty: -1.0,
                ..Default::default()
            },
            SamplingParams {
                repeat_penalty: f32::INFINITY,
                ..Default::default()
            },
        ] {
            assert!(bad.validate().is_err(), "{bad:?}");
        }
    }

    #[test]
    fn rng_determinism_and_range() {
        let mut a = Rng::new(42);
        let mut b = Rng::new(42);
        for _ in 0..1000 {
            let x = a.next_f32();
            assert_eq!(x, b.next_f32());
            assert!((0.0..1.0).contains(&x));
        }
        let mut c = Rng::new(43);
        assert_ne!(Rng::new(42).next_u64(), c.next_u64());
    }

    #[test]
    fn log_softmax_accuracy_and_validation() {
        let scores = [1000.0f32, 1001.0, 1000.0];
        let lp1 = log_softmax_of(&scores, 1).unwrap();
        let lp0 = log_softmax_of(&scores, 0).unwrap();
        let sum = lp0.exp() * 2.0 + lp1.exp();
        assert!((sum - 1.0).abs() < 1e-5, "sum={sum}");
        assert!(lp1 > lp0);

        let with_neg_inf = [f32::NEG_INFINITY, 2.0, 2.0];
        assert_eq!(log_softmax_of(&with_neg_inf, 0).unwrap(), f32::NEG_INFINITY);
        assert!((log_softmax_of(&with_neg_inf, 1).unwrap() - (-0.5f32.ln().abs())).abs() < 1e-5);

        assert!(log_softmax_of(&[], 0).is_err());
        assert!(log_softmax_of(&[1.0], 1).is_err());
        assert!(log_softmax_of(&[1.0, f32::NAN], 0).is_err());
        assert!(log_softmax_of(&[1.0, f32::INFINITY], 0).is_err());
        assert!(log_softmax_of(&[f32::NEG_INFINITY, f32::NEG_INFINITY], 0).is_err());
    }

    #[test]
    fn repeat_penalty_matches_llamacpp_rules() {
        // Positive score divided by penalty; negative score multiplied by penalty.
        let scores = [4.0f32, 3.0, -1.0, -2.0];
        let params = SamplingParams {
            temperature: 0.0,
            repeat_penalty: 2.0,
            repeat_last_n: 2,
            ..Default::default()
        };
        let mut rng = Rng::new(0);
        // Penalize token 0 (4.0 -> 2.0) and token 2 (-1.0 -> -2.0); token 1 (3.0) wins.
        let (id, raw_lp) = sample_with(&scores, &[0, 2], &params, |_| true, &mut rng).unwrap();
        assert_eq!(id, 1);
        assert!((raw_lp - log_softmax_of(&scores, 1).unwrap()).abs() < 1e-6);

        // Older history beyond repeat_last_n is ignored.
        let (id, _) = sample_with(&scores, &[0, 99, 98], &params, |_| true, &mut rng).unwrap();
        assert_eq!(id, 0);

        // Out-of-range / negative IDs are ignored safely.
        let (id, _) = sample_with(&scores, &[-1, 999], &params, |_| true, &mut rng).unwrap();
        assert_eq!(id, 0);

        // Negative penalized score moves further below unpenalized negative score.
        let neg_scores = [-1.0f32, -1.5];
        let (id, _) = sample_with(&neg_scores, &[0], &params, |_| true, &mut rng).unwrap();
        assert_eq!(id, 1);
    }

    #[test]
    fn greedy_without_logprob_skips_log_norm() {
        let scores = [1.0f32, 5.0, 2.0];
        let params = SamplingParams::default();
        let mut rng = Rng::new(0);
        let (id, lp) =
            sample_with_logprob(&scores, &[], &params, false, |_| true, &mut rng).unwrap();
        assert_eq!(id, 1);
        assert_eq!(lp, None);

        let (id, lp) =
            sample_with_logprob(&scores, &[], &params, true, |_| true, &mut rng).unwrap();
        assert_eq!(id, 1);
        assert!((lp.unwrap() - log_softmax_of(&scores, 1).unwrap()).abs() < 1e-6);
    }

    #[test]
    fn top_k_min_p_top_p_and_raw_logprob() {
        let scores = [5.0f32, 4.9, 1.0, -5.0];
        // top_k=2 only ever yields tokens 0 or 1.
        let params = SamplingParams {
            temperature: 1.0,
            top_k: 2,
            seed: 7,
            ..Default::default()
        };
        let mut rng = Rng::new(params.seed);
        let mut seen = [false; 4];
        for _ in 0..200 {
            let (id, lp) = sample_with(&scores, &[], &params, |_| true, &mut rng).unwrap();
            assert!(id < 2, "unexpected id {id}");
            seen[id] = true;
            // Logprob must be computed from raw unmasked logits.
            assert!((lp - log_softmax_of(&scores, id).unwrap()).abs() < 1e-6);
        }
        assert!(seen[0] && seen[1]);

        // min_p=0.5 removes everything below half of top probability.
        let min_p_scores = [10.0f32, 1.0, 0.0];
        let min_p_params = SamplingParams {
            temperature: 1.0,
            min_p: 0.5,
            ..Default::default()
        };
        let mut rng = Rng::new(1);
        for _ in 0..100 {
            let (id, _) =
                sample_with(&min_p_scores, &[], &min_p_params, |_| true, &mut rng).unwrap();
            assert_eq!(id, 0);
        }

        // top_p with sharp distribution always picks token 0.
        let top_p_params = SamplingParams {
            temperature: 1.0,
            top_p: 0.5,
            ..Default::default()
        };
        let mut rng = Rng::new(1);
        for _ in 0..100 {
            let (id, _) =
                sample_with(&min_p_scores, &[], &top_p_params, |_| true, &mut rng).unwrap();
            assert_eq!(id, 0);
        }

        // Masking affects choice but NOT raw logprob.
        let mask_params = SamplingParams {
            temperature: 0.0,
            ..Default::default()
        };
        let (id, lp) = sample_with(&scores, &[], &mask_params, |i| i >= 2, &mut rng).unwrap();
        assert_eq!(id, 2);
        assert!((lp - log_softmax_of(&scores, 2).unwrap()).abs() < 1e-6);
    }

    #[test]
    fn deterministic_stochastic_sampling() {
        let scores = [1.0f32, 1.2, 1.1, 0.9, 1.3];
        let params = SamplingParams {
            temperature: 0.8,
            top_k: 4,
            top_p: 0.9,
            min_p: 0.05,
            repeat_penalty: 1.1,
            repeat_last_n: 8,
            seed: 12345,
        };
        let mut r1 = Rng::new(params.seed);
        let mut r2 = Rng::new(params.seed);
        for _ in 0..64 {
            assert_eq!(
                sample_with(&scores, &[1, 4], &params, |_| true, &mut r1).unwrap(),
                sample_with(&scores, &[1, 4], &params, |_| true, &mut r2).unwrap()
            );
        }
    }

    #[test]
    fn rejects_invalid_logits_and_empty_mask() {
        let params = SamplingParams {
            temperature: 0.8,
            ..Default::default()
        };
        let mut rng = Rng::new(0);
        assert!(sample_with(&[], &[], &params, |_| true, &mut rng).is_err());
        assert!(sample_with(&[1.0, f32::NAN], &[], &params, |_| true, &mut rng).is_err());
        assert!(sample_with(&[1.0, f32::INFINITY], &[], &params, |_| true, &mut rng).is_err());
        assert!(sample_with(&[f32::NEG_INFINITY], &[], &params, |_| true, &mut rng).is_err());
        assert!(sample_with(&[1.0, 2.0], &[], &params, |_| false, &mut rng).is_err());
    }
}
