//! Prompt-lookup speculative decoding. Greedy only, opt-in via `ML2_SPEC_NGRAM`.
//! Drafts are copied from earlier text and verified by one multi-token pass.
//! A draft token is kept only when the pass's own argmax equals it, so the
//! output is the same as one-token-at-a-time greedy decoding.

/// Most draft tokens per verify pass.
pub const MAX_DRAFT: usize = 16;
/// Longest match first, then shorter. The match never needs more than this.
const MAX_MATCH: usize = 3;
const MIN_MATCH: usize = 2;

/// Draft length from `ML2_SPEC_NGRAM`. Zero, unset or unparsable is off.
pub fn parse(value: Option<&str>) -> usize {
    value
        .and_then(|v| v.trim().parse::<usize>().ok())
        .map_or(0, |n| n.min(MAX_DRAFT))
}

/// Tokens that followed the latest earlier occurrence of the history's final
/// 3 tokens, else of its final 2. At most `max` are returned. Empty when
/// nothing matches. The suffix itself never counts as a match.
pub fn draft(history: &[i32], max: usize) -> Vec<i32> {
    draft_with(history, max, MIN_MATCH)
}

/// Like [`draft`], but only matches of at least `min_match` tokens (2 or 3).
pub fn draft_with(history: &[i32], max: usize, min_match: usize) -> Vec<i32> {
    for n in (min_match.clamp(MIN_MATCH, MAX_MATCH)..=MAX_MATCH).rev() {
        if max == 0 || history.len() <= n {
            continue;
        }
        let suffix = &history[history.len() - n..];
        // Candidate window starts, latest first, all strictly before the suffix.
        let found = (0..history.len() - n)
            .rev()
            .find(|&i| &history[i..i + n] == suffix);
        if let Some(i) = found {
            let from = i + n;
            return history[from..(from + max).min(history.len())].to_vec();
        }
    }
    Vec::new()
}

/// Number of leading drafts equal to the verify pass's argmax. `predictions`
/// holds one entry per fed position: after the pending token, then after each
/// draft. The first `accepted + 1` predictions are the tokens to emit.
pub fn accepted(drafts: &[i32], predictions: &[usize]) -> usize {
    drafts
        .iter()
        .zip(predictions)
        .take_while(|&(&d, &p)| usize::try_from(d).is_ok_and(|d| d == p))
        .count()
}

/// Cost of verifying one extra row, in single-token decode steps. A verify of
/// `k + 1` rows costs about `1 + VERIFY_ROW_COST * k` steps on the phone.
/// First guess from phone measurements; tune on the device.
const VERIFY_ROW_COST: f32 = 0.15;
/// Longest back-off, in decode steps without drafting.
const MAX_BACKOFF: usize = 32;
/// Acceptance estimate never drops below this, so a one-token probe stays
/// worthwhile (just above [`VERIFY_ROW_COST`]) and repetition can be found again.
const FLOOR: f32 = 0.2;
/// Acceptance at or above which bigram matches are trusted.
const BIGRAM_RATE: f32 = 0.6;

/// What to draft this step.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Plan {
    /// Shortest n-gram match to accept (2 or 3).
    pub min_match: usize,
    /// Most draft tokens to take.
    pub len: usize,
}

/// Adaptive drafting policy. It never changes which tokens are emitted, only
/// whether a verify pass is attempted and how long it is.
#[derive(Clone, Debug)]
pub struct Controller {
    /// Moving average of accepted/drafted per verify pass.
    rate: f32,
    /// Steps left without drafting.
    skip: usize,
    /// Length of the current back-off (0 when the last pass succeeded).
    backoff: usize,
    /// Times a back-off started.
    pub backoffs: usize,
    /// Steps spent not drafting because of a back-off.
    pub skipped: usize,
}

impl Default for Controller {
    fn default() -> Self {
        Self::new()
    }
}

impl Controller {
    pub fn new() -> Self {
        Self {
            rate: 0.5,
            skip: 0,
            backoff: 0,
            backoffs: 0,
            skipped: 0,
        }
    }

    /// Current acceptance estimate.
    pub fn rate(&self) -> f32 {
        self.rate
    }

    /// Expected accepted tokens from `k` drafts if each is accepted with
    /// probability `rate` given its predecessors were (geometric).
    fn expected(rate: f32, k: usize) -> f32 {
        let (mut p, mut sum) = (1.0f32, 0.0f32);
        for _ in 0..k {
            p *= rate;
            sum += p;
        }
        sum
    }

    /// Decide for one decode step. `max` is the configured draft length after
    /// context/limit clipping. `None` means decode one token normally. A back-off
    /// step is consumed per call, so call once per decode step.
    pub fn plan(&mut self, max: usize) -> Option<Plan> {
        if max == 0 {
            return None;
        }
        if self.skip > 0 {
            self.skip -= 1;
            self.skipped += 1;
            return None;
        }
        let rate = self.rate.clamp(FLOOR, 1.0);
        let min_match = if rate >= BIGRAM_RATE { 2 } else { 3 };
        // Longest useful length for this acceptance, then the best net gain:
        // expected accepted tokens minus the verify cost of the k extra rows.
        let want = (((max as f32) * (0.25 + rate)).ceil() as usize).clamp(1, max);
        let (mut best, mut best_gain) = (0, 0.0f32);
        for k in 1..=want {
            let gain = Self::expected(rate, k) - VERIFY_ROW_COST * k as f32;
            if gain > best_gain {
                best = k;
                best_gain = gain;
            }
        }
        (best > 0).then_some(Plan {
            min_match,
            len: best,
        })
    }

    /// Report a finished verify pass of `drafted` tokens of which `accepted`
    /// matched. Passes with nothing drafted must not be reported.
    pub fn record(&mut self, drafted: usize, accepted: usize) {
        if drafted == 0 {
            return;
        }
        let r = accepted.min(drafted) as f32 / drafted as f32;
        self.rate = (0.5 * self.rate + 0.5 * r).clamp(FLOOR, 1.0);
        if accepted == 0 {
            self.backoff = if self.backoff == 0 {
                2
            } else {
                (self.backoff * 2).min(MAX_BACKOFF)
            };
            self.skip = self.backoff;
            self.backoffs += 1;
        } else {
            self.backoff = 0;
            self.skip = 0;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parse_switch() {
        assert_eq!(parse(None), 0);
        assert_eq!(parse(Some("0")), 0);
        assert_eq!(parse(Some("x")), 0);
        assert_eq!(parse(Some(" 4 ")), 4);
        assert_eq!(parse(Some("999")), MAX_DRAFT);
    }

    #[test]
    fn latest_longest_match_wins() {
        // suffix [1,2,3]: occurs at 0 (then 9,9) and 4 (then 7,8)
        let h = [1, 2, 3, 9, 1, 2, 3, 7, 8, 5, 1, 2, 3];
        assert_eq!(draft(&h, 2), vec![7, 8]);
        assert_eq!(draft(&h, 5), vec![7, 8, 5, 1, 2]);
        assert_eq!(draft(&h, 0), Vec::<i32>::new());
    }

    #[test]
    fn falls_back_to_bigram_and_handles_no_match() {
        // suffix [4,5]: trigram [3,4,5] has no earlier match, bigram does.
        let h = [4, 5, 6, 7, 3, 4, 5];
        assert_eq!(draft(&h, 3), vec![6, 7, 3]);
        assert!(draft(&[1, 2, 3, 4, 5], 4).is_empty());
        assert!(draft(&[1, 2], 4).is_empty());
        assert!(draft(&[], 4).is_empty());
    }

    #[test]
    fn draft_is_clipped_at_history_end() {
        let h = [1, 2, 1, 2];
        assert_eq!(draft(&h, 8), vec![1, 2]);
    }

    #[test]
    fn accept_prefix_only() {
        assert_eq!(accepted(&[5, 6, 7], &[5, 6, 7, 9]), 3);
        assert_eq!(accepted(&[5, 6, 7], &[5, 8, 7, 9]), 1);
        assert_eq!(accepted(&[5, 6, 7], &[4, 6, 7, 9]), 0);
        assert_eq!(accepted(&[], &[4]), 0);
        assert_eq!(accepted(&[-1], &[0]), 0);
    }

    /// Fake model: next token is a function of the last two tokens, so text
    /// repeats and drafts are sometimes right and sometimes wrong.
    fn next(h: &[i32]) -> usize {
        let a = h[h.len() - 1] as usize;
        let b = if h.len() > 1 {
            h[h.len() - 2] as usize
        } else {
            0
        };
        (a * 7 + b * 3 + (a ^ b)) % 11 % 5
    }

    fn plain(prompt: &[i32], limit: usize) -> Vec<i32> {
        let mut h = prompt.to_vec();
        for _ in 0..limit {
            h.push(next(&h) as i32);
        }
        h[prompt.len()..].to_vec()
    }

    /// Mirrors the decode loop: the first token comes from a normal pass, then
    /// each step verifies [pending, drafts...] and emits predictions[..=m].
    /// `adaptive` routes drafting through a [`Controller`], as `decode` does.
    /// Returns (output, forward passes, passes that verified drafts).
    fn speculative(
        model: fn(&[i32]) -> usize,
        prompt: &[i32],
        limit: usize,
        k: usize,
        adaptive: bool,
    ) -> (Vec<i32>, usize, usize) {
        let mut h = prompt.to_vec();
        let mut out = Vec::new();
        let (mut passes, mut verifies) = (0, 0);
        let mut ctl = Controller::new();
        h.push(model(&h) as i32);
        out.push(*h.last().unwrap());
        while out.len() < limit {
            let room = limit - out.len() - 1;
            let max = k.min(room);
            let drafts = if adaptive {
                match ctl.plan(max) {
                    Some(p) => draft_with(&h, p.len, p.min_match),
                    None => Vec::new(),
                }
            } else {
                draft(&h, max)
            };
            // One pass over [pending, drafts]: prediction i follows fed token i.
            let mut fed = h.clone();
            let mut preds = vec![model(&fed)];
            for &d in &drafts {
                fed.push(d);
                preds.push(model(&fed));
            }
            passes += 1;
            let m = accepted(&drafts, &preds);
            if !drafts.is_empty() {
                verifies += 1;
                ctl.record(drafts.len(), m);
            }
            for &p in &preds[..=m] {
                h.push(p as i32);
                out.push(p as i32);
            }
        }
        (out, passes, verifies)
    }

    /// Never repeats: hashes the history length and the last token.
    fn free_text(h: &[i32]) -> usize {
        let x = (h.len() as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15)
            ^ (*h.last().unwrap() as u64).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        ((x >> 33) % 40) as usize
    }

    #[test]
    fn controller_backoff_doubles_caps_and_resets() {
        let mut c = Controller::new();
        let mut lens = Vec::new();
        for _ in 0..8 {
            c.record(4, 0);
            lens.push(c.skip);
            c.skip = 0;
        }
        assert_eq!(lens, vec![2, 4, 8, 16, 32, 32, 32, 32]);
        c.record(4, 2);
        assert_eq!(c.skip, 0);
        c.record(4, 0);
        assert_eq!(c.skip, 2, "back-off restarts after a success");
    }

    #[test]
    fn controller_skips_exact_steps() {
        let mut c = Controller::new();
        c.record(3, 0);
        assert_eq!(c.plan(8), None);
        assert_eq!(c.plan(8), None);
        assert!(c.plan(8).is_some());
        assert_eq!(c.skipped, 2);
        assert_eq!(c.backoffs, 1);
    }

    #[test]
    fn controller_requires_longer_matches_when_unsure() {
        let mut c = Controller::new();
        assert_eq!(c.plan(8).unwrap().min_match, 3);
        for _ in 0..4 {
            c.record(4, 4);
        }
        let p = c.plan(8).unwrap();
        assert_eq!(p.min_match, 2);
        assert_eq!(p.len, 8, "high acceptance uses the configured length");
    }

    #[test]
    fn controller_shortens_drafts_and_applies_gain_threshold() {
        let mut c = Controller::new();
        for _ in 0..6 {
            c.record(4, 0);
            c.skip = 0;
        }
        // At the floor only a one-token probe has positive expected gain.
        assert_eq!(c.plan(8).unwrap().len, 1);
        assert!(Controller::expected(0.2, 1) > VERIFY_ROW_COST);
        assert!(Controller::expected(0.2, 2) < 2.0 * VERIFY_ROW_COST);
        assert_eq!(c.plan(0), None);
        c.record(1, 1);
        c.record(1, 1);
        assert!(c.plan(8).unwrap().len > 1);
    }

    #[test]
    fn controller_is_deterministic() {
        let run = || {
            let mut c = Controller::new();
            let mut log = Vec::new();
            for i in 0..200usize {
                let p = c.plan(8);
                log.push(p);
                if let Some(p) = p {
                    c.record(p.len, (i * 7 + p.len) % 3 % p.len);
                }
            }
            log
        };
        assert_eq!(run(), run());
    }

    #[test]
    fn speculative_equals_plain_greedy() {
        for prompt in [
            vec![1, 2, 3],
            vec![4],
            vec![0, 0, 0, 0],
            vec![3, 1, 4, 1, 5, 9],
        ] {
            for limit in [1, 2, 7, 40, 200] {
                let want = plain(&prompt, limit);
                for k in 0..=8 {
                    for adaptive in [false, true] {
                        let (got, ..) = speculative(next, &prompt, limit, k, adaptive);
                        assert_eq!(got, want, "prompt={prompt:?} limit={limit} k={k}");
                    }
                }
            }
        }
    }

    #[test]
    fn repetitive_text_needs_fewer_passes() {
        let (fixed_out, fixed, _) = speculative(next, &[1, 2, 3], 200, 6, false);
        let (out, adaptive, _) = speculative(next, &[1, 2, 3], 200, 6, true);
        assert_eq!(out.len(), 200);
        assert_eq!(out, fixed_out);
        assert!(fixed < 199, "fixed={fixed}");
        // The controller keeps most of the benefit.
        assert!(adaptive < 199, "adaptive={adaptive}");
        assert!(
            adaptive <= fixed + fixed / 4 + 2,
            "fixed={fixed} adaptive={adaptive}"
        );
    }

    #[test]
    fn free_text_rarely_verifies() {
        let prompt = [5, 9, 17, 3, 22, 8, 31];
        for limit in [200usize, 400] {
            let (got, _, verifies) = speculative(free_text, &prompt, limit, 8, true);
            let mut h = prompt.to_vec();
            for _ in 0..limit {
                h.push(free_text(&h) as i32);
            }
            assert_eq!(got, h[prompt.len()..]);
            assert!(verifies * 10 < limit, "verifies={verifies} limit={limit}");
        }
    }
}
