//! Prompt-lookup speculative decoding for greedy requests. On by default,
//! `ML2_SPEC_NGRAM` sets the most drafts per pass and 0 turns it off.
//! Drafts are copied from earlier text and verified by one multi-token pass.
//! A draft token is kept only when the pass's own argmax equals it, so the
//! output is the same as one-token-at-a-time greedy decoding.
//!
//! A failed pass costs more than the tokens it was meant to save, so guessing
//! has to earn its place first. Every step looks up the longest earlier match
//! of the latest tokens. While the expected gain is too small the predicted
//! token is only compared with the one the model produces, which costs
//! nothing, and that record decides when passes begin. The policy reads no
//! clock, so a prompt always takes the same steps.

/// Most draft tokens per verify pass. One more row than this fills four tiles.
pub const MAX_DRAFT: usize = 15;
/// Draft length when `ML2_SPEC_NGRAM` is not set.
const DEFAULT_DRAFT: usize = MAX_DRAFT;
/// Rows the multi-token kernels compute together. A partial tile costs a full
/// one.
const TILE: usize = 4;
/// Matches are not told apart beyond this length.
const LONGEST: usize = 16;
/// Expected speedup a pass must promise.
const MARGIN: f32 = 1.1;
/// Weight of the newest outcome in an acceptance estimate.
const STEP: f32 = 0.15;

/// Draft length from `ML2_SPEC_NGRAM`. Zero or unparsable is off.
pub fn parse(value: Option<&str>) -> usize {
    match value {
        None => DEFAULT_DRAFT,
        Some(v) => v.trim().parse::<usize>().map_or(0, |n| n.min(MAX_DRAFT)),
    }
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

/// The longest earlier occurrence of the final tokens, the latest among
/// equals: the index after it and its length, at most `LONGEST`.
fn lookup(history: &[i32]) -> Option<(usize, usize)> {
    let (&last, before) = history.split_last()?;
    let mut best = (0, 1);
    for (i, _) in before.iter().enumerate().rev().filter(|&(_, &t)| t == last) {
        let len = 1 + before[..i]
            .iter()
            .rev()
            .zip(before.iter().rev())
            .take(LONGEST - 1)
            .take_while(|(a, b)| a == b)
            .count();
        if len > best.1 {
            best = (i + 1, len);
            if len == LONGEST {
                break;
            }
        }
    }
    (best.1 > 1).then_some(best)
}

/// Cost of one pass over `rows` tokens, in single-token steps. SM7675 takes 1.8,
/// 3.2, 4.6 and 6.1 steps for one to four tiles of weights repacked in place.
fn cost(rows: usize) -> f32 {
    0.4 + 1.45 * rows.div_ceil(TILE) as f32
}

/// Match lengths with their own acceptance estimate.
fn class(len: usize) -> usize {
    match len {
        0..=2 => 0,
        3..=4 => 1,
        5..=8 => 2,
        9..LONGEST => 3,
        _ => 4,
    }
}

/// Decides what to draft. It never changes which tokens are emitted, only
/// whether a verify pass is attempted and how long it is.
#[derive(Clone, Debug)]
pub struct Drafter {
    /// Chance that the token after a match of each class is right.
    rates: [f32; 5],
    /// Match length behind the prediction or the drafts in flight.
    len: usize,
    /// The next token as predicted without a pass.
    guess: Option<i32>,
    /// Predictions checked without a pass, and how many were right.
    pub watched: usize,
    pub right: usize,
}

impl Default for Drafter {
    fn default() -> Self {
        Self {
            rates: [0.25, 0.4, 0.6, 0.8, 0.95],
            len: 0,
            guess: None,
            watched: 0,
            right: 0,
        }
    }
}

impl Drafter {
    fn learn(&mut self, len: usize, right: bool) {
        let rate = &mut self.rates[class(len)];
        *rate += STEP * (f32::from(u8::from(right)) - *rate);
    }

    /// Drafts for the step that feeds the last token of `history`, at most
    /// `max`. Empty means decode one token. Follow it with `observe` or
    /// `record`.
    pub fn draft(&mut self, history: &[i32], max: usize) -> Vec<i32> {
        self.guess = None;
        let Some((from, len)) = lookup(history) else {
            return Vec::new();
        };
        self.len = len;
        // Each right token lengthens the match for the one after it.
        let (mut chance, mut expected, mut best, mut gain) = (1f32, 1f32, 0, MARGIN);
        for k in 1..=max.min(MAX_DRAFT) {
            chance *= self.rates[class(len + k - 1)];
            expected += chance;
            if (k + 1).is_multiple_of(TILE) || k == max {
                let speed = expected / cost(k + 1);
                if speed > gain {
                    (best, gain) = (k, speed);
                }
            }
        }
        if best == 0 {
            self.guess = Some(history[from]);
            return Vec::new();
        }
        // Text that repeats with a short period runs into its own drafts.
        let mut drafts: Vec<i32> = Vec::with_capacity(best);
        for i in from..from + best {
            let token = history
                .get(i)
                .copied()
                .unwrap_or_else(|| drafts[i - history.len()]);
            drafts.push(token);
        }
        drafts
    }

    /// Report the token of a step without drafts.
    pub fn observe(&mut self, token: i32) {
        if let Some(guess) = self.guess.take() {
            self.watched += 1;
            self.right += usize::from(guess == token);
            self.learn(self.len, guess == token);
        }
    }

    /// Report a verify pass of `drafted` tokens of which `accepted` matched.
    pub fn record(&mut self, drafted: usize, accepted: usize) {
        for i in 0..accepted.min(drafted) {
            self.learn(self.len + i, true);
        }
        if accepted < drafted {
            self.learn(self.len + accepted, false);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parse_switch() {
        assert_eq!(parse(None), MAX_DRAFT);
        assert_eq!(parse(Some("0")), 0);
        assert_eq!(parse(Some("x")), 0);
        assert_eq!(parse(Some(" 4 ")), 4);
        assert_eq!(parse(Some("999")), MAX_DRAFT);
    }

    #[test]
    fn the_longest_then_latest_match_wins() {
        // [1,2,3] occurs at 0 and at 4, [2,3] also at 8.
        let h = [1, 2, 3, 9, 1, 2, 3, 7, 2, 3, 5, 1, 2, 3];
        assert_eq!(lookup(&h), Some((7, 3)));
        assert_eq!(lookup(&[4, 5, 6, 7, 3, 4, 5]), Some((2, 2)));
        assert_eq!(lookup(&[1, 2, 3, 4, 5]), None);
        // One equal token is no match, and the suffix never matches itself.
        assert_eq!(lookup(&[1, 7, 2, 7]), None);
        assert_eq!(lookup(&[7]), None);
        assert_eq!(lookup(&[]), None);
        let long: Vec<i32> = (0..40).chain(0..40).collect();
        assert_eq!(lookup(&long), Some((40, LONGEST)));
        assert_eq!(lookup(&[3; 30]), Some((29, LONGEST)));
    }

    #[test]
    fn repeating_text_fills_whole_tiles_and_runs_into_its_drafts() {
        let mut d = Drafter::default();
        let h: Vec<i32> = [5, 6, 7].repeat(8);
        let drafts = d.draft(&h, MAX_DRAFT);
        assert!((drafts.len() + 1).is_multiple_of(TILE));
        // Passes get longer while they succeed.
        for _ in 0..20 {
            let n = d.draft(&h, MAX_DRAFT).len();
            d.record(n, n);
        }
        let drafts = d.draft(&h, MAX_DRAFT);
        assert_eq!(drafts.len(), MAX_DRAFT);
        let want: Vec<i32> = [5, 6, 7].into_iter().cycle().take(drafts.len()).collect();
        assert_eq!(drafts, want);
        // Never more than asked for.
        assert!(d.draft(&h, 5).len() <= 5);
        assert!(d.draft(&h, 0).is_empty());
    }

    #[test]
    fn accept_prefix_only() {
        assert_eq!(accepted(&[5, 6, 7], &[5, 6, 7, 9]), 3);
        assert_eq!(accepted(&[5, 6, 7], &[5, 8, 7, 9]), 1);
        assert_eq!(accepted(&[5, 6, 7], &[4, 6, 7, 9]), 0);
        assert_eq!(accepted(&[], &[4]), 0);
        assert_eq!(accepted(&[-1], &[0]), 0);
    }

    #[test]
    fn short_matches_are_watched_until_they_prove_right() {
        // A pair and a longer run, always followed by the same tokens.
        let mut d = Drafter::default();
        let h = [1, 2, 3, 4, 8, 9, 1, 2];
        let mut steps = 0;
        while d.draft(&h, MAX_DRAFT).is_empty() {
            assert_eq!(d.guess, Some(3));
            d.observe(3);
            let n = d.draft(&[1, 2, 3, 4, 5, 9, 1, 2, 3, 4], MAX_DRAFT).len();
            if n == 0 {
                d.observe(5);
            } else {
                d.record(n, n);
            }
            steps += 1;
            assert!(steps < 40);
        }
        assert!(steps > 2);
        assert!(d.watched >= steps && d.right == d.watched);
        // Wrong guesses never lead to a pass.
        let mut d = Drafter::default();
        for _ in 0..200 {
            assert!(d.draft(&h, MAX_DRAFT).is_empty());
            d.observe(7);
        }
        assert_eq!((d.watched, d.right), (200, 0));
    }

    #[test]
    fn failed_passes_stop_drafting() {
        let mut d = Drafter::default();
        let h: Vec<i32> = (0..20).chain(0..20).collect();
        let mut passes = 0;
        loop {
            let drafts = d.draft(&h, MAX_DRAFT);
            if drafts.is_empty() {
                break;
            }
            d.record(drafts.len(), 0);
            passes += 1;
            assert!(passes < 10);
        }
        assert!(passes >= 1);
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

    /// Returns the output and the cost in single-token steps.
    fn run(
        prompt: &[i32],
        limit: usize,
        max: usize,
        next: impl Fn(&[i32]) -> usize,
    ) -> (Vec<i32>, f32) {
        let mut h = prompt.to_vec();
        let mut d = Drafter::default();
        let mut spent = 0.;
        while h.len() < prompt.len() + limit {
            let room = prompt.len() + limit - h.len() - 1;
            let drafts = d.draft(&h, max.min(room));
            if drafts.is_empty() {
                let t = next(&h) as i32;
                d.observe(t);
                h.push(t);
                spent += 1.;
                continue;
            }
            spent += cost(drafts.len() + 1);
            let mut fed = h.clone();
            let mut predictions = vec![next(&fed)];
            for &t in &drafts {
                fed.push(t);
                predictions.push(next(&fed));
            }
            let m = accepted(&drafts, &predictions);
            d.record(drafts.len(), m);
            h.extend(predictions[..=m].iter().map(|&t| t as i32));
        }
        (h[prompt.len()..].to_vec(), spent)
    }

    #[test]
    fn drafting_never_changes_the_output() {
        for prompt in [vec![1, 2], vec![3, 1, 4, 1], vec![2, 2, 2], vec![0]] {
            let plain = run(&prompt, 120, 0, next).0;
            for max in 1..=MAX_DRAFT {
                let (got, spent) = run(&prompt, 120, max, next);
                assert_eq!(got, plain, "{prompt:?} {max}");
                assert!(spent <= 121., "{spent}");
            }
        }
    }

    #[test]
    fn text_without_repetition_costs_about_the_same() {
        // Random tokens from a small set: many short matches, no prediction.
        let noise = |h: &[i32]| {
            let mut x = 0x9e37_79b9_7f4a_7c15u64 ^ (h.len() as u64).wrapping_mul(0x2545_f491);
            x ^= x >> 12;
            x = x.wrapping_mul(0xbf58_476d_1ce4_e5b9);
            ((x >> 33) % 12) as usize
        };
        let (_, spent) = run(&[1, 2, 3], 600, MAX_DRAFT, noise);
        assert!(spent < 615., "{spent}");
        // And text that repeats gains.
        let (_, spent) = run(&[1, 2, 3], 600, MAX_DRAFT, |h| h.len() % 40);
        assert!(spent < 420., "{spent}");
    }
}
