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
const MARGIN: f32 = 1.15;
/// Weight of a matching outcome in an acceptance estimate.
const STEP_HIT: f32 = 0.15;
/// Weight of a missed outcome in an acceptance estimate. Penalizing misses
/// harder stops short structured prompts from wasting verify passes.
const STEP_MISS: f32 = 0.30;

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

/// An earlier occurrence of the final tokens.
#[derive(Clone, Copy, Debug, PartialEq)]
struct Match {
    /// The index after it.
    from: usize,
    /// Its length, at most `LONGEST`.
    len: usize,
    /// Whether all occurrences this long go on with the same token. They do
    /// not where the text makes a choice, such as a name out of a list.
    agree: bool,
}

/// The longest earlier occurrence, the latest among equals.
fn lookup(history: &[i32]) -> Option<Match> {
    let (&last, before) = history.split_last()?;
    let mut best = (0, 1);
    let mut agree = true;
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
            agree = true;
        }
        if len == best.1 {
            agree &= history[i + 1] == history[best.0];
            // Long enough to trust the latest one.
            if len == LONGEST {
                break;
            }
        }
    }
    (best.1 > 1).then_some(Match {
        from: best.0,
        len: best.1,
        agree,
    })
}

/// Tile counts a verify pass can span: one more row than `MAX_DRAFT` fills four.
const TILES: usize = 4;

/// Cost of a verify pass by tile count, in single-token decode steps. Measured
/// once per device during calibration and then frozen; without a measurement
/// the default table is used.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Costs {
    /// Index `t` is one pass over `t` tiles. Index 0 is unused.
    tiles: [f32; TILES + 1],
}

impl Default for Costs {
    /// The constants used before any device measurement, without I8MM.
    fn default() -> Self {
        Self::linear(0.4, 1.45)
    }
}

impl Costs {
    fn linear(base: f32, tile: f32) -> Self {
        let mut tiles = [0.; TILES + 1];
        for (t, cost) in tiles.iter_mut().enumerate().skip(1) {
            *cost = base + tile * t as f32;
        }
        Self { tiles }
    }

    /// The constants for this processor. The I8MM kernels compute a tile in
    /// less time: 1.6, 2.9, 4.3 and 5.5 steps on a Snapdragon 7+ Gen 3 with an
    /// LFM2 700M Q4_K_M file.
    pub fn built_in(i8mm: bool) -> Self {
        if i8mm {
            Self::linear(0.3, 1.3)
        } else {
            Self::default()
        }
    }

    /// Build from measured ratios: `ratios[t - 1]` is one verify pass over `t`
    /// tiles divided by one single-token decode step. None unless every ratio
    /// is finite and positive.
    pub fn measured(ratios: [f32; TILES]) -> Option<Self> {
        if !ratios.iter().all(|r| r.is_finite() && *r > 0.) {
            return None;
        }
        let mut tiles = [0.; TILES + 1];
        tiles[1..].copy_from_slice(&ratios);
        Some(Self { tiles })
    }

    /// Cost of one pass over `rows` tokens, in single-token steps.
    fn cost(&self, rows: usize) -> f32 {
        self.tiles[rows.div_ceil(TILE).clamp(1, TILES)]
    }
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
    /// Verify-pass costs used to judge whether a pass pays.
    costs: Costs,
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
            costs: Costs::default(),
            // Conservative priors for short/medium matches so coincidental
            // template prefixes are watched before spending a verify pass.
            rates: [0.25, 0.35, 0.52, 0.70, 0.95],
            len: 0,
            guess: None,
            watched: 0,
            right: 0,
        }
    }
}

impl Drafter {
    /// A drafter that judges passes with the given cost table.
    pub fn with_costs(costs: Costs) -> Self {
        Self {
            costs,
            ..Self::default()
        }
    }

    fn learn(&mut self, len: usize, right: bool) {
        let rate = &mut self.rates[class(len)];
        let step = if right { STEP_HIT } else { STEP_MISS };
        *rate += step * (f32::from(u8::from(right)) - *rate);
    }

    /// Drafts for the step that feeds the last token of `history`, at most
    /// `max`. Empty means decode one token. Follow it with `observe` or
    /// `record`.
    pub fn draft(&mut self, history: &[i32], max: usize) -> Vec<i32> {
        self.guess = None;
        let Some(Match { from, len, agree }) = lookup(history) else {
            return Vec::new();
        };
        self.len = len;
        // Each right token lengthens the match for the one after it.
        let (mut chance, mut expected, mut best, mut gain) = (1f32, 1f32, 0, MARGIN);
        for k in 1..=max.min(MAX_DRAFT) {
            chance *= self.rates[class(len + k - 1)];
            expected += chance;
            if (k + 1).is_multiple_of(TILE) || k == max {
                let speed = expected / self.costs.cost(k + 1);
                if speed > gain {
                    (best, gain) = (k, speed);
                }
            }
        }
        // In recorded replies fewer than one in four of such guesses was right.
        if best == 0 || !agree {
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
        let found = |h: &[i32]| lookup(h).map(|m| (m.from, m.len));
        let h = [1, 2, 3, 9, 1, 2, 3, 7, 2, 3, 5, 1, 2, 3];
        assert_eq!(found(&h), Some((7, 3)));
        assert_eq!(found(&[4, 5, 6, 7, 3, 4, 5]), Some((2, 2)));
        assert_eq!(lookup(&[1, 2, 3, 4, 5]), None);
        // One equal token is no match, and the suffix never matches itself.
        assert_eq!(lookup(&[1, 7, 2, 7]), None);
        assert_eq!(lookup(&[7]), None);
        assert_eq!(lookup(&[]), None);
        let long: Vec<i32> = (0..40).chain(0..40).collect();
        assert_eq!(found(&long), Some((40, LONGEST)));
        assert_eq!(found(&[3; 30]), Some((29, LONGEST)));
    }

    #[test]
    fn matches_that_disagree_are_not_drafted() {
        let agree = |h: &[i32]| lookup(h).unwrap().agree;
        assert!(!agree(&[1, 2, 3, 9, 1, 2, 3, 7, 1, 2, 3]));
        assert!(!agree(&[
            1, 2, 3, 7, 5, 1, 2, 3, 9, 6, 1, 2, 3, 7, 4, 1, 2, 3
        ]));
        assert!(agree(&[1, 2, 3, 7, 5, 1, 2, 3, 7, 4, 1, 2, 3]));
        // Shorter occurrences have no say.
        assert!(agree(&[2, 3, 9, 1, 2, 3, 7, 1, 2, 3]));

        let costs = Costs::built_in(true);
        // A list of names behind the same words, each with its own text.
        let words = [1, 2, 3, 4, 5, 6];
        let list = |names: [i32; 3]| -> Vec<i32> {
            let mut h = Vec::new();
            for name in names {
                h.extend(words);
                h.extend([name, 30, 31, 32]);
            }
            h.extend(words);
            h
        };
        let drafts = |h: &[i32]| Drafter::with_costs(costs).draft(h, MAX_DRAFT);
        assert!(drafts(&list([20, 21, 22])).is_empty());
        assert_eq!(drafts(&list([20, 20, 20]))[..3], [20, 30, 31]);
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
    fn missing_measurement_keeps_the_default_costs() {
        // The default table is exactly the original per-tile formula.
        let d = Costs::default();
        for rows in 1..=MAX_DRAFT + 1 {
            let old = 0.4 + 1.45 * rows.div_ceil(TILE) as f32;
            assert_eq!(d.cost(rows), old, "rows {rows}");
        }
        assert_eq!(Drafter::default().costs, d);
        assert_eq!(Drafter::with_costs(d).costs, d);
        // Same drafts with an explicit default table as with no table.
        let h: Vec<i32> = [5, 6, 7].repeat(8);
        let mut a = Drafter::default();
        let mut b = Drafter::with_costs(d);
        assert_eq!(a.draft(&h, MAX_DRAFT), b.draft(&h, MAX_DRAFT));
    }

    #[test]
    fn measured_costs_decide_whether_and_how_far_to_draft() {
        let h: Vec<i32> = [5, 6, 7].repeat(8);
        // Passes that cost as much as a decode step: draft to the maximum.
        let cheap = Costs::measured([1.; TILES]).unwrap();
        assert_eq!(
            Drafter::with_costs(cheap).draft(&h, MAX_DRAFT).len(),
            MAX_DRAFT
        );
        // Passes a hundred times a decode step never pay: no draft.
        let dear = Costs::measured([100.; TILES]).unwrap();
        assert!(Drafter::with_costs(dear).draft(&h, MAX_DRAFT).is_empty());
        // Ratios must be finite and positive, one per tile count.
        assert!(Costs::measured([1., 0., 2., 3.]).is_none());
        assert!(Costs::measured([1., f32::NAN, 2., 3.]).is_none());
        assert!(Costs::measured([1., f32::INFINITY, 2., 3.]).is_none());
        let m = Costs::measured([1.5, 2.5, 3.5, 4.5]).unwrap();
        assert_eq!(m.cost(1), 1.5);
        assert_eq!(m.cost(4), 1.5);
        assert_eq!(m.cost(5), 2.5);
        assert_eq!(m.cost(16), 4.5);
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
            spent += Costs::default().cost(drafts.len() + 1);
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

    #[test]
    fn short_structured_answers_avoid_wasting_verify_passes() {
        // Model a short JSON-like reply where a repeated prefix ("key": )
        // appears twice with different values, then new fields follow.
        let prompt = [1, 2, 3, 4, 5, 10, 1, 2, 3, 4, 11];
        let mut h = prompt.to_vec();
        let mut d = Drafter::with_costs(Costs::built_in(true));
        let mut drafted = 0usize;
        let mut kept = 0usize;
        let mut passes = 0usize;
        // Repeated 4-token template prefix followed by distinct payload tokens.
        let reply = [1, 2, 3, 4, 20, 21, 1, 2, 3, 4, 30, 31, 1, 2, 3, 4, 40, 41];
        let mut pos = 0;
        while pos < reply.len() {
            let room = reply.len() - pos - 1;
            let drafts = d.draft(&h, MAX_DRAFT.min(room));
            if drafts.is_empty() {
                let t = reply[pos];
                d.observe(t);
                h.push(t);
                pos += 1;
                continue;
            }
            passes += 1;
            drafted += drafts.len();
            let predictions: Vec<usize> = (0..=drafts.len())
                .map(|i| reply.get(pos + i).copied().unwrap_or(99) as usize)
                .collect();
            let m = accepted(&drafts, &predictions);
            kept += m;
            d.record(drafts.len(), m);
            h.extend(predictions[..=m].iter().map(|&t| t as i32));
            pos += m + 1;
        }
        assert!(
            passes <= 2 && drafted <= 6,
            "too many wasted guesses: passes={passes} drafted={drafted} kept={kept}"
        );
    }
}
