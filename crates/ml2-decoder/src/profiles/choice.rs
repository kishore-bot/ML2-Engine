//! Finds the fastest share of the GPU on the generated tokens themselves, and in
//! the same way how many threads a reply can do without.
//!
//! No list of chips can say how much memory speed the CPU leaves to the GPU, so
//! this compares. A trial takes turns between a share and the CPU alone, two
//! tokens each, and times the second of both. Heat, other apps and a growing
//! context then slow both sides alike.
use std::time::Duration;

/// Tokens before the time of a token counts as usual, and before a first trial.
const FIRST: usize = 16;
/// Tokens between trials while the GPU is in use. A trial costs about as much
/// as the CPU alone would for ten tokens.
const AGAIN: usize = 1000;
/// The same after a share that had helped lost a trial. Something else may have
/// used the GPU for a moment. Doubles with every further loss.
const RETRY: usize = 64;
/// A share this much slower than usual gets a trial early.
const SLOW: f32 = 1.25;
/// Tokens after a new share that are not timed. The GPU learns its jobs in two.
const WARM: usize = 4;
/// Up to this time per token against the CPU alone a larger share may still help.
const ONWARD: f32 = 1.05;

/// What a trial asks for. Times are per token, against none of what it tries.
#[derive(Clone, Copy)]
pub(super) struct Rules {
    /// Tokens before the first trial, so that short replies pay nothing.
    first: usize,
    turns: usize,
    /// Time that a new share has to reach, and one that is in use.
    start: f32,
    stay: f32,
    /// Against the best share so far, for another one to replace it.
    edge: f32,
}

/// The GPU has to earn its power. Another share has to be clearly better, because
/// a wrong one stays for days and those next to the best are nearly as fast.
const GPU: Rules = Rules {
    first: FIRST,
    turns: 5,
    start: 0.97,
    stay: 0.98,
    edge: 0.97,
};

/// Threads less than a reply may use. Each one saves a fifth or more of the
/// processor time, so equal speed is enough. That takes more turns to tell, but
/// they cost nothing where it is true.
pub(super) const THREADS: Rules = Rules {
    first: 64,
    turns: 15,
    start: 1.01,
    stay: 1.02,
    edge: 1.005,
};
/// Tokens before the shares next to a first guess are tried. That takes about half
/// a second in all, and a chip with a first guess is fast without it.
const EXPLORE: usize = 256;

/// Which share a trial takes after the one it has just timed.
#[derive(Clone, Copy, PartialEq)]
enum Way {
    /// From the smallest share on to larger ones, unless one is bad.
    Up,
    /// The share in use, and smaller ones only if it is bad.
    Check,
    /// The share in use, and if it is good the ones next to it too.
    Explore,
    /// Larger ones while they gain, then smaller ones if the first did not.
    Climb { from: usize },
    /// Smaller ones while they gain.
    Descend,
}

struct Trial {
    rules: Rules,
    way: Way,
    /// Index of the share.
    at: usize,
    warm: usize,
    times: Vec<f32>,
    /// Time against the CPU alone, share and seconds per token.
    best: (f32, usize, f32),
}

impl Trial {
    /// Time per token against the CPU alone from which the share is bad.
    fn limit(&self) -> f32 {
        match self.way {
            Way::Up => ONWARD,
            Way::Check | Way::Explore => self.rules.stay,
            Way::Climb { .. } | Way::Descend => self.best.0 * self.rules.edge,
        }
    }

    /// Time per token against the CPU alone in each turn so far, sorted.
    fn ratios(&self) -> Vec<f32> {
        let turns = self.times.as_chunks::<4>().0;
        let mut ratios: Vec<f32> = turns.iter().map(|t| t[1] / t[3]).collect();
        ratios.sort_by(f32::total_cmp);
        ratios
    }

    /// Median time of a token with the share.
    fn pace(&self) -> f32 {
        let mut times: Vec<f32> = self.times.as_chunks::<4>().0.iter().map(|t| t[1]).collect();
        times.sort_by(f32::total_cmp);
        times[times.len() / 2]
    }

    /// What to time next, after a share that is good or not, and better than
    /// the best before it or not. None ends the trial.
    fn next(&mut self, good: bool, gained: bool, shares: usize) -> Option<usize> {
        let up = Some(self.at + 1).filter(|&at| at < shares);
        let down = self.at.checked_sub(1);
        match self.way {
            Way::Up => up.filter(|_| good),
            Way::Check | Way::Explore if !good => {
                self.way = Way::Check;
                down
            }
            Way::Check => None,
            Way::Explore if up.is_some() => {
                self.way = Way::Climb { from: self.at };
                up
            }
            Way::Explore => {
                self.way = Way::Descend;
                down
            }
            Way::Climb { .. } if gained => up,
            Way::Climb { from } if self.at == from + 1 => {
                self.way = Way::Descend;
                from.checked_sub(1)
            }
            Way::Climb { .. } => None,
            Way::Descend => down.filter(|_| gained),
        }
    }

    /// Two shares that both help are closer to each other than to none.
    fn turns(&self) -> usize {
        match self.way {
            Way::Explore | Way::Climb { .. } | Way::Descend => 2 * self.rules.turns - 1,
            _ => self.rules.turns,
        }
    }

    /// All turns are over, or most of them were bad already.
    fn decided(&self) -> bool {
        let ratios = self.ratios();
        let bad = ratios.iter().filter(|&&r| r >= self.limit()).count();
        ratios.len() == self.turns() || bad > self.turns() / 2
    }
}

/// The fastest share, its seconds per token (0 if unknown) and the threads.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(super) struct Peak {
    pub share: usize,
    pub time: f32,
    pub threads: usize,
}

pub(super) struct Choice {
    rules: Rules,
    /// Percent, ascending. Never 100, the CPU always keeps some rows.
    shares: &'static [usize],
    /// In use between trials.
    kept: usize,
    /// Time per token against the CPU alone in the last trial.
    ratio: Option<f32>,
    trial: Option<Trial>,
    /// Tokens since the last trial, and how many there should be.
    since: usize,
    wait: usize,
    /// `wait` after the next loss. None if no share has helped yet.
    retry: Option<usize>,
    /// Moving average of the time per token, and what it was in the trial.
    mean: f32,
    usual: f32,
    /// What the last trial that says something about this device found, for the
    /// next start. A loss after a gain does not.
    peak: Option<Peak>,
    threads: usize,
    off: bool,
    /// The shares next to the one in use were timed on this device.
    explored: bool,
    /// The token of the last `next` could not use the GPU, so it says nothing.
    idle: bool,
    /// Keep the first guess and time nothing, with `ML2_ADAPT=0`.
    fixed: bool,
}

impl Choice {
    pub(super) fn new(shares: &'static [usize]) -> Self {
        Self {
            rules: GPU,
            shares,
            kept: 0,
            ratio: None,
            trial: None,
            since: 0,
            wait: FIRST,
            retry: None,
            mean: 0.,
            usual: 0.,
            peak: None,
            threads: 0,
            off: false,
            explored: false,
            idle: false,
            fixed: false,
        }
    }

    /// Choose by other rules, before the first token.
    pub(super) fn by(mut self, rules: Rules) -> Self {
        (self.rules, self.wait) = (rules, rules.first);
        self
    }

    /// Whether a trial runs. Only one thing can be timed at once.
    pub(super) fn trying(&self) -> bool {
        self.trial.is_some()
    }

    /// Time nothing if `fixed`.
    pub(super) fn fix(mut self, fixed: bool) -> Self {
        self.fixed = fixed;
        self
    }

    /// Begin with `share` or else the largest one, if nothing is known yet.
    pub(super) fn expect_gain(&mut self, share: usize) {
        if self.kept == 0 && self.trial.is_none() && !self.off {
            let known = self.shares.iter().find(|&&s| s == share);
            self.kept = *known.unwrap_or(&self.shares[self.shares.len() - 1]);
            self.wait = EXPLORE;
            self.retry = Some(RETRY);
        }
    }

    /// Begin with what an earlier start found, if nothing is known yet.
    pub(super) fn resume(&mut self, peak: Peak) {
        if self.peak.is_some() || self.kept > 0 || self.off {
            return;
        }
        if peak.share == 0 {
            self.off = true;
        } else if self.shares.contains(&peak.share) {
            (self.kept, self.usual, self.threads) = (peak.share, peak.time, peak.threads);
            (self.wait, self.retry) = (AGAIN, Some(RETRY));
            self.explored = true;
        } else {
            return;
        }
        self.peak = Some(peak);
    }

    pub(super) fn peak(&self) -> Option<Peak> {
        self.peak
    }

    /// Another session had the GPU during this token, which says nothing about
    /// a share then. A trial starts over.
    pub(super) fn pause(&mut self) {
        if let Some(t) = &mut self.trial {
            t.times.clear();
        }
    }

    pub(super) fn turn_off(&mut self) {
        self.kept = 0;
        self.trial = None;
        self.off = true;
    }

    /// No share ever helped, or the GPU failed.
    pub(super) fn is_off(&self) -> bool {
        self.off
    }

    /// The share in use, not that of a trial.
    pub(super) fn kept(&self) -> usize {
        self.kept
    }

    pub(super) fn ratio(&self) -> Option<f32> {
        self.ratio
    }

    /// Percent for the next token, which runs on `threads`. The GPU only works
    /// beside several threads, so a single one says nothing about it.
    pub(super) fn next(&mut self, threads: usize) -> usize {
        self.idle = threads < 2;
        if self.idle {
            return 0;
        }
        if threads != self.threads {
            // Times of before say nothing now.
            self.threads = threads;
            self.since = 0;
            if self.kept > 0 && self.usual > 0. {
                (self.wait, self.usual) = (FIRST, 0.);
            }
            if let Some(t) = &mut self.trial {
                t.times.clear();
            }
        }
        match &self.trial {
            Some(t) if t.warm > 0 || t.times.len() % 4 < 2 => self.shares[t.at],
            Some(_) => 0,
            None => self.kept,
        }
    }

    /// The token of the last `next` took this long.
    pub(super) fn record(&mut self, time: Duration) {
        if self.off || self.idle || self.fixed {
            return;
        }
        let time = time.as_secs_f32();
        if let Some(t) = &mut self.trial {
            if t.warm > 0 {
                t.warm -= 1;
                return;
            }
            t.times.push(time);
            if t.decided() {
                self.judge();
            }
            return;
        }
        self.since += 1;
        if self.since <= FIRST / 2 {
            self.mean = time;
        }
        self.mean += (time - self.mean) / 8.;
        if self.since == FIRST && self.usual == 0. {
            self.usual = self.mean;
        }
        let slow = self.mean > SLOW * self.usual;
        let shifted = self.kept > 0 && self.since > 4 * FIRST && slow;
        if self.since >= self.wait || shifted {
            let at = self.shares.iter().position(|&s| s == self.kept);
            let (way, limit) = match at {
                None => (Way::Up, self.rules.start),
                Some(_) if self.explored => (Way::Check, self.rules.stay),
                Some(_) => (Way::Explore, self.rules.stay),
            };
            self.trial = Some(Trial {
                rules: self.rules,
                way,
                at: at.unwrap_or(0),
                warm: WARM,
                times: Vec::with_capacity(4 * self.rules.turns),
                best: (limit, 0, 0.),
            });
        }
    }

    fn judge(&mut self) {
        let Some(mut t) = self.trial.take() else {
            return;
        };
        // The mean of the middle half, which outliers do not reach.
        let ratios = t.ratios();
        let rest = ratios.len() / 4;
        let middle = &ratios[rest..ratios.len() - rest];
        let ratio = middle.iter().sum::<f32>() / middle.len() as f32;
        let good = ratio < t.limit();
        let edge = if t.best.1 > 0 { t.rules.edge } else { 1. };
        let gained = ratio < t.best.0 * edge;
        if gained {
            t.best = (ratio, self.shares[t.at], t.pace());
        }
        let next = t.next(good, gained, self.shares.len());
        self.ratio = Some(if t.best.1 > 0 { t.best.0 } else { ratio });
        if let Some(at) = next {
            (t.at, t.warm) = (at, WARM);
            t.times.clear();
            self.trial = Some(t);
            return;
        }
        (self.kept, self.usual) = (t.best.1, t.best.2);
        self.explored = self.kept > 0;
        if self.kept > 0 || self.retry.is_none() {
            self.peak = Some(Peak {
                share: self.kept,
                time: self.usual,
                threads: self.threads,
            });
        }
        self.since = 0;
        (self.wait, self.retry) = match self.retry {
            _ if self.kept > 0 => (AGAIN, Some(RETRY)),
            Some(wait) => (wait, Some(AGAIN.min(2 * wait))),
            None => {
                self.off = true;
                (AGAIN, None)
            }
        };
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const TURNS: usize = GPU.turns;

    /// Runs tokens whose cost depends on the share and the token's number.
    fn run(choice: &mut Choice, tokens: usize, cost: impl Fn(usize, usize) -> f32) -> Vec<usize> {
        let step = |i| {
            let share = choice.next(4);
            choice.record(Duration::from_secs_f32(cost(share, i) / 1000.));
            share
        };
        (0..tokens).map(step).collect()
    }

    fn new() -> Choice {
        Choice::new(&[35, 70])
    }

    #[test]
    fn keeps_what_is_faster_and_leaves_the_rest() {
        // A tablet whose memory has room, a phone whose has none, and a chip
        // between them.
        let fast = |s: usize, _| 14. - s as f32 / 15.;
        let slow = |s: usize, _| 50. + s as f32 / 4.;
        let middle = |s: usize, _| [14f32, 11., 12.][s / 35];
        for (cost, kept) in [
            (&fast as &dyn Fn(usize, usize) -> f32, 70),
            (&slow as &dyn Fn(usize, usize) -> f32, 0),
            (&middle as &dyn Fn(usize, usize) -> f32, 35),
        ] {
            let mut choice = new();
            let shares = run(&mut choice, 200, cost);
            assert_eq!((choice.kept(), choice.is_off()), (kept, kept == 0));
            assert!(shares[..FIRST].iter().all(|&s| s == 0));
            // Ten tokens of a trial, and those that learn, may be slower.
            let tried = shares.iter().filter(|&&s| s != kept).count();
            assert!(tried <= FIRST + 2 * (WARM + 4 * TURNS));
            // Three bad turns settle it.
            if kept == 0 {
                assert_eq!(shares.iter().filter(|&&s| s > 0).count(), WARM + 2 * 3);
            }
        }
    }

    #[test]
    fn noise_and_drift_do_not_change_the_choice() {
        let noise = |i: usize| [0., 1.5, 0.3, 0.8, 0., 0.4, 2.][i * 5 % 7];
        for (step, kept) in [(-0.06f32, 70), (0.1, 0)] {
            let mut choice = new();
            // Gets 60% slower over the run, and some tokens far slower still.
            run(&mut choice, 300, |s, i| {
                let rare = if i % 11 == 0 { 30. } else { 0. };
                (14. + step * s as f32) * (1. + i as f32 / 500.) + noise(i) + rare
            });
            assert_eq!(choice.kept(), kept);
        }
    }

    #[test]
    fn a_first_guess_is_checked_and_conditions_may_change() {
        let mut choice = new();
        choice.expect_gain(70);
        let fast = |s: usize, _| 14. - s as f32 / 15.;
        let shares = run(&mut choice, AGAIN, fast);
        assert!(shares[..EXPLORE].iter().all(|&s| s == 70));
        let tried = shares.iter().filter(|&&s| s != 70).count();
        assert!((1..=2 * (WARM + 4 * TURNS)).contains(&tried));
        // The planned check changes nothing and costs little.
        let shares = run(&mut choice, AGAIN, fast);
        assert_eq!(shares.iter().filter(|&&s| s == 0).count(), 2 * TURNS);
        assert_eq!(choice.kept(), 70);
        // Something else needs the GPU now, for longer and longer.
        let slow = |s: usize, _| 14. + s as f32 / 10.;
        run(&mut choice, 200, slow);
        assert_eq!((choice.kept(), choice.is_off()), (0, false));
        let shares = run(&mut choice, 2 * AGAIN, slow);
        assert!(shares.iter().filter(|&&s| s > 0).count() < 60);
        run(&mut choice, AGAIN + 100, fast);
        assert_eq!(choice.kept(), 70);
        choice.turn_off();
        choice.expect_gain(70);
        assert_eq!(choice.next(4), 0);
    }

    #[test]
    fn the_shares_next_to_a_first_guess_are_tried_once() {
        // The fastest share is the guess, one above it or one below it.
        for best in [35usize, 60, 80] {
            let cost = |s: usize, _| match s {
                0 => 14.,
                s => 10. + s.abs_diff(best) as f32 / 20.,
            };
            let mut choice = Choice::new(&[35, 60, 80]);
            choice.expect_gain(60);
            let shares = run(&mut choice, EXPLORE + 240, cost);
            assert!(shares[..EXPLORE].iter().all(|&s| s == 60));
            assert_eq!(choice.kept(), best);
            // From here on only that share is checked, also at the next start.
            let mut later = Choice::new(&[35, 60, 80]);
            later.resume(choice.peak().unwrap());
            for choice in [&mut choice, &mut later] {
                let shares = run(choice, 2 * AGAIN, cost);
                assert!(shares.iter().all(|&s| s == best || s == 0));
            }
        }
        // Equal shares stay where they are.
        let mut choice = Choice::new(&[35, 60, 80]);
        choice.expect_gain(60);
        run(
            &mut choice,
            EXPLORE + 240,
            |s, _| if s == 0 { 14. } else { 10. },
        );
        assert_eq!(choice.kept(), 60);
    }

    #[test]
    fn noise_rarely_moves_a_good_first_guess() {
        // As on the Adreno 732, where 60 is best and every token is off by up to 5%.
        let cost = |s: usize| match s {
            0 => 14f32,
            35 => 11.,
            60 => 10.,
            _ => 10.2,
        };
        let state = std::cell::Cell::new(7u32);
        let noisy = || {
            state.set(state.get().wrapping_mul(1664525).wrapping_add(1013904223));
            0.95 + (state.get() >> 16) as f32 / 65536. / 10.
        };
        let mut moved = 0;
        for _ in 0..400 {
            let mut choice = Choice::new(&[35, 60, 80]);
            choice.expect_gain(60);
            run(&mut choice, EXPLORE + 240, |s, _| cost(s) * noisy());
            moved += usize::from(choice.kept() != 60);
        }
        assert!(moved <= 8, "{moved} of 400");
        // A share that is much better is found all the same.
        let better = |s: usize| if s == 80 { 9. } else { cost(s) };
        let mut found = 0;
        for _ in 0..400 {
            let mut choice = Choice::new(&[35, 60, 80]);
            choice.expect_gain(60);
            run(&mut choice, EXPLORE + 240, |s, _| better(s) * noisy());
            found += usize::from(choice.kept() == 80);
        }
        assert!(found >= 380, "{found} of 400");
        // Fewer threads that are as fast, and some that are 3% slower each.
        let mut kept = [0; 2];
        for _ in 0..400 {
            for (kept, slower) in kept.iter_mut().zip([0., 0.3]) {
                let mut less = Choice::new(&[1, 2]).by(THREADS);
                run(&mut less, 300, |s, _| (10. + s as f32 * slower) * noisy());
                *kept += usize::from(less.kept() > 0);
            }
        }
        assert!(kept[0] >= 380 && kept[1] <= 32, "{kept:?} of 400");
    }

    #[test]
    fn threads_go_only_if_nothing_is_lost() {
        // Time per token without none, one and two of the threads.
        for (cost, kept) in [
            ([10., 9.99, 9.99], 2),
            ([10., 9.99, 10.4], 1),
            ([10., 10.3, 10.6], 0),
        ] {
            let mut less = Choice::new(&[1, 2]).by(THREADS);
            let tried = run(&mut less, 400, |s, _| cost[s]);
            assert!(tried[..THREADS.first].iter().all(|&s| s == 0));
            assert_eq!((less.kept(), less.trying()), (kept, false));
            // Checked again now and then, and that changes nothing.
            run(&mut less, 2 * AGAIN, |s, _| cost[s]);
            assert_eq!(less.kept(), kept);
        }
    }

    #[test]
    fn a_single_thread_and_a_fixed_choice_find_nothing() {
        let slow = |s: usize| Duration::from_secs_f32((14. + s as f32) / 1000.);
        let mut choice = new();
        choice.expect_gain(70);
        for _ in 0..500 {
            assert_eq!(choice.next(1), 0);
            choice.record(slow(0));
        }
        assert_eq!((choice.kept(), choice.peak()), (70, None));
        assert_eq!(choice.next(4), 70);
        let mut choice = new().fix(true);
        choice.expect_gain(70);
        assert!(
            run(&mut choice, 500, |s, _| 14. + s as f32)
                .iter()
                .all(|&s| s == 70)
        );
    }

    #[test]
    fn later_starts_begin_with_the_peak() {
        let fast = |s: usize, _| 14. - s as f32 / 15.;
        let slow = |s: usize, _| 14. + s as f32 / 10.;
        let mut first = new();
        run(&mut first, 200, fast);
        let peak = first.peak().unwrap();
        assert_eq!((peak.share, peak.threads), (70, 4));
        assert!((peak.time * 1000. - fast(70, 0)).abs() < 0.01);
        let mut later = new();
        later.resume(peak);
        assert!(run(&mut later, AGAIN, fast).iter().all(|&s| s == 70));
        // Not that fast today: the CPU takes over, and the peak stays saved.
        let mut busy = new();
        busy.resume(peak);
        run(&mut busy, 4 * FIRST + 40, slow);
        assert_eq!((busy.kept(), busy.peak()), (0, Some(peak)));
        run(&mut busy, 200, fast);
        assert_eq!(busy.kept(), 70);
        // A device where no share helps, and a value that is none.
        let mut none = new();
        run(&mut none, 100, slow);
        let mut later = new();
        later.resume(none.peak().unwrap());
        assert!(later.is_off());
        let mut other = new();
        other.resume(Peak { share: 99, ..peak });
        assert_eq!((other.kept(), other.is_off()), (0, false));
    }

    #[test]
    fn tokens_without_the_gpu_do_not_count() {
        let mut choice = new();
        let fast = |s: usize, _| 14. - s as f32 / 15.;
        run(&mut choice, FIRST + WARM + 5, fast);
        for _ in 0..500 {
            assert_eq!(choice.next(4), 35);
            choice.pause();
        }
        run(&mut choice, 60, fast);
        assert_eq!(choice.kept(), 70);
    }

    #[test]
    fn other_threads_start_a_trial_over() {
        let mut choice = new();
        let cost = |s: usize| 14. - s as f32 / 15.;
        run(&mut choice, FIRST + WARM + 6, |s, _| cost(s));
        // Half the threads from here on, twice the time.
        for _ in 0..60 {
            let share = choice.next(2);
            choice.record(Duration::from_secs_f32(cost(share) / 500.));
        }
        assert_eq!(choice.kept(), 70);
        assert!(choice.ratio().is_some_and(|r| (0.6..0.7).contains(&r)));
    }
}
