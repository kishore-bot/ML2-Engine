//! Finds the fastest share of the GPU on the generated tokens themselves.
//!
//! No list of chips can say how much memory speed the CPU leaves to the GPU, so
//! this compares. A trial takes turns between a share and the CPU alone, two
//! tokens each, and times the second of both. Heat, other apps and a growing
//! context then slow both sides alike.
use std::time::Duration;

/// Tokens before the first trial, so that short replies pay nothing.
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
const TURNS: usize = 5;
/// Time per token against the CPU alone that a new share has to reach, and one
/// that is in use. Up to `ONWARD` a larger share may still help.
const START: f32 = 0.97;
const STAY: f32 = 0.98;
const ONWARD: f32 = 1.05;

struct Trial {
    /// Go on to larger shares unless this one is bad, or to smaller ones if it is.
    up: bool,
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
        if self.up { ONWARD } else { STAY }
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

    /// All turns are over, or most of them were bad already.
    fn decided(&self) -> bool {
        let ratios = self.ratios();
        let bad = ratios.iter().filter(|&&r| r >= self.limit()).count();
        ratios.len() == TURNS || bad > TURNS / 2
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
}

impl Choice {
    pub(super) fn new(shares: &'static [usize]) -> Self {
        Self {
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
        }
    }

    /// Begin with the largest share, if nothing is known yet.
    pub(super) fn expect_gain(&mut self) {
        if self.kept == 0 && self.trial.is_none() && !self.off {
            self.kept = self.shares[self.shares.len() - 1];
            self.wait = AGAIN;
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
        } else {
            return;
        }
        self.peak = Some(peak);
    }

    pub(super) fn trace(&self) -> String {
        let t = self.trial.as_ref().map(|t| (t.up, t.at, t.warm, t.times.len()));
        format!("{} {} {} {} {t:?}", self.kept, self.since, self.wait, self.threads)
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

    /// Percent for the next token, which runs on `threads`.
    pub(super) fn next(&mut self, threads: usize) -> usize {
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
        if self.off {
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
            let up = self.kept == 0;
            let at = self.shares.iter().position(|&s| s == self.kept);
            self.trial = Some(Trial {
                up,
                at: at.unwrap_or(0),
                warm: WARM,
                times: Vec::with_capacity(4 * TURNS),
                best: (if up { START } else { STAY }, 0, 0.),
            });
        }
    }

    fn judge(&mut self) {
        let Some(mut t) = self.trial.take() else {
            return;
        };
        let ratios = t.ratios();
        let ratio = ratios[ratios.len() / 2];
        let good = ratio < t.limit();
        if ratio < t.best.0 {
            t.best = (ratio, self.shares[t.at], t.pace());
        }
        let next = match (t.up, good) {
            (true, true) => Some(t.at + 1).filter(|&at| at < self.shares.len()),
            (false, false) => t.at.checked_sub(1),
            _ => None,
        };
        self.ratio = Some(if t.best.1 > 0 { t.best.0 } else { ratio });
        if let Some(at) = next {
            (t.at, t.warm) = (at, WARM);
            t.times.clear();
            self.trial = Some(t);
            return;
        }
        (self.kept, self.usual) = (t.best.1, t.best.2);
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
        choice.expect_gain();
        let fast = |s: usize, _| 14. - s as f32 / 15.;
        let shares = run(&mut choice, AGAIN, fast);
        assert!(shares.iter().all(|&s| s == 70));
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
        choice.expect_gain();
        assert_eq!(choice.next(4), 0);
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
