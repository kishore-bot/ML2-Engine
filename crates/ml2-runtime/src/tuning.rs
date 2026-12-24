//! Per-session tuning on an explicit representative prompt. Keep the user's
//! thread cap, memory policy and thermal governor active for every candidate.
use super::{Error, Input, Session, speculate};
use ml2_decoder::CpuSettings;
use std::{
    sync::atomic::AtomicBool,
    time::{Duration, Instant},
};

#[derive(Clone, Copy, Debug)]
pub struct Trial {
    pub settings: CpuSettings,
    pub first: Duration,
    pub rest: Duration,
    pub elapsed: Duration,
}
#[derive(Debug)]
pub struct Calibration {
    pub trials: Vec<Trial>,
    pub selected: CpuSettings,
}

fn candidates(base: CpuSettings) -> Vec<CpuSettings> {
    let mut result = vec![base];
    for (decode_split, multi_token_kernel) in
        [(false, false), (true, true), (true, false), (false, true)]
    {
        let c = CpuSettings {
            decode_split,
            multi_token_kernel,
            ..base
        };
        if !result.contains(&c) {
            result.push(c);
        }
    }
    result
}
// The cache belongs to one verified model, process and device. It holds
// timings and excludes prompt contents and tokens.
#[derive(Default)]
pub(super) struct Cache {
    base: Option<CpuSettings>,
    imported: Option<((usize, usize, usize, usize), CpuSettings)>,
    entries: Vec<Sample>,
    /// Verify-pass costs for guess-ahead, measured once per device and then
    /// frozen. None means the built-in defaults apply.
    costs: Option<speculate::Costs>,
}
struct Sample {
    shape: (usize, usize, usize),
    decode_steps: usize,
    trials: Vec<Trial>,
}
impl Cache {
    pub(super) fn has_imported_profile(&self) -> bool {
        self.imported.is_some()
    }
    pub(super) fn costs(&self) -> Option<speculate::Costs> {
        self.costs
    }
    fn insert(&mut self, base: CpuSettings, sample: Sample) {
        self.imported = None;
        self.base.get_or_insert(base);
        self.entries.retain(|e| e.shape != sample.shape);
        if self.entries.len() >= 8 {
            self.entries.remove(0);
        }
        self.entries.push(sample);
    }
    pub(super) fn lookup(
        &self,
        prompt: usize,
        batch: usize,
        threads: usize,
        limit: usize,
    ) -> Option<CpuSettings> {
        if let Some((key, settings)) = self.imported {
            return (key == (prompt, batch, threads, limit))
                .then_some(settings)
                .or(self.base);
        }
        let shape = (prompt.next_power_of_two(), batch, threads);
        self.entries
            .iter()
            .find(|e| e.shape == shape)
            .map(|e| choose(&e.trials, e.decode_steps, limit.saturating_sub(1)))
            .or(self.base)
    }
}
/// Middle value of an odd-length sample, the upper middle of an even one.
fn median(mut values: Vec<f32>) -> Option<f32> {
    if values.is_empty() {
        return None;
    }
    values.sort_by(f32::total_cmp);
    Some(values[values.len() / 2])
}

fn choose(trials: &[Trial], observed: usize, requested: usize) -> CpuSettings {
    // Forecast first-token time plus the cost of the requested decode steps.
    // Compare only combinations measured with identical score signatures.
    let cost =
        |t: Trial| t.first.as_nanos() * observed as u128 + t.rest.as_nanos() * requested as u128;
    let mut best = trials[0];
    for t in &trials[1..] {
        // Small differences on short requests are usually scheduling noise.
        if cost(*t) * 100 < cost(best) * 97 {
            best = *t;
        }
    }
    best.settings
}

impl Session {
    /// A profile can only change the two kernel flags tested by calibrate().
    /// The worker cap, precision, placement and governor remain session-owned.
    pub fn apply_cpu_profile(
        &mut self,
        prompt: usize,
        limit: usize,
        split: bool,
        multi: bool,
    ) -> Result<(), Error> {
        if !self.tuning_unrestricted(prompt, limit)? {
            return Err(Error::Invalid(
                "CPU profile needs an unrestricted CPU session",
            ));
        }
        self.reset_tuning();
        let mut settings = self.model.cpu_selection().settings();
        self.tuning.base = Some(settings);
        settings.decode_split = split;
        settings.multi_token_kernel = multi;
        self.tuning.imported = Some((
            (
                prompt,
                self.config.batch.min(prompt),
                self.config.threads,
                limit,
            ),
            settings,
        ));
        Ok(())
    }

    /// Time one decode step and verify passes over one and four tiles on the
    /// real forward pass, with a short context and a few repeats, and return
    /// the ratios; two and three tiles are interpolated, as the cost grows by
    /// whole tiles. None on any failure, when guess-ahead is off, and when the
    /// model cannot rewind or the batch is too small to verify a full draft;
    /// the defaults then apply.
    fn measure_costs(
        &mut self,
        ids: &[i32],
        batch: usize,
        threads: usize,
        cancel: &AtomicBool,
    ) -> Option<speculate::Costs> {
        const REPEATS: usize = 3;
        const TIMED: [usize; 2] = [1, 4];
        if speculate::parse(std::env::var("ML2_SPEC_NGRAM").ok().as_deref()) == 0 {
            return None;
        }
        let token = *ids.first()?;
        let context = speculate::MAX_DRAFT + 2;
        // A request refuses a batch larger than its context.
        let batch = batch.min(context);
        if batch <= speculate::MAX_DRAFT || context > self.config.context {
            return None;
        }
        let reserve = self.config.reserve_bytes;
        let mut decode = Vec::with_capacity(REPEATS);
        let mut verify: [Vec<f32>; 2] = Default::default();
        {
            let mut ctx = self
                .model
                .open_request_cancellable(context, batch, threads, reserve, cancel)
                .ok()?;
            if !ctx.can_rewind() {
                return None;
            }
            ctx.keep_undo();
            ctx.evaluate(&[token]).ok()?;
            let base = ctx.position();
            // Round 0 warms up and is not kept.
            for round in 0..=REPEATS {
                let begin = Instant::now();
                ctx.evaluate(&[token]).ok()?;
                // `verify` scores its rows, so the step must score its own.
                ctx.greedy_token().ok()?;
                let step = begin.elapsed().as_secs_f32();
                ctx.rewind(base).ok()?;
                if round > 0 {
                    decode.push(step);
                }
                for (&tiles, samples) in TIMED.iter().zip(verify.iter_mut()) {
                    let fed = vec![token; tiles * 4];
                    let begin = Instant::now();
                    ctx.verify(&fed).ok()?;
                    let pass = begin.elapsed().as_secs_f32();
                    ctx.rewind(base).ok()?;
                    if round > 0 {
                        samples.push(pass);
                    }
                }
            }
        }
        let step = median(decode)?;
        let [one, four] = verify;
        let (one, four) = (median(one)? / step, median(four)? / step);
        let per_tile = (four - one) / 3.;
        speculate::Costs::measured([one, one + per_tile, one + 2. * per_tile, four])
    }

    pub fn tuning_platform(&self) -> Option<Vec<String>> {
        ml2_hardware::snapdragon::tuning_platform()
    }

    pub fn tuning_unrestricted(&mut self, prompt: usize, limit: usize) -> Result<bool, Error> {
        Ok(self.phase_threads == [self.config.threads; 2]
            && self.tuning_headroom(prompt, limit)?.is_some()
            && self.control.unrestricted())
    }

    pub(super) fn reset_tuning(&mut self) {
        if let Some(original) = self.tuning.base.take() {
            self.model.set_cpu(original);
        }
        self.tuning.entries.clear();
        self.tuning.imported = None;
    }
    /// Calibrate an idle CPU-only session. The prompt is evaluated once for
    /// warmup and three times per candidate, with no user-visible token sink.
    /// Any failure restores the initial settings and profiling state.
    pub fn calibrate(
        &mut self,
        input: Input<'_>,
        limit: usize,
        cancel: &AtomicBool,
    ) -> Result<Calibration, Error> {
        if !(2..=32).contains(&limit) {
            return Err(Error::Invalid("calibration needs 2..32 output tokens"));
        }
        let original = self.model.cpu_selection().clone();
        let base = self.tuning.base.unwrap_or_else(|| original.settings());
        let ids = self.prompt_ids(input, limit)?;
        let prompt = ids.len();
        let budget = self.control.budget()?;
        let admitted = self.admission(prompt + limit, prompt, budget.batch)?;
        let mut cache = std::mem::take(&mut self.tuning);
        let timing = self.model.phase_timing_enabled();
        self.model.enable_phase_timing();
        let result = (|| {
            let options = candidates(base);
            let mut samples = vec![Vec::new(); options.len()];
            let mut run = |settings| -> Result<_, Error> {
                self.model.set_cpu(settings);
                let mut tokens = Vec::with_capacity(limit);
                let metrics = self.generate_ids(input, limit, cancel, |id, _| {
                    tokens.push(id);
                    true
                })?;
                let first = metrics
                    .first_token
                    .ok_or(Error::Invalid("calibration produced no token"))?;
                if metrics.generated < 2 {
                    return Err(Error::Invalid("insufficient calibration tokens"));
                }
                let p = metrics
                    .prefill
                    .ok_or(Error::Invalid("missing prefill profile"))?;
                let d = metrics
                    .decode
                    .ok_or(Error::Invalid("missing decode profile"))?;
                if metrics.workspace_bytes != admitted.workspace
                    || self.control.budget()?.batch != budget.batch
                {
                    return Err(Error::Stopped("batch budget changed during calibration"));
                }
                if metrics.final_threads != base.threads
                    || p.pool_threads != base.threads
                    || d.pool_threads != base.threads
                {
                    return Err(Error::Stopped("thread budget changed during calibration"));
                }
                Ok((
                    (
                        p.logits_hash,
                        d.logits_hash,
                        metrics.generated,
                        metrics.ended,
                        tokens,
                    ),
                    Trial {
                        settings,
                        first,
                        rest: metrics.elapsed.saturating_sub(first),
                        elapsed: metrics.elapsed,
                    },
                ))
            };
            let reference = run(base)?.0;
            for round in 0..3 {
                for i in 0..options.len() {
                    let j = (round + i) % options.len();
                    let (signature, t) = run(options[j])?;
                    if signature != reference {
                        return Err(Error::Invalid("calibration score mismatch"));
                    }
                    samples[j].push(t);
                }
            }
            let trials: Vec<_> = samples
                .into_iter()
                .map(|mut v| {
                    v.sort_by_key(|t| t.first);
                    let first = v[1].first;
                    v.sort_by_key(|t| t.rest);
                    let rest = v[1].rest;
                    v.sort_by_key(|t| t.elapsed);
                    Trial {
                        first,
                        rest,
                        ..v[1]
                    }
                })
                .collect();
            let steps = reference.2 - 1 + usize::from(reference.3);
            cache.insert(
                base,
                Sample {
                    shape: (prompt.next_power_of_two(), admitted.batch, budget.threads),
                    decode_steps: steps,
                    trials: trials.clone(),
                },
            );
            let selected = choose(&trials, steps, steps);
            // Guess-ahead costs are timed here, never in the decode path, and
            // a table that was measured once is kept for the rest of the session.
            if cache.costs.is_none() {
                self.model.set_cpu(selected);
                cache.costs = self.measure_costs(&ids, admitted.batch, budget.threads, cancel);
            }
            Ok(Calibration { selected, trials })
        })();
        self.tuning = cache;
        if !timing {
            self.model.disable_phase_timing();
        }
        match &result {
            Ok(report) => self.model.set_cpu(report.selected),
            Err(_) => self.model.set_cpu(original),
        }
        result
    }
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn imported_settings_only_apply_to_the_exact_request() {
        let base = CpuSettings::default();
        let faster = CpuSettings {
            decode_split: !base.decode_split,
            ..base
        };
        let cache = Cache {
            base: Some(base),
            imported: Some(((127, 8, 2, 16), faster)),
            ..Default::default()
        };
        assert_eq!(cache.lookup(127, 8, 2, 16), Some(faster));
        for (n, b, t, l) in [
            (128, 8, 2, 16),
            (127, 4, 2, 16),
            (127, 8, 1, 16),
            (127, 8, 2, 8),
        ] {
            assert_eq!(cache.lookup(n, b, t, l), Some(base));
        }
    }
    #[test]
    fn chooses_by_phase_cost_only_for_matching_budgets() {
        let base = CpuSettings {
            threads: 2,
            ..Default::default()
        };
        let alt = CpuSettings {
            multi_token_kernel: true,
            ..base
        };
        let trial = |settings, p, d| Trial {
            settings,
            first: Duration::from_millis(p),
            rest: Duration::from_millis(d),
            elapsed: Duration::from_millis(p + d),
        };
        let mut cache = Cache::default();
        cache.insert(
            base,
            Sample {
                shape: (64, 32, 2),
                decode_steps: 4,
                trials: vec![trial(base, 100, 40), trial(alt, 70, 80)],
            },
        );
        assert_eq!(cache.lookup(50, 32, 2, 1), Some(alt));
        assert_eq!(cache.lookup(50, 32, 2, 32), Some(base));
        assert_eq!(cache.lookup(50, 16, 2, 1), Some(base));
        assert_eq!(cache.lookup(50, 32, 1, 1), Some(base));
        assert_eq!(cache.lookup(160, 32, 2, 1), Some(base));
    }
    #[test]
    fn ignores_noise_and_respects_cap() {
        let base = CpuSettings {
            threads: 2,
            ..Default::default()
        };
        let options = candidates(base);
        assert_eq!(options.len(), 4);
        assert!(options.iter().all(|o| o.threads == 2));
        let trial = |i: usize, n| Trial {
            settings: options[i],
            first: Duration::from_millis(n),
            rest: Duration::ZERO,
            elapsed: Duration::from_millis(n),
        };
        assert_eq!(choose(&[trial(0, 100), trial(1, 98)], 1, 1), base);
        assert_eq!(choose(&[trial(0, 100), trial(1, 90)], 1, 1), options[1]);
    }
}
