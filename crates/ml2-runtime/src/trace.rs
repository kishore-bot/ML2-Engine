//! Diagnostic-only teacher forcing. One vocabulary vector per step.
use crate::{Error, Input, Session, sampling};
use std::sync::atomic::{AtomicBool, Ordering};

#[derive(Debug)]
pub struct Prediction {
    pub index: usize,
    pub best: usize,
    pub second: usize,
    pub score: f32,
    pub margin: f64,
    pub forced: usize,
    pub forced_score: f32,
    pub hash: u64,
}
fn prediction(scores: &[f32], index: usize, target: Option<usize>) -> Result<Prediction, Error> {
    let best = sampling::greedy(scores)?;
    let second = sampling::greedy_unmasked(scores, |i| i != best)?;
    let forced = target.unwrap_or(best);
    let forced_score = *scores
        .get(forced)
        .ok_or(Error::Invalid("teacher token outside vocabulary"))?;
    let score = scores[best];
    if !forced_score.is_finite() {
        return Err(Error::InvalidLogits);
    }
    let hash = scores.iter().fold(0xcbf29ce484222325u64, |h, s| {
        (h ^ u64::from(s.to_bits())).wrapping_mul(0x100000001b3)
    });
    Ok(Prediction {
        index,
        best,
        second,
        score,
        margin: f64::from(score) - f64::from(scores[second]),
        forced,
        forced_score,
        hash,
    })
}
impl Session {
    /// With no targets, collect a greedy baseline. Otherwise always advance on
    /// the supplied target, even when the local prediction differs.
    pub fn replay(
        &mut self,
        input: Input<'_>,
        limit: usize,
        targets: &[usize],
        cancel: &AtomicBool,
        mut observe: impl FnMut(&Prediction, &[f32]) -> bool,
    ) -> Result<(), Error> {
        if !targets.is_empty() && targets.len() != limit {
            return Err(Error::Invalid("one teacher token required per step"));
        }
        if cancel.load(Ordering::Relaxed) {
            return Err(Error::Cancelled);
        }
        let ids = self.prompt_ids(input, limit)?;
        let mut budget = self.control.budget()?;
        budget.threads = budget.threads.min(self.phase_threads[0]);
        let positions = ids.len() + limit;
        let admission = self.admission(positions, ids.len(), budget.batch)?;
        let mut ctx = self
            .model
            .open_request_cancellable(
                positions,
                admission.batch,
                budget.threads,
                self.config.reserve_bytes,
                cancel,
            )
            .map_err(super::load_error)?;
        let mut offset = 0;
        let mut pending = None;
        let mut step = 0;
        while step < limit {
            if cancel.load(Ordering::Relaxed) {
                return Err(Error::Cancelled);
            }
            let mut next = self.control.budget()?;
            let decode = pending.is_some();
            next.threads = self
                .control
                .paced(next.threads, decode)
                .min(self.phase_threads[usize::from(decode)]);
            if next.threads != budget.threads {
                ctx.set_threads(next.threads)
            }
            budget = next;
            if let Some(id) = pending.take() {
                ctx.evaluate(&[id])?;
            } else {
                let end = ids.len().min(offset + admission.batch.min(budget.batch));
                if end < ids.len() {
                    ctx.append_prefix(&ids[offset..end])?;
                } else {
                    ctx.evaluate(&ids[offset..end])?;
                }
                offset = end;
                if offset < ids.len() {
                    continue;
                }
            }
            let logits = ctx.logits()?;
            let item = prediction(logits, step, targets.get(step).copied())?;
            if !observe(&item, logits) {
                return Err(Error::Cancelled);
            }
            step += 1;
            if self.vocab.is_end(item.forced) {
                if !targets.is_empty() && step != limit {
                    return Err(Error::Invalid("teacher continued after EOS"));
                }
                break;
            }
            pending = Some(
                i32::try_from(item.forced).map_err(|_| Error::Invalid("teacher id overflow"))?,
            );
        }
        Ok(())
    }
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn tied_and_divergent_scores() {
        let r = prediction(&[1., 5., 5.], 1, Some(0)).unwrap();
        assert_eq!((r.best, r.second, r.margin, r.forced_score), (1, 2, 0., 1.));
        assert!(prediction(&[1., 2.], 0, Some(2)).is_err());
        assert!(prediction(&[1., f32::NAN], 0, None).is_err());
    }
}
