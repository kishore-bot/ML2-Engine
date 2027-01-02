//! Checkpoint admission and per-request workspace sizing. All sizes are bytes.
use super::{Config, Error, Kernels, Session};
use std::path::{Path, PathBuf};
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum MemoryPolicy {
    /// Keep the exact requested checkpoint, streaming when necessary.
    #[default]
    Capacity,
    /// Prefer the smallest caller-approved resident checkpoint.
    Performance,
    /// Keep caller order unless the model cannot be kept resident.
    Automatic,
}
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Admission {
    pub batch: usize,
    pub workspace: u64,
    pub available: Option<u64>,
}

fn fit(
    max: usize,
    reserve: u64,
    free: Option<u64>,
    mut cost: impl FnMut(usize) -> Result<u64, Error>,
) -> Result<Admission, Error> {
    let mut batch = max;
    loop {
        let workspace = cost(batch)?;
        let required = workspace
            .checked_add(reserve)
            .ok_or(Error::Invalid("workspace overflow"))?;
        if free.is_none_or(|n| n >= required) || batch == 1 {
            // The decoder can still release a resident copy before rejecting
            // the last candidate. It performs a fresh check before allocation.
            return Ok(Admission {
                batch,
                workspace,
                available: free,
            });
        }
        batch = batch.div_ceil(2);
    }
}
impl Session {
    pub(crate) fn admission(
        &self,
        positions: usize,
        prompt: usize,
        cap: usize,
    ) -> Result<Admission, Error> {
        let full = self.config.batch;
        // Every batch reads most experts once, so reading them from the file
        // costs less in fewer, larger batches. A caller that asked for short
        // ones, or a reduced budget, keeps them.
        let cap = if cap >= full && full >= crate::config::BATCH && self.model.streams_experts() {
            self.config.context.min(ml2_decoder::MAX_BATCH)
        } else {
            cap.min(full)
        };
        let max = cap.min(prompt);
        if max == 0 {
            return Err(Error::Invalid("empty batch"));
        }
        fit(
            max,
            self.config.reserve_bytes,
            ml2_policy::available_memory(),
            |b| Ok(self.model.request_workspace(positions, b)?),
        )
    }
    /// Spare memory after reserving the request workspace and device headroom.
    /// A restricted governor or missing memory reading prevents tuning.
    pub(super) fn tuning_headroom(
        &mut self,
        prompt: usize,
        limit: usize,
    ) -> Result<Option<u64>, Error> {
        let positions = prompt
            .checked_add(limit)
            .filter(|&n| n <= self.config.context)
            .ok_or(Error::Invalid("invalid tuning context"))?;
        if prompt == 0 || limit == 0 {
            return Err(Error::Invalid("empty tuning request"));
        }
        let budget = self.control.budget()?;
        if budget.threads < self.config.threads || budget.batch < self.config.batch {
            return Ok(None);
        }
        let plan = self.admission(positions, prompt, budget.batch)?;
        if plan.batch < prompt.min(self.config.batch) {
            return Ok(None);
        }
        Ok(plan
            .available
            .and_then(|free| free.checked_sub(self.config.reserve_bytes))
            .and_then(|v| v.checked_sub(plan.workspace))
            .and_then(|v| v.checked_sub(128 << 20)))
    }
    /// Alternatives are explicitly approved by the caller. No directory scanning.
    /// Selected files still go through the normal whole-model digest check.
    pub fn open_candidates(
        primary: &Path,
        alternatives: &[PathBuf],
        cfg: Config,
        kernels: Kernels,
        policy: MemoryPolicy,
    ) -> Result<(Session, PathBuf), Error> {
        cfg.validate()?;
        if policy == MemoryPolicy::Capacity || alternatives.is_empty() || kernels.stream_weights {
            return Ok((
                Self::open_with_kernels(primary, cfg, kernels)?,
                primary.into(),
            ));
        }
        let mut candidates = vec![primary.to_path_buf()];
        for path in alternatives {
            if !candidates.contains(path) {
                candidates.push(path.clone());
            }
        }
        if policy == MemoryPolicy::Performance {
            candidates.sort_by_key(|p| p.metadata().map_or(u64::MAX, |m| m.len()));
        }
        let mut fallback = None;
        for path in candidates {
            let Some(size) = path
                .metadata()
                .ok()
                .filter(|m| m.is_file())
                .map(|m| m.len())
            else {
                continue;
            };
            if !ml2_decoder::Model::can_retain_at_open(
                size,
                cfg.tile_bytes,
                cfg.threads,
                cfg.session_limits(),
                ml2_policy::available_memory(),
            ) {
                continue;
            }
            let mut session = match Self::open_with_kernels(&path, cfg, kernels) {
                Err(Error::Model(_)) if path != primary => continue,
                result => result?,
            };
            let b = session.admission(cfg.context, cfg.context, cfg.batch)?;
            if session.model.weights_resident()
                && b.available
                    .is_some_and(|n| n.saturating_sub(cfg.reserve_bytes) >= b.workspace)
            {
                return Ok((session, path));
            }
            // A failed reservation or a concurrent drop in available memory
            // can invalidate the preflight. Reuse the verified descriptor.
            if path == primary {
                session.trim();
                fallback = Some(session);
            }
        }
        let primary_session = match fallback {
            Some(session) => session,
            None => Self::open_with_kernels(primary, cfg, kernels)?,
        };
        Ok((primary_session, primary.into()))
    }
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn smaller_batches_respect_reserve_and_governor() {
        let admitted = fit(24, 100, Some(230), |n| Ok(10 * n as u64)).unwrap();
        assert_eq!(admitted.batch, 12);
        assert_eq!(admitted.workspace, 120);
        assert_eq!(fit(7, 0, None, |_| Ok(1)).unwrap().batch, 7);
        assert_eq!(fit(7, 100, Some(99), |_| Ok(1)).unwrap().batch, 1);
        assert!(fit(1, 1, Some(20), |_| Ok(u64::MAX)).is_err());
    }
}
