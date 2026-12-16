//! Additional per-request profiling kept separate from the legacy Metrics format.
use ml2_decoder::dispatch::{self, KernelProfile};
use std::time::Duration;

#[derive(Debug, Clone, Copy)]
pub struct BudgetChange {
    pub prompt_offset: usize,
    pub generated: usize,
    pub threads: usize,
    pub batch: usize,
}

#[derive(Default, Debug)]
pub struct RequestProfile {
    pub tokenization: Duration,
    pub admission: Duration,
    /// Includes any full resident reload.
    pub context_setup: Duration,
    pub reload: Duration,
    pub reload_bytes: u64,
    pub admitted_batch: usize,
    pub prefill_batches: Vec<usize>,
    pub budgets: Vec<BudgetChange>,
    pub allowed_cpus: Vec<u32>,
    pub resident_at_start: bool,
    pub resident_at_end: bool,
    pub prefill_compute: Duration,
    pub decode_compute: Duration,
    pub sink: Duration,
    pub prefill_kernels: KernelProfile,
    pub decode_kernels: KernelProfile,
}

impl RequestProfile {
    pub(crate) fn observe_budget(
        &mut self,
        prompt_offset: usize,
        generated: usize,
        threads: usize,
        batch: usize,
    ) {
        if self
            .budgets
            .last()
            .is_none_or(|last| (threads, batch) != (last.threads, last.batch))
        {
            self.budgets.push(BudgetChange {
                prompt_offset,
                generated,
                threads,
                batch,
            });
        }
    }

    /// Scope the calling thread only to model work. Consumer callbacks and
    /// other sessions must never contribute to this request's kernel counts.
    pub(crate) fn measure<T>(&mut self, decode: bool, run: impl FnOnce() -> T) -> T {
        let start = std::time::Instant::now();
        let (value, counts) = dispatch::profile(run);
        if decode {
            self.decode_compute += start.elapsed();
            self.decode_kernels.merge(&counts);
        } else {
            self.prefill_compute += start.elapsed();
            self.prefill_kernels.merge(&counts);
        }
        value
    }
}
