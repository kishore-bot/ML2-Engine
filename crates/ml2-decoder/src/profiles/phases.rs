//! Optional wall-clock breakdown of prompt prefill. Disabled by default: each
//! site then costs one branch and reads no clock. It never changes arithmetic.
//! All clocks run on the calling thread, so row workers are not counted twice.
use ml_tensor::gguf::Kind;
use std::time::{Duration, Instant};

pub(super) fn kind_index(kind: Kind) -> usize {
    match kind {
        Kind::F32 => 0,
        Kind::F16 => 1,
        Kind::Q4_0 => 2,
        Kind::Q5_0 => 3,
        Kind::Q8_0 => 4,
        Kind::Q4K => 5,
        Kind::Q5K => 6,
        Kind::Q6K => 7,
        Kind::IQ4XS => 8,
        Kind::IQ4NL => 9,
        Kind::Q4_1 => 10,
        Kind::Q5_1 => 11,
        Kind::Q2K => 12,
        Kind::Q3K => 13,
        Kind::BF16 => 14,
    }
}

/// Caller wall times nested in the phase totals. Join includes work still
/// running on peers. Neither it nor dispatch measures pure scheduler cost.
#[derive(Clone, Copy, Debug, Default)]
pub struct WorkerTimes {
    pub jobs: usize,
    pub static_jobs: usize,
    pub capacity: usize,
    pub placement: &'static str,
    pub placement_fallback: Option<&'static str>,
    pub schedule: &'static str,
    pub width_changes: usize,
    pub transition: Duration,
    pub rebuilds: usize,
    pub rebuild_time: Duration,
    pub wakeups: usize,
    pub entries: usize,
    pub entry_wait_max: Duration,
    pub peer_work_min: Duration,
    pub peer_work_max: Duration,
    pub chunks: usize,
    pub dispatch: Duration,
    pub caller: Duration,
    pub join: Duration,
    /// Successful work claims, which can each include several chunks.
    pub caller_claims: usize,
    pub worker_claims: usize,
    /// Sum across participating peers. This overlaps the caller wall time.
    pub worker_time: Duration,
    /// Slots that claimed work, excluding the caller. Resizes may reuse slots.
    pub active_mask: u64,
}

/// Totals for prefill or decode since the last snapshot.
#[derive(Clone, Copy, Debug, Default)]
pub struct Phases {
    pub math: super::math::MathProfile,
    pub workers: WorkerTimes,
    pub pool_threads: usize,
    pub pinned_workers: usize,
    /// Percent of the rows that the GPU takes in the layers and in the first
    /// pass over the output matrix, and the time per token against the CPU
    /// alone in the last comparison.
    pub gpu_percent: [usize; 2],
    pub gpu_ratio: [Option<f32>; 2],
    /// Panel lookup and first-use conversion, included in projection.
    pub repack: Duration,
    pub panel_calls: usize,
    pub shared_qkv_calls: usize,
    /// Shared QKV calls published as a single CPU worker job.
    pub fused_qkv_calls: usize,
    pub fused_cpu_calls: usize,
    /// Retained in profiling output for the CPU qualification checks.
    pub accelerator_calls: usize,
    pub accelerator_failures: usize,
    pub accelerator_time: Duration,
    pub projection_bytes: u64,
    /// Matrix projections, split into read wait, activation packing and kernels.
    pub projection: Duration,
    /// Time blocked on the weight reader inside projections.
    pub projection_wait: Duration,
    /// Time blocked on the weight reader anywhere, including small tensors.
    pub read_wait: Duration,
    /// Quantizing activations before the kernels run.
    pub pack: Duration,
    /// Mixed-format QKV jobs excluding packing, counted outside `kernel`.
    pub mixed_qkv_kernel: Duration,
    /// Single-format projection time without wait and packing. Includes
    /// worker wake and join, and the SwiGLU gate applied with ffn_up.
    pub kernel: [Duration; 15],
    /// The part of `projection` spent on the final output head.
    pub head: Duration,
    /// Grouped attention over the KV pages.
    pub attention: Duration,
    /// Rotary embedding, FP16 rounding and KV append.
    pub kv: Duration,
    /// One logical visit per KV head and page actually scanned by a query block.
    pub kv_page_visits: u64,
    pub packed_page_visits: u64,
    /// Sum over workers. Only tiled page expansion is timed separately.
    pub tiled_unpack: Duration,
    /// Source bytes explicitly copied into activation staging (embedding rows).
    pub activation_copy_bytes: u64,
    /// Pre-existing and new residual row slots in BatchWorkspace::prepare.
    pub scratch_reused_rows: u64,
    pub scratch_new_rows: u64,
    /// Calls by the number of threads available to them, calling thread
    /// included. The last slot counts four or more.
    pub projection_calls: [usize; 5],
    pub attention_calls: [usize; 5],
    /// FNV-1a over the bits of every head score, to compare batch sizes.
    pub logits_hash: u64,
}

#[derive(Default)]
pub(super) struct Timer {
    pub enabled: bool,
    pub phases: Phases,
}

impl Timer {
    pub fn start(&self) -> Option<Instant> {
        self.enabled.then(Instant::now)
    }

    pub fn threads(calls: &mut [usize; 5], threads: usize) {
        calls[threads.min(4)] += 1;
    }
}

pub(super) fn since(start: Option<Instant>) -> Duration {
    start.map_or(Duration::ZERO, |s| s.elapsed())
}
