//! A handle owns the verified model and worker pool. KV state belongs to one call.
#![forbid(unsafe_code)]
mod config;
mod control;
pub mod planning;
pub mod profile;
use profile::RequestProfile;
pub mod trace;
pub use planning::MemoryPolicy;
pub mod sampling;
pub mod tuning;
pub use config::Config;
use control::Control;
#[cfg(feature = "ablation")]
pub use ml2_decoder::selected_ablation;
use ml2_decoder::{CpuSelection, Model, RequestVocabulary};
pub use ml2_decoder::{LoadProfile, Phases, Q5Backend, arm_isa, dispatch::KernelProfile};
use std::{
    fmt,
    path::Path,
    sync::atomic::{AtomicBool, Ordering},
    time::{Duration, Instant},
};

#[derive(Debug)]
pub enum Error {
    Invalid(&'static str),
    Model(String),
    Stopped(&'static str),
    Cancelled,
    InvalidLogits,
}
impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            Self::Invalid(s) | Self::Stopped(s) => s,
            Self::Model(s) => s,
            Self::Cancelled => "cancelled",
            Self::InvalidLogits => "invalid model logits",
        })
    }
}
impl std::error::Error for Error {}
impl From<String> for Error {
    fn from(s: String) -> Self {
        Self::Model(s)
    }
}
fn load_error(message: String) -> Error {
    if message == "cancelled" {
        Error::Cancelled
    } else {
        Error::Model(message)
    }
}

#[derive(Clone, Copy)]
pub enum Input<'a> {
    Completion(&'a str),
    Chat(&'a str),
}

#[derive(Debug)]
pub struct Metrics {
    pub prompt_tokens: usize,
    pub generated: usize,
    pub ended: bool,
    pub first_token: Option<Duration>,
    pub elapsed: Duration,
    pub workspace_bytes: u64,
    pub retained_bytes: u64,
    pub weight_bytes_read: u64,
    pub final_threads: usize,
    /// Includes the first output projection.
    pub prefill: Option<Phases>,
    /// All subsequent steps, including a possible EOS prediction.
    pub decode: Option<Phases>,
}

/// Explicit CPU experiments. Worker count remains subject to the governor.
#[derive(Debug, Clone, Copy, Default)]
pub struct Kernels {
    pub split_decode: bool,
    pub multi_token: bool,
    /// Keep only bounded tiles and decoded hot tensors, even on large hosts.
    pub stream_weights: bool,
}

impl Kernels {
    /// Use the measured split/multi path on SM7635. Explicit kernels override it.
    pub fn for_host(threads: usize) -> Self {
        #[cfg(target_arch = "x86_64")]
        if is_x86_feature_detected!("avx2")
            && is_x86_feature_detected!("fma")
            && is_x86_feature_detected!("f16c")
        {
            return Self {
                split_decode: threads > 1,
                multi_token: true,
                stream_weights: false,
            };
        }
        #[cfg(all(target_os = "android", target_arch = "aarch64"))]
        if ml2_hardware::snapdragon::is_sm7635()
            && std::arch::is_aarch64_feature_detected!("dotprod")
        {
            return Self {
                split_decode: threads > 1,
                multi_token: true,
                stream_weights: false,
            };
        }
        let _ = threads;
        Self::default()
    }
}
/// Select accelerator work without transferring the CPU-owned KV cache.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum GpuPhases {
    Prefill,
    Decode,
    #[default]
    Both,
}
impl GpuPhases {
    fn enabled(self, decode: bool) -> bool {
        match self {
            Self::Both => true,
            Self::Prefill => !decode,
            Self::Decode => decode,
        }
    }
}
pub struct Session {
    gpu_phases: GpuPhases,
    model: Model,
    vocab: RequestVocabulary,
    config: Config,
    control: Control,
    tuning: tuning::Cache,
    last_profile: Option<RequestProfile>,
    phase_threads: [usize; 2],
}
impl Session {
    pub fn open(path: impl AsRef<Path>, config: Config) -> Result<Self, Error> {
        Self::open_with_kernels(path, config, Kernels::for_host(config.threads))
    }
    pub fn open_with_kernels(
        path: impl AsRef<Path>,
        config: Config,
        kernels: Kernels,
    ) -> Result<Self, Error> {
        Self::open_cancellable(path, config, kernels, &AtomicBool::new(false))
    }
    /// Cooperative cancellation during initial verification and retention.
    pub fn open_cancellable(
        path: impl AsRef<Path>,
        config: Config,
        kernels: Kernels,
        cancel: &AtomicBool,
    ) -> Result<Self, Error> {
        let base = config.validate()?;
        if cancel.load(Ordering::Relaxed) {
            return Err(Error::Cancelled);
        }
        let mut control = Control::new(base, config.reserve_bytes);
        control.budget()?;
        let mut settings = CpuSelection::automatic().settings();
        settings.threads = config.threads;
        settings.decode_split = kernels.split_decode;
        settings.multi_token_kernel = kernels.multi_token;
        let model = Model::open_for_session_with_limits(
            path.as_ref(),
            config.tile_bytes,
            settings,
            config.session_limits(),
            kernels.stream_weights,
            cancel,
        )
        .map_err(load_error)?;
        let vocab = model.request_vocabulary()?;
        if config.context > model.request_context_limit() {
            return Err(Error::Invalid("context exceeds model limit"));
        }
        Ok(Self {
            model,
            vocab,
            config,
            control,
            tuning: tuning::Cache::default(),
            last_profile: None,
            phase_threads: [config.threads; 2],
            gpu_phases: GpuPhases::Both,
        })
    }
    pub fn load_profile(&self) -> LoadProfile {
        self.model.load_profile()
    }
    /// Per-phase ceilings include the caller. The governor may further
    /// reduce either width at a batch or token boundary.
    pub fn set_phase_threads(&mut self, prefill: usize, decode: usize) -> Result<(), Error> {
        let valid = 1..=self.config.threads;
        if !valid.contains(&prefill) || !valid.contains(&decode) {
            return Err(Error::Invalid(
                "phase thread counts must fit the session thread budget",
            ));
        }
        self.phase_threads = [prefill, decode];
        Ok(())
    }
    /// Profile of the last successful profiled generation, cleared on the next attempt.
    pub fn last_profile(&self) -> Option<&RequestProfile> {
        self.last_profile.as_ref()
    }
    /// Configured decode tiles, GEMM tiles, cache sizing, and detected L1 bytes.
    /// Actual execution additionally depends on CPU instructions and matrix shape.
    pub fn arm_config(&self) -> (bool, bool, bool, Option<usize>) {
        self.model.arm_config()
    }

    pub fn measured_cpu_route(&self) -> bool {
        ml2_hardware::snapdragon::measured_cpu_route()
            && matches!(
                self.model_hash(),
                "2e8040ceae7815abe0dcb3540b9995eaa1fa0d2ca9e797d0a635ae4433c68c2d"
                    | "b1b3de114215d9507409a662a501a631095a479a419584e8a2ded6304b19b4f5"
            )
    }
    pub fn is_smollm2(hash: &str) -> bool {
        Model::is_smollm2_digest(hash)
    }
    pub fn set_gpu_phases(&mut self, phases: GpuPhases) {
        self.gpu_phases = phases;
    }
    pub fn model_hash(&self) -> &str {
        self.model.model_sha256()
    }
    pub fn retained_bytes(&self) -> u64 {
        self.model.retained_bytes()
    }
    /// False after trim, a numerical mismatch or memory-pressure detachment.
    pub fn has_accelerator(&self) -> bool {
        self.model.has_accelerator()
    }

    /// Install a fresh, model-exclusive projection accelerator. A trim detaches it.
    pub fn set_q5_backend(&mut self, backend: Box<dyn Q5Backend>) {
        self.reset_tuning();
        self.model.set_q5_backend(backend);
        self.gpu_phases = GpuPhases::Both;
    }
    pub fn set_repack_budget(&mut self, bytes: usize) {
        self.reset_tuning();
        self.model.set_repack_budget(bytes);
    }
    pub fn repacked_bytes(&self) -> usize {
        self.model.repacked_bytes()
    }
    pub fn set_ggml_repack(&mut self, enabled: bool) -> Result<(), Error> {
        self.reset_tuning();
        self.model.set_ggml_repack(enabled).map_err(Error::Model)
    }
    pub fn enable_profiling(&mut self) {
        self.model.enable_phase_timing();
    }
    pub fn trim(&mut self) {
        self.reset_tuning();
        self.model.set_cache_budget(0);
        // Re-enable the ceiling for the next request, without allocating now.
        self.model
            .set_cache_budget(self.config.tile_bytes.min(1 << 20) as u64);
    }
    /// Format the exact CPU prompt for a graph using this model's vocabulary.
    pub fn prompt_ids(&self, input: Input<'_>, limit: usize) -> Result<Vec<i32>, Error> {
        let cfg = self.config;
        if limit == 0 || limit >= cfg.context {
            return Err(Error::Invalid("invalid output budget"));
        }
        let capacity = cfg.context - limit;
        let ids = match input {
            Input::Completion(text) => self.vocab.tokenize(text, capacity)?,
            Input::Chat(text) if !text.trim().is_empty() && text.len() <= 1 << 20 => {
                self.vocab.chat_tokens(text)?
            }
            _ => return Err(Error::Invalid("expected 1 byte to 1 MiB of chat text")),
        };
        if ids.is_empty() || ids.len() > capacity {
            return Err(Error::Invalid("formatted prompt exceeds budget"));
        }
        ids.into_iter()
            .map(|id| i32::try_from(id).map_err(|_| Error::Invalid("token ID overflow")))
            .collect::<Result<_, _>>()
    }
    pub fn stop_ids(&self) -> Vec<usize> {
        self.vocab.stop_ids()
    }
    /// Automatic beginning-of-sequence marker for this checkpoint, if any.
    pub fn bos_id(&self) -> Option<usize> {
        self.vocab.bos()
    }
    pub fn visible_token(&self, id: usize) -> Option<&[u8]> {
        if self.vocab.is_end(id) {
            None
        } else {
            self.vocab.piece(id)
        }
    }
    /// Apply the same admission and throttle policy while a native child runs.
    pub fn check_native_budget(&mut self) -> Result<(), Error> {
        let budget = self.control.budget()?;
        if budget.threads < self.config.threads || budget.batch < 1 {
            return Err(Error::Stopped("native execution budget reduced"));
        }
        Ok(())
    }
    pub fn disable_profiling(&mut self) {
        self.last_profile = None;
        self.model.disable_phase_timing();
    }

    /// Token pieces can split UTF-8 characters. Return false to cancel.
    pub fn generate(
        &mut self,
        input: Input<'_>,
        limit: usize,
        cancel: &AtomicBool,
        mut sink: impl FnMut(&[u8]) -> bool,
    ) -> Result<Metrics, Error> {
        self.generate_ids(input, limit, cancel, |_, piece| sink(piece))
    }

    pub fn generate_ids(
        &mut self,
        input: Input<'_>,
        limit: usize,
        cancel: &AtomicBool,
        sink: impl FnMut(usize, &[u8]) -> bool,
    ) -> Result<Metrics, Error> {
        self.decode::<false>(input, limit, cancel, sink)
    }

    /// Benchmark only. Keep doing actual greedy inference, excluding stop IDs.
    /// This is a fixed-workload stress measurement and cannot measure quality.
    #[cfg(feature = "ablation")]
    pub fn stress(
        &mut self,
        input: Input<'_>,
        limit: usize,
        cancel: &AtomicBool,
        mut sink: impl FnMut(&[u8]) -> bool,
    ) -> Result<Metrics, Error> {
        self.decode::<true>(input, limit, cancel, |_, piece| sink(piece))
    }

    fn decode<const FIXED: bool>(
        &mut self,
        input: Input<'_>,
        limit: usize,
        cancel: &AtomicBool,
        mut sink: impl FnMut(usize, &[u8]) -> bool,
    ) -> Result<Metrics, Error> {
        self.last_profile = None;
        let mut profile = self
            .model
            .phase_timing_enabled()
            .then(RequestProfile::default);
        let start = Instant::now();
        let check = || {
            if cancel.load(Ordering::Relaxed) {
                Err(Error::Cancelled)
            } else {
                Ok(())
            }
        };
        check()?;
        let cfg = self.config;
        let ids = self.prompt_ids(input, limit)?;
        let admission_start = profile.as_mut().map(|p| {
            p.tokenization = start.elapsed();
            p.resident_at_start = self.model.weights_resident();
            Instant::now()
        });
        // Charge only the positions reachable by this request.
        let positions = ids.len() + limit;
        let mut budget = self.control.budget()?;
        budget.threads = budget.threads.min(self.phase_threads[0]);
        let admitted = self.admission(positions, ids.len(), budget.batch)?;
        let batch = admitted.batch;
        if self.control.progress {
            self.control.report(start.elapsed(), 0, 0, budget);
        }
        let workspace_bytes = admitted.workspace;
        if self.tuning.has_imported_profile()
            && (!self.control.unrestricted() || self.phase_threads != [cfg.threads; 2])
        {
            self.reset_tuning();
        }
        if let Some(settings) = self.tuning.lookup(ids.len(), batch, budget.threads, limit)
            && settings != self.model.cpu_selection().settings()
        {
            self.model.set_cpu(settings);
        }
        if let (Some(p), Some(begin)) = (&mut profile, admission_start) {
            p.admission = begin.elapsed();
            p.admitted_batch = batch;
            p.allowed_cpus = ml2_hardware::affinity::eligible_cpus();
            p.observe_budget(0, 0, budget.threads, budget.batch);
            eprintln!(
                "admitted_batch={batch} governor_batch={} workspace_bytes={workspace_bytes}",
                budget.batch
            );
        }
        let setup = profile.as_ref().map(|_| Instant::now());
        let mut ctx = self
            .model
            .open_request_cancellable(positions, batch, budget.threads, cfg.reserve_bytes, cancel)
            .map_err(load_error)?;
        if let (Some(p), Some(begin)) = (&mut profile, setup) {
            p.context_setup = begin.elapsed();
            p.reload_bytes = ctx.reload_bytes();
            p.reload = ctx.reload_time();
        }
        let target_ns = std::env::var("ML2_HINT_MS")
            .ok()
            .and_then(|s| s.parse::<i64>().ok())
            .filter(|n| (1..=1000).contains(n))
            .map(|ms| ms * 1_000_000);
        let mut hint = None;
        let mut tried_hint = false;
        let mut pending = None;
        let mut offset = 0;
        let mut generated = 0;
        let mut first_token = None;
        let mut ended = false;
        let mut prefill = None;
        while generated < limit {
            check()?;
            let mut next = match self.control.budget() {
                Ok(b) => b,
                Err(e) => {
                    ctx.release_reclaimable_weights();
                    return Err(e);
                }
            };
            next.threads = next
                .threads
                .min(self.phase_threads[usize::from(pending.is_some())]);
            if next.threads != budget.threads {
                hint = None;
                tried_hint = false;
                ctx.set_threads(next.threads);
            }
            budget = next;
            if self.control.progress {
                self.control
                    .report(start.elapsed(), offset, generated, budget);
            }
            if let Some(p) = &mut profile {
                p.observe_budget(offset, generated, budget.threads, budget.batch);
            }
            ctx.enable_accelerator(
                budget.threads == cfg.threads
                    && budget.batch == cfg.batch
                    && self.gpu_phases.enabled(pending.is_some()),
            );
            // Refresh the budget after any backpressure from a token consumer.
            let decode_start = if pending.is_some() && target_ns.is_some() {
                if !tried_hint {
                    let workers = ctx.worker_ids();
                    if workers.len() + 1 == budget.threads {
                        hint = target_ns.and_then(|target| {
                            ml2_hardware::hints::Session::start(&workers, target)
                        });
                        tried_hint = true;
                    }
                }
                hint.as_ref().map(|_| Instant::now())
            } else {
                None
            };
            let token = pending.take();
            let end = (offset + budget.batch.min(batch)).min(ids.len());
            let mut step = || -> Result<Option<usize>, Error> {
                if let Some(id) = token {
                    ctx.evaluate(&[id])?;
                } else if end < ids.len() {
                    ctx.append_prefix(&ids[offset..end])?;
                    return Ok(None);
                } else {
                    ctx.evaluate(&ids[offset..end])?;
                }
                let id = if FIXED {
                    sampling::greedy_unmasked(ctx.logits()?, |id| !self.vocab.is_end(id))?
                } else {
                    ctx.greedy_token()
                        .map_err(|message| match message.as_str() {
                            "invalid logits" => Error::InvalidLogits,
                            _ => Error::Model(message),
                        })?
                };
                Ok(Some(id))
            };
            let prediction = if let Some(p) = &mut profile {
                if token.is_none() {
                    p.prefill_batches.push(end - offset);
                }
                p.measure(token.is_some(), step)?
            } else {
                step()?
            };
            offset = end;
            let Some(id) = prediction else { continue };
            if let (Some(start), Some(active)) = (decode_start, hint.as_mut())
                && !active.report(start.elapsed())
            {
                hint = None;
            }
            if generated == 0 {
                prefill = ctx.take_profile();
                if let Some(p) = &mut profile {
                    p.prefill_kernels.merge(&ctx.take_dispatch());
                }
            }
            check()?;
            if self.vocab.is_end(id) {
                ended = true;
                break;
            }
            let piece = self
                .vocab
                .piece(id)
                .ok_or(Error::Invalid("missing token piece"))?;
            first_token.get_or_insert_with(|| start.elapsed());
            let delivery = profile.as_ref().map(|_| Instant::now());
            if !sink(id, piece) {
                return Err(Error::Cancelled);
            }
            if let (Some(p), Some(begin)) = (&mut profile, delivery) {
                p.sink += begin.elapsed();
            }
            generated += 1;
            if generated < limit {
                pending = Some(i32::try_from(id).map_err(|_| Error::Invalid("token ID overflow"))?);
            }
        }
        let weight_bytes_read = ctx.weight_bytes_read();
        let decode = ctx.take_profile();
        if let Some(p) = &mut profile {
            p.decode_kernels.merge(&ctx.take_dispatch());
        }
        drop(ctx);
        if let Some(p) = &mut profile {
            p.resident_at_end = self.model.weights_resident();
        }
        self.last_profile = profile;
        Ok(Metrics {
            prompt_tokens: ids.len(),
            generated,
            prefill,
            decode,
            ended,
            first_token,
            elapsed: start.elapsed(),
            workspace_bytes,
            retained_bytes: self.model.retained_bytes(),
            weight_bytes_read,
            final_threads: budget.threads,
        })
    }
}

#[cfg(feature = "async-stream")]
pub mod streaming;
