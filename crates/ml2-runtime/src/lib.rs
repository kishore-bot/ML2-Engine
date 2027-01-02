//! A handle owns the verified model and worker pool. KV state belongs to one call.
#![forbid(unsafe_code)]
mod config;
mod control;
pub mod planning;
pub mod profile;
use profile::RequestProfile;
pub mod grammar;
pub mod radix;
pub mod sampling;
pub mod speculate;
pub mod stop;
pub mod trace;
pub mod tuning;
pub use config::Config;
use control::Control;
pub use grammar::{Grammar, GrammarState};
#[cfg(feature = "ablation")]
pub use ml2_decoder::selected_ablation;
use ml2_decoder::{CpuSelection, Model, PREFIX_PAGE, RequestVocabulary, SavedPrefix};
pub use ml2_decoder::{LoadProfile, Phases, arm_isa, dispatch::KernelProfile};
pub use planning::MemoryPolicy;
pub use sampling::{Rng, SamplingParams};
pub use stop::{StopMatcher, StopOutput};

/// Number of independent in-memory prompt-prefix slots held by a `Session`.
pub const MAX_PREFIX_SLOTS: usize = 4;

/// Per-request controls for sampling, grammar, log-probabilities, stop strings,
/// special-token parsing, and prefix slot selection.
#[derive(Clone, Debug)]
pub struct RequestOptions {
    /// Parse control-token spellings (e.g. `<|im_start|>`, `<|im_end|>`) in raw completion prompts.
    pub parse_special: bool,
    /// Prepend the model's BOS token (when present) to raw completion prompts.
    pub add_bos: bool,
    /// Stop generation when any of these byte strings appears in visible output.
    pub stop_strings: Vec<String>,
    /// Optional GBNF grammar constraining generated tokens.
    pub grammar: Option<Grammar>,
    /// Sampling parameters (`temperature == 0.0` is exact greedy).
    pub sampling: SamplingParams,
    /// Compute per-token log-probability from raw unmasked logits.
    pub logprobs: bool,
    /// In-memory prefix cache slot (`0..MAX_PREFIX_SLOTS`).
    pub prefix_slot: usize,
    /// Disable prompt-lookup speculative decoding for this request.
    pub no_spec: bool,
}

impl Default for RequestOptions {
    fn default() -> Self {
        Self {
            parse_special: true,
            add_bos: true,
            stop_strings: Vec::new(),
            grammar: None,
            sampling: SamplingParams::default(),
            logprobs: false,
            prefix_slot: 0,
            no_spec: false,
        }
    }
}

/// ID of an event that carries only text held back for a stop string.
pub const NO_TOKEN: usize = usize::MAX;

/// Token event emitted by `generate_with` and `generate_tokens_with`. Each
/// generated token has one, also if it adds no text yet.
#[derive(Clone, Copy, Debug)]
pub struct TokenEvent<'a> {
    pub id: usize,
    pub piece: &'a [u8],
    pub logprob: Option<f32>,
}
use std::{
    fmt,
    path::{Path, PathBuf},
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
    /// Use every thread for decode and the multi-token kernels where the CPU
    /// has them. Measured on SM7635. Explicit kernels override it.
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
        if std::arch::is_aarch64_feature_detected!("dotprod") {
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
/// Result of `Session::prepare_prefix`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PreparedPrefix {
    /// Leading prompt tokens that later requests can skip.
    pub tokens: usize,
    /// Whether the file already held them.
    pub loaded: bool,
    /// Whether this call wrote the file.
    pub stored: bool,
}

pub struct Session {
    model: Model,
    vocab: RequestVocabulary,
    config: Config,
    control: Control,
    tuning: tuning::Cache,
    last_profile: Option<RequestProfile>,
    phase_threads: [usize; 2],
    /// Opt-in: keep the last successful request's prompt state per slot.
    prefix_reuse: bool,
    prefixes: [Option<SavedPrefix>; MAX_PREFIX_SLOTS],
    active_slot: usize,
    reused_tokens: usize,
    last_stop_string: Option<usize>,
    conversation: Option<Conversation>,
    /// Prefix reuse setting before the conversation began.
    reuse_before_conversation: bool,
    /// Optional persistent content-addressed radix prefix cache and its directory.
    radix: Option<(radix::RadixCache, PathBuf)>,
    /// Lossless 2-branch draft-tree fork hits recorded by the last `decode` call.
    last_tree_forks: usize,
}

/// Transcript of a multi-turn chat, as token IDs. Only completed turns are in it.
#[derive(Default)]
struct Conversation {
    ids: Vec<i32>,
    turns: usize,
    /// The transcript before the last turn.
    before: Option<Vec<i32>>,
}

/// Give back the saved states no running request uses, before `weights` gives
/// back matrices that every token reads. True if anything was freed.
fn free_idle(
    prefixes: &mut [Option<SavedPrefix>],
    missing: u64,
    weights: impl FnOnce(u64) -> bool,
) -> bool {
    let freed: u64 = prefixes
        .iter_mut()
        .filter_map(Option::take)
        .map(|p| p.bytes() as u64)
        .sum();
    (freed < missing && weights(missing - freed)) || freed > 0
}

/// What `decode` evaluates: text formatted by the runtime, or prepared IDs.
enum Prompt<'a> {
    Input(Input<'a>),
    Ids(Vec<i32>),
}
/// Default persistent radix cache budget when `ML2_RADIX_MIB` is unset.
const DEFAULT_RADIX_MIB: usize = 256;

/// Decode-phase width from `ML2_DECODE_THREADS`. Zero, unparsable or above
/// the session budget leaves the full width.
fn decode_threads(value: Option<&str>, threads: usize) -> usize {
    value
        .and_then(|v| v.trim().parse::<usize>().ok())
        .filter(|n| (1..=threads).contains(n))
        .unwrap_or(threads)
}

/// Persistent radix cache byte budget from `ML2_RADIX_MIB`. Zero or unparsable
/// falls back to `DEFAULT_RADIX_MIB` MiB.
fn parse_radix_bytes(value: Option<&str>) -> usize {
    value
        .and_then(|v| v.trim().parse::<usize>().ok())
        .filter(|&n| n > 0)
        .unwrap_or(DEFAULT_RADIX_MIB)
        .saturating_mul(1024 * 1024)
}

/// Whether `ML2_SPEC_TREE=1` enables lossless 2-branch `DraftTree` drafting.
fn parse_spec_tree(value: Option<&str>) -> bool {
    value.is_some_and(|v| v.trim() == "1")
}

/// Decode a 64-character hex SHA-256 string into raw bytes, falling back to
/// hashing the string itself if it is not valid 32-byte hex.
fn model_sha256_bytes(hex: &str) -> [u8; 32] {
    let bytes = hex.as_bytes();
    if bytes.len() == 64 {
        let mut out = [0u8; 32];
        let nibble = |b: u8| match b {
            b'0'..=b'9' => Some(b - b'0'),
            b'a'..=b'f' => Some(b - b'a' + 10),
            b'A'..=b'F' => Some(b - b'A' + 10),
            _ => None,
        };
        let mut ok = true;
        for (i, slot) in out.iter_mut().enumerate() {
            match (nibble(bytes[i * 2]), nibble(bytes[i * 2 + 1])) {
                (Some(hi), Some(lo)) => *slot = (hi << 4) | lo,
                _ => {
                    ok = false;
                    break;
                }
            }
        }
        if ok {
            return out;
        }
    }
    radix::sha256(bytes)
}

/// Open an existing verified radix cache from `dir`, or initialize a fresh one
/// when `index.ml2radx` does not yet exist. Corruption, wrong model hash, or
/// mismatched `page_tokens` are surfaced as errors.
fn open_radix_cache(
    dir: &Path,
    model_sha256: [u8; 32],
    page_tokens: usize,
    max_bytes: usize,
) -> Result<radix::RadixCache, Error> {
    if radix::RadixCache::has_index(dir) {
        let mut cache =
            radix::RadixCache::load_from_dir(dir, model_sha256).map_err(Error::Model)?;
        if cache.page_tokens() != page_tokens {
            return Err(Error::Model(format!(
                "radix cache page_tokens mismatch: expected {page_tokens}, got {}",
                cache.page_tokens()
            )));
        }
        if cache.max_bytes() != max_bytes {
            cache.set_max_bytes(max_bytes);
        }
        Ok(cache)
    } else {
        radix::RadixCache::new(model_sha256, page_tokens, max_bytes).map_err(Error::Model)
    }
}

/// Resolve one strictly linear causal verify pass against a `DraftTree`.
///
/// Because `RequestContext::verify` uses a causal mask (without modifying
/// `ml2-decoder` attention masks), we verify `tree.primary` linearly and call
/// `speculate::accepted_tree(tree, verified, None)` so output stays 100%
/// lossless against exact greedy argmax. When the primary draft misses exactly
/// at `tree.fork_at` and the model's greedy argmax equals `tree.alt`, we report
/// a fork hit and return `tree.alt_continuation` to pre-seed the next step's
/// verify pass without spending an extra lookup/watch step.
fn resolve_tree_step(
    tree: &speculate::DraftTree,
    verified: &[usize],
) -> (usize, Option<Vec<i32>>, bool) {
    let (_took_alt, m) = speculate::accepted_tree(tree, verified, None);
    let hit_fork = tree.fork_at < tree.primary.len()
        && m == tree.fork_at
        && tree
            .alt
            .is_some_and(|alt_tok| usize::try_from(alt_tok).ok() == verified.get(m).copied());
    let next_alt =
        (hit_fork && !tree.alt_continuation.is_empty()).then(|| tree.alt_continuation.clone());
    (m, next_alt, hit_fork)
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
        let vocab = model.request_vocabulary_or_completion()?;
        if config.context > model.request_context_limit() {
            return Err(Error::Invalid("context exceeds model limit"));
        }
        let mut session = Self {
            model,
            vocab,
            config,
            control,
            tuning: tuning::Cache::default(),
            last_profile: None,
            phase_threads: [
                config.threads,
                decode_threads(
                    std::env::var("ML2_DECODE_THREADS").ok().as_deref(),
                    config.threads,
                ),
            ],
            prefix_reuse: false,
            prefixes: Default::default(),
            active_slot: 0,
            reused_tokens: 0,
            last_stop_string: None,
            conversation: None,
            reuse_before_conversation: false,
            radix: None,
            last_tree_forks: 0,
        };
        if let Some(dir) = std::env::var_os("ML2_RADIX_DIR").filter(|d| !d.is_empty()) {
            let max_bytes = parse_radix_bytes(std::env::var("ML2_RADIX_MIB").ok().as_deref());
            session.enable_radix_cache(Path::new(&dir), max_bytes)?;
        }
        Ok(session)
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
    pub fn model_hash(&self) -> &str {
        self.model.model_sha256()
    }
    /// Let a later request skip the leading tokens it shares with the last
    /// successful one: any token for attention-only models, and whole
    /// `PREFIX_PAGE` pages for models with convolution layers. Off by default.
    /// While on, KV is admitted for the full context when the batch and memory
    /// allow it, and the state
    /// stays allocated between requests. A request that fails or is cancelled
    /// after validating its prompt leaves nothing behind. Only `generate`
    /// reuses or keeps state; `generate_ids` and calibration release it.
    pub fn set_prefix_reuse(&mut self, enabled: bool) {
        self.prefix_reuse = enabled;
        if !enabled {
            self.clear_all_prefixes();
        }
    }
    /// Select the default in-memory prefix slot (`0..MAX_PREFIX_SLOTS`).
    pub fn select_prefix_slot(&mut self, slot: usize) -> Result<(), Error> {
        if slot >= MAX_PREFIX_SLOTS {
            return Err(Error::Invalid("prefix slot out of range"));
        }
        self.active_slot = slot;
        Ok(())
    }
    /// Active default in-memory prefix slot.
    pub fn prefix_slot(&self) -> usize {
        self.active_slot
    }
    /// Discard saved state in one prefix slot.
    pub fn clear_prefix_slot(&mut self, slot: usize) -> Result<(), Error> {
        if slot >= MAX_PREFIX_SLOTS {
            return Err(Error::Invalid("prefix slot out of range"));
        }
        self.prefixes[slot] = None;
        Ok(())
    }
    fn clear_all_prefixes(&mut self) {
        for slot in &mut self.prefixes {
            *slot = None;
        }
    }
    /// Enable the opt-in persistent content-addressed `RadixCache` bound to
    /// this session's model identity and `PREFIX_PAGE`.
    ///
    /// Loads an existing verified index from `dir` when present, or starts a
    /// fresh cache when `index.ml2radx` does not yet exist. Corrupt indexes,
    /// wrong-model indexes, and mismatched `page_tokens` return an error.
    pub fn enable_radix_cache(
        &mut self,
        dir: &Path,
        max_bytes: usize,
    ) -> Result<radix::CacheStats, Error> {
        let model_sha = model_sha256_bytes(self.model_hash());
        let cache = open_radix_cache(dir, model_sha, PREFIX_PAGE, max_bytes)?;
        let stats = cache.stats();
        self.radix = Some((cache, dir.to_path_buf()));
        Ok(stats)
    }
    /// Disable and drop the in-memory `RadixCache` without deleting files on disk.
    pub fn disable_radix_cache(&mut self) {
        self.radix = None;
    }
    /// Persist the active `RadixCache` to its configured directory. Returns
    /// `Ok(None)` when the radix cache is disabled.
    pub fn save_radix_cache(&self) -> Result<Option<radix::SaveStats>, Error> {
        let Some((cache, dir)) = self.radix.as_ref() else {
            return Ok(None);
        };
        cache.save_to_dir(dir).map(Some).map_err(Error::Model)
    }
    /// Occupancy and deduplication statistics for the active `RadixCache`, or
    /// `None` when disabled.
    pub fn radix_stats(&self) -> Option<radix::CacheStats> {
        self.radix.as_ref().map(|(cache, _)| cache.stats())
    }
    /// Insert tokenized prefix pages into the active `RadixCache`.
    pub fn radix_insert_prefix(
        &mut self,
        tokens: &[u32],
        pages: Vec<Vec<u8>>,
    ) -> Result<radix::InsertStats, Error> {
        let (cache, _) = self
            .radix
            .as_mut()
            .ok_or(Error::Invalid("radix cache is not enabled"))?;
        cache.insert(tokens, pages).map_err(Error::Model)
    }
    /// Look up the longest matching cached prefix for `tokens`, or `None` when
    /// the radix cache is disabled.
    pub fn radix_lookup_prefix(&mut self, tokens: &[u32]) -> Option<radix::PrefixMatch> {
        let (cache, _) = self.radix.as_mut()?;
        Some(cache.longest_prefix(tokens))
    }
    /// Number of lossless 2-branch `DraftTree` fork hits (where `primary`
    /// missed at `fork_at` and the exact greedy argmax matched `alt`) recorded
    /// during the last successful request when `ML2_SPEC_TREE=1`.
    pub fn last_tree_forks(&self) -> usize {
        self.last_tree_forks
    }
    /// Whether this checkpoint has a verified chat instruction template.
    pub fn has_chat_template(&self) -> bool {
        self.model.has_chat_template()
    }
    /// Whether layer weights were repacked in place (zero extra RAM).
    pub fn in_place_repacked(&self) -> bool {
        self.model.in_place_repacked()
    }
    /// Bytes of layer weights repacked in place.
    pub fn in_place_repacked_bytes(&self) -> usize {
        self.model.in_place_repacked_bytes()
    }
    /// Index of the stop string matched by the last request, if any.
    pub fn last_stop_string(&self) -> Option<usize> {
        self.last_stop_string
    }
    /// Light trim: release head screen, auxiliary caches, and saved prefixes
    /// while keeping resident layer weights in RAM to avoid slow reloads.
    pub fn trim_light(&mut self) {
        self.reset_tuning();
        self.clear_all_prefixes();
        self.model.trim_light();
    }
    /// Make the shared start of later prompts ready, such as a system prompt.
    /// `input` is that text in the form later prompts have. Its leading
    /// `PREFIX_PAGE` multiples come from the file at `path` if it holds them
    /// for this model and these settings. Otherwise they are evaluated now and
    /// stored there.
    /// Needs `set_prefix_reuse`. A failed write is reported, and the state is
    /// still ready. The file holds the tokens of `input`, so pass only text
    /// that may stay on the device.
    pub fn prepare_prefix(
        &mut self,
        input: Input<'_>,
        path: &Path,
        cancel: &AtomicBool,
    ) -> Result<PreparedPrefix, Error> {
        self.prepare_prefix_in_slot(self.active_slot, input, path, cancel)
    }
    /// Like `prepare_prefix`, storing the resulting state into `slot`.
    pub fn prepare_prefix_in_slot(
        &mut self,
        slot: usize,
        input: Input<'_>,
        path: &Path,
        cancel: &AtomicBool,
    ) -> Result<PreparedPrefix, Error> {
        if !self.prefix_reuse {
            return Err(Error::Invalid("prompt reuse is off"));
        }
        if slot >= MAX_PREFIX_SLOTS {
            return Err(Error::Invalid("prefix slot out of range"));
        }
        let ids = self.prompt_ids(input, 1)?;
        let (context, batch) = (self.config.context, self.config.batch);
        let tokens = (ids.len() - 1) / PREFIX_PAGE * PREFIX_PAGE;
        let mut out = PreparedPrefix {
            tokens,
            loaded: false,
            stored: false,
        };
        if tokens == 0 {
            return Ok(out);
        }
        self.prefixes[slot] = None;
        if let Some(saved) = self.model.load_prefix(path, &ids[..tokens], context, batch) {
            self.prefixes[slot] = Some(saved);
            out.loaded = true;
            return Ok(out);
        }
        let opts = RequestOptions {
            prefix_slot: slot,
            ..RequestOptions::default()
        };
        self.generate_with(input, 1, &opts, cancel, |_| true)?;
        // Heat or short memory can shorten the batches. That state serves this
        // session at most, so it is not kept for the next one.
        let saved = self.prefixes[slot].as_ref();
        match saved.filter(|s| s.reusable(&ids, context) >= tokens) {
            Some(saved) => match saved.store(&self.model, path, tokens) {
                Ok(()) => out.stored = true,
                Err(e) => eprintln!("ml2: {e}"),
            },
            None => out.tokens = 0,
        }
        Ok(out)
    }
    /// Prompt tokens the last request took from the one before it.
    pub fn reused_tokens(&self) -> usize {
        self.reused_tokens
    }
    pub fn retained_bytes(&self) -> u64 {
        let prefix_bytes: u64 = self
            .prefixes
            .iter()
            .filter_map(Option::as_ref)
            .map(|p| p.bytes() as u64)
            .sum();
        self.model.retained_bytes() + prefix_bytes
    }
    pub fn set_repack_budget(&mut self, bytes: usize) {
        self.reset_tuning();
        self.clear_all_prefixes();
        self.model.set_repack_budget(bytes);
    }
    pub fn repacked_bytes(&self) -> usize {
        self.model.repacked_bytes()
    }
    pub fn set_ggml_repack(&mut self, enabled: bool) -> Result<(), Error> {
        self.reset_tuning();
        self.clear_all_prefixes();
        self.model.set_ggml_repack(enabled).map_err(Error::Model)
    }
    pub fn enable_profiling(&mut self) {
        self.model.enable_phase_timing();
    }
    pub fn trim(&mut self) {
        self.reset_tuning();
        self.clear_all_prefixes();
        self.model.set_cache_budget(0);
        // Re-enable the ceiling for the next request, without allocating now.
        self.model
            .set_cache_budget(self.config.tile_bytes.min(1 << 20) as u64);
    }
    /// Format the exact CPU prompt for a graph using this model's vocabulary.
    pub fn prompt_ids(&self, input: Input<'_>, limit: usize) -> Result<Vec<i32>, Error> {
        self.prompt_ids_with(input, limit, true, true)
    }
    fn prompt_ids_with(
        &self,
        input: Input<'_>,
        limit: usize,
        parse_special: bool,
        add_bos: bool,
    ) -> Result<Vec<i32>, Error> {
        let cfg = self.config;
        if limit == 0 || limit >= cfg.context {
            return Err(Error::Invalid("invalid output budget"));
        }
        let capacity = cfg.context - limit;
        let ids = match input {
            Input::Completion(text) => {
                self.vocab
                    .tokenize_with(text, capacity, parse_special, add_bos)?
            }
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
    /// Check prepared IDs against the output budget and the context.
    fn checked_ids(&self, ids: Vec<i32>, limit: usize) -> Result<Vec<i32>, Error> {
        let cfg = self.config;
        if limit == 0 || limit >= cfg.context {
            return Err(Error::Invalid("invalid output budget"));
        }
        if ids.is_empty() || ids.len() > cfg.context - limit {
            return Err(Error::Invalid("formatted prompt exceeds budget"));
        }
        Ok(ids)
    }

    /// Start a multi-turn chat with an empty transcript. Starting again
    /// discards the transcript. While a conversation is open, prefix reuse is
    /// on, so each turn resumes from the one before. `end_conversation` turns
    /// it back off if it was off before.
    pub fn begin_conversation(&mut self) {
        if self.conversation.is_none() {
            self.reuse_before_conversation = self.prefix_reuse;
        }
        self.prefix_reuse = true;
        self.prefixes[self.active_slot] = None;
        self.conversation = Some(Conversation::default());
    }

    /// Discard the transcript and its saved state.
    pub fn end_conversation(&mut self) {
        if self.conversation.take().is_some() {
            self.prefixes[self.active_slot] = None;
            self.set_prefix_reuse(self.reuse_before_conversation);
        }
    }

    /// Whether a conversation is open.
    pub fn in_conversation(&self) -> bool {
        self.conversation.is_some()
    }

    /// Completed turns in the open conversation.
    pub fn conversation_turns(&self) -> usize {
        self.conversation.as_ref().map_or(0, |c| c.turns)
    }

    /// Tokens in the transcript of the open conversation.
    pub fn conversation_tokens(&self) -> usize {
        self.conversation.as_ref().map_or(0, |c| c.ids.len())
    }

    /// The exact prompt IDs the next turn with `user` evaluates: the whole
    /// transcript so far, then this message and the generation prompt.
    pub fn conversation_prompt(&self, user: &str) -> Result<Vec<i32>, Error> {
        let conv = self
            .conversation
            .as_ref()
            .ok_or(Error::Invalid("no conversation is open"))?;
        if user.trim().is_empty() || user.len() > 1 << 20 {
            return Err(Error::Invalid("expected 1 byte to 1 MiB of chat text"));
        }
        let mut ids = conv.ids.clone();
        for id in self.vocab.turn_tokens(user, conv.turns == 0)? {
            ids.push(i32::try_from(id).map_err(|_| Error::Invalid("token ID overflow"))?);
        }
        Ok(ids)
    }

    /// Send one user message in the open conversation and stream the reply.
    /// The reply joins the transcript only when the turn finishes. A cancelled
    /// or failed turn leaves the transcript as it was, so the same message can
    /// be sent again. A finished turn is closed with the end marker even when
    /// the reply hit `limit` or stopped on another stop token. Fails without
    /// changing anything when the transcript plus this turn and `limit` would
    /// not fit the context. Reply tokens are kept as generated, never
    /// re-tokenized.
    pub fn chat_turn(
        &mut self,
        user: &str,
        limit: usize,
        cancel: &AtomicBool,
        mut sink: impl FnMut(&[u8]) -> bool,
    ) -> Result<Metrics, Error> {
        let ids = self.conversation_prompt(user)?;
        if ids.len().saturating_add(limit) > self.config.context {
            return Err(Error::Invalid("conversation is full; start a new one"));
        }
        let mut reply = Vec::new();
        let opts = RequestOptions {
            prefix_slot: self.active_slot,
            ..RequestOptions::default()
        };
        let metrics =
            self.decode::<false>(Prompt::Ids(ids.clone()), limit, &opts, cancel, true, |ev| {
                reply.push(ev.id);
                sink(ev.piece)
            })?;
        let mut next = ids;
        for id in reply {
            next.push(i32::try_from(id).map_err(|_| Error::Invalid("token ID overflow"))?);
        }
        for id in self.vocab.close_turn_tokens()? {
            next.push(i32::try_from(id).map_err(|_| Error::Invalid("token ID overflow"))?);
        }
        if let Some(conv) = self.conversation.as_mut() {
            conv.before = Some(std::mem::replace(&mut conv.ids, next));
            conv.turns += 1;
        }
        Ok(metrics)
    }

    /// Take the last completed turn out of the transcript, for a caller that
    /// cancelled it too late. Works once per turn.
    pub fn undo_turn(&mut self) {
        if let Some(conv) = self.conversation.as_mut()
            && let Some(ids) = conv.before.take()
        {
            conv.ids = ids;
            conv.turns -= 1;
        }
    }

    /// Evaluate prepared prompt IDs from an empty state. It takes no saved
    /// state, and it drops any saved prefix. Use it to check a conversation.
    pub fn generate_tokens(
        &mut self,
        ids: &[i32],
        limit: usize,
        cancel: &AtomicBool,
        mut sink: impl FnMut(&[u8]) -> bool,
    ) -> Result<Metrics, Error> {
        let opts = RequestOptions {
            prefix_slot: self.active_slot,
            ..RequestOptions::default()
        };
        self.decode::<false>(
            Prompt::Ids(ids.to_vec()),
            limit,
            &opts,
            cancel,
            false,
            |ev| sink(ev.piece),
        )
    }

    /// Evaluate prepared prompt IDs with full request options while keeping
    /// prefix reuse active in `options.prefix_slot`.
    pub fn generate_tokens_with(
        &mut self,
        ids: &[i32],
        limit: usize,
        options: &RequestOptions,
        cancel: &AtomicBool,
        sink: impl FnMut(TokenEvent<'_>) -> bool,
    ) -> Result<Metrics, Error> {
        self.decode::<false>(
            Prompt::Ids(ids.to_vec()),
            limit,
            options,
            cancel,
            true,
            sink,
        )
    }

    /// Generate with full request options (sampling, grammar, stop strings,
    /// raw log-probabilities, special-token parsing, and prefix slot).
    pub fn generate_with(
        &mut self,
        input: Input<'_>,
        limit: usize,
        options: &RequestOptions,
        cancel: &AtomicBool,
        sink: impl FnMut(TokenEvent<'_>) -> bool,
    ) -> Result<Metrics, Error> {
        self.decode::<false>(Prompt::Input(input), limit, options, cancel, true, sink)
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
        let opts = RequestOptions {
            prefix_slot: self.active_slot,
            ..RequestOptions::default()
        };
        self.decode::<false>(Prompt::Input(input), limit, &opts, cancel, true, |ev| {
            sink(ev.piece)
        })
    }

    pub fn generate_ids(
        &mut self,
        input: Input<'_>,
        limit: usize,
        cancel: &AtomicBool,
        mut sink: impl FnMut(usize, &[u8]) -> bool,
    ) -> Result<Metrics, Error> {
        let opts = RequestOptions {
            prefix_slot: self.active_slot,
            ..RequestOptions::default()
        };
        self.decode::<false>(Prompt::Input(input), limit, &opts, cancel, false, |ev| {
            sink(ev.id, ev.piece)
        })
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
        let opts = RequestOptions {
            prefix_slot: self.active_slot,
            ..RequestOptions::default()
        };
        self.decode::<true>(Prompt::Input(input), limit, &opts, cancel, false, |ev| {
            sink(ev.piece)
        })
    }

    fn decode<const FIXED: bool>(
        &mut self,
        prompt: Prompt<'_>,
        limit: usize,
        options: &RequestOptions,
        cancel: &AtomicBool,
        reuse: bool,
        mut sink: impl FnMut(TokenEvent<'_>) -> bool,
    ) -> Result<Metrics, Error> {
        self.last_profile = None;
        self.last_stop_string = None;
        self.last_tree_forks = 0;
        if options.prefix_slot >= MAX_PREFIX_SLOTS {
            return Err(Error::Invalid("prefix slot out of range"));
        }
        options.sampling.validate()?;
        let mut stops = StopMatcher::new(options.stop_strings.clone())?;
        let mut grammar_state = options.grammar.as_ref().map(GrammarState::new);
        let mut rng = Rng::new(options.sampling.seed);
        let custom_pick = !FIXED
            && (options.grammar.is_some()
                || options.logprobs
                || !options.sampling.is_greedy()
                || options.sampling.repeat_penalty != 1.0);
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
        let ids = match prompt {
            Prompt::Input(input) => {
                self.prompt_ids_with(input, limit, options.parse_special, options.add_bos)?
            }
            Prompt::Ids(ids) => self.checked_ids(ids, limit)?,
        };
        let slot = options.prefix_slot;
        // From here every early return releases the saved state in this slot.
        let saved = self.prefixes[slot].take();
        let reuse = reuse && self.prefix_reuse;
        self.reused_tokens = 0;
        let admission_start = profile.as_mut().map(|p| {
            p.tokenization = start.elapsed();
            p.resident_at_start = self.model.weights_resident();
            Instant::now()
        });
        // Charge only the positions reachable by this request.
        let positions = ids.len() + limit;
        let mut budget = self
            .control
            .budget_or(|n| free_idle(&mut self.prefixes, n, |n| self.model.relieve(n)))?;
        budget.threads = budget.threads.min(self.phase_threads[0]);
        let admitted = self.admission(positions, ids.len(), budget.batch)?;
        let batch = admitted.batch;
        if self.control.progress {
            self.control.report(start.elapsed(), 0, 0, budget);
        }
        let mut workspace_bytes = admitted.workspace;
        // A later request may need more positions than this one. Reserve them
        // only if that leaves the prompt batching unchanged.
        let mut context = positions;
        if reuse {
            let full = self.admission(cfg.context, ids.len(), budget.batch)?;
            let needed = full.workspace.saturating_add(cfg.reserve_bytes);
            if full.batch == batch && full.available.is_none_or(|n| n >= needed) {
                context = cfg.context;
                workspace_bytes = full.workspace;
            }
        }
        let record = reuse && context == cfg.context;
        // Release a state that cannot be used before allocating this request.
        let saved = saved.filter(|s| record && s.reusable(&ids, context) != 0);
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
        let reused = saved.as_ref().map_or(0, |s| s.reusable(&ids, context));
        self.model.expect_prompt(ids.len().saturating_sub(reused));
        let mut ctx = self
            .model
            .open_request_cancellable(context, batch, budget.threads, cfg.reserve_bytes, cancel)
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
        // Prompt-lookup drafting needs exact rollback and unmasked greedy decoding.
        let spec = if FIXED || options.no_spec || custom_pick || !ctx.can_rewind() {
            0
        } else {
            speculate::parse(std::env::var("ML2_SPEC_NGRAM").ok().as_deref())
        };
        // Opt-in lossless 2-branch DraftTree mode (`ML2_SPEC_TREE=1`). Default
        // stays on `drafter.draft` untouched to preserve existing greedy timings
        // and DEAD_ENDS.md guarantees.
        let spec_tree = spec > 0 && parse_spec_tree(std::env::var("ML2_SPEC_TREE").ok().as_deref());
        let mut tree_forks = 0usize;
        let mut pending_alt: Option<Vec<i32>> = None;
        let track_hist = spec > 0 || (!FIXED && options.sampling.repeat_penalty != 1.0);
        let mut hist: Vec<i32> = if track_hist { ids.clone() } else { Vec::new() };
        let (mut drafted, mut kept, mut passes) = (0usize, 0usize, 0usize);
        // Calibrated costs when this device was measured, else the defaults.
        let mut drafter = speculate::Drafter::with_costs(
            self.tuning
                .costs()
                .unwrap_or_else(|| speculate::Costs::built_in(arm_isa::capabilities().i8mm)),
        );
        let stats = spec > 0 && (profile.is_some() || std::env::var_os("ML2_SPEC_STATS").is_some());
        // Time and number of plain steps, then of passes by tiles of four rows.
        let mut spent = [(Duration::ZERO, 0u32); 5];
        let mut pending = None;
        if record {
            ctx.record_prefix();
        }
        let mut offset = saved.map_or(0, |s| ctx.resume(s, &ids));
        self.reused_tokens = offset;
        let mut generated = 0;
        let mut first_token = None;
        let mut ended = false;
        let mut prefill = None;
        while generated < limit {
            check()?;
            let mut next = match self
                .control
                .budget_or(|n| free_idle(&mut self.prefixes, n, |n| ctx.relieve(n)))
            {
                Ok(b) => b,
                Err(e) => {
                    ctx.release_reclaimable_weights();
                    return Err(e);
                }
            };
            let decode = pending.is_some();
            next.threads = self
                .control
                .paced(next.threads, decode)
                .min(self.phase_threads[usize::from(decode)]);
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
            // Chunk layout does not change logits.
            // `batch` may be above the configured one; only a reduced budget
            // shortens it.
            let step = if budget.batch < cfg.batch {
                budget.batch.min(batch)
            } else {
                batch
            };
            let end = ctx.chunk_end((offset + step).min(ids.len()));
            // Copy drafts from earlier text. The verify pass emits at most
            // drafts + 1 tokens, which must fit the limit and the context.
            let mut active_tree: Option<speculate::DraftTree> = None;
            let drafts = match token {
                Some(_) if spec > 0 => {
                    let room = ctx.room().saturating_sub(1).min(limit - generated - 1);
                    let max_draft = spec.min(room);
                    if !spec_tree {
                        drafter.draft(&hist, max_draft)
                    } else if let Some(mut alt_drafts) = pending_alt.take() {
                        alt_drafts.truncate(max_draft);
                        alt_drafts
                    } else if max_draft == 0 {
                        Vec::new()
                    } else if let Some(mut tree) = drafter.propose_tree(&hist) {
                        tree.primary.truncate(max_draft);
                        if tree.primary.is_empty() {
                            Vec::new()
                        } else {
                            let primary = tree.primary.clone();
                            active_tree = Some(tree);
                            primary
                        }
                    } else {
                        Vec::new()
                    }
                }
                _ => Vec::new(),
            };
            let base = ctx.position();
            let step_start = (stats && token.is_some()).then(Instant::now);
            let mut verified: Vec<usize> = Vec::new();
            let mut step = || -> Result<Option<(usize, Option<f32>)>, Error> {
                if let Some(id) = token {
                    if drafts.is_empty() {
                        ctx.evaluate(&[id])?;
                    } else {
                        let mut fed = vec![id];
                        fed.extend_from_slice(&drafts);
                        verified = ctx.verify(&fed).map_err(|message| match message.as_str() {
                            "invalid logits" => Error::InvalidLogits,
                            _ => Error::Model(message),
                        })?;
                        return Ok(verified.first().copied().map(|v| (v, None)));
                    }
                } else if end < ids.len() {
                    ctx.append_prefix(&ids[offset..end])?;
                    return Ok(None);
                } else {
                    ctx.evaluate(&ids[offset..end])?;
                }
                let picked = if FIXED {
                    (
                        sampling::greedy_unmasked(ctx.logits()?, |id| !self.vocab.is_end(id))?,
                        None,
                    )
                } else if custom_pick {
                    let scores = ctx.logits()?;
                    if let Some(gs) = grammar_state.as_ref()
                        && options.sampling.is_greedy()
                        && options.sampling.repeat_penalty == 1.0
                    {
                        let id = gs.pick_greedy(
                            scores,
                            |id| self.vocab.raw_piece(id),
                            |id| self.vocab.is_end(id),
                        )?;
                        let lp = if options.logprobs {
                            Some(sampling::log_softmax_of(scores, id)?)
                        } else {
                            None
                        };
                        (id, lp)
                    } else {
                        sampling::sample_with_logprob(
                            scores,
                            &hist,
                            &options.sampling,
                            options.logprobs,
                            |id| match grammar_state.as_ref() {
                                None => true,
                                Some(gs) if self.vocab.is_end(id) => gs.is_complete(),
                                Some(gs) => self
                                    .vocab
                                    .raw_piece(id)
                                    .is_some_and(|p| !p.is_empty() && gs.can_accept_bytes(p)),
                            },
                            &mut rng,
                        )?
                    }
                } else {
                    (
                        ctx.greedy_token()
                            .map_err(|message| match message.as_str() {
                                "invalid logits" => Error::InvalidLogits,
                                _ => Error::Model(message),
                            })?,
                        None,
                    )
                };
                Ok(Some(picked))
            };
            let prediction = if let Some(p) = &mut profile {
                if token.is_none() {
                    p.prefill_batches.push(end - offset);
                }
                p.measure(token.is_some(), step)?
            } else {
                step()?
            };
            if let Some(begin) = step_start {
                let tiles = if drafts.is_empty() {
                    0
                } else {
                    (drafts.len() + 1).div_ceil(4)
                };
                spent[tiles].0 += begin.elapsed();
                spent[tiles].1 += 1;
            }
            offset = end;
            let Some((id, picked_logprob)) = prediction else {
                continue;
            };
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
            // Keep the drafts the verify pass agrees with, plus its own token
            // after them, and discard KV state for the rest.
            let mut emitted = vec![id];
            if !drafts.is_empty() {
                let m = if let Some(tree) = active_tree.as_ref() {
                    let (acc, next_alt, hit_fork) = resolve_tree_step(tree, &verified);
                    if hit_fork {
                        tree_forks += 1;
                        pending_alt = next_alt;
                    }
                    acc
                } else {
                    speculate::accepted(&drafts, &verified)
                };
                passes += 1;
                drafted += drafts.len();
                kept += m;
                drafter.record(drafts.len(), m);
                emitted = verified[..=m].to_vec();
                if m < drafts.len() {
                    ctx.rewind(base + m + 1)?;
                }
            } else if spec > 0
                && let Ok(id) = i32::try_from(id)
            {
                drafter.observe(id);
            }
            for id in emitted {
                check()?;
                if self.vocab.is_end(id) {
                    ended = true;
                    break;
                }
                if let Some(gs) = grammar_state.as_mut()
                    && let Some(raw) = self.vocab.raw_piece(id)
                {
                    gs.advance_bytes(raw)?;
                }
                let piece = self
                    .vocab
                    .piece(id)
                    .ok_or(Error::Invalid("missing token piece"))?;
                first_token.get_or_insert_with(|| start.elapsed());
                let delivery = profile.as_ref().map(|_| Instant::now());
                let mut stop_hit = None;
                let keep_going = if stops.is_empty() {
                    sink(TokenEvent {
                        id,
                        piece,
                        logprob: picked_logprob,
                    })
                } else {
                    let out = stops.push(piece);
                    stop_hit = out.hit;
                    sink(TokenEvent {
                        id,
                        piece: &out.emit,
                        logprob: picked_logprob,
                    })
                };
                if !keep_going {
                    return Err(Error::Cancelled);
                }
                if let (Some(p), Some(begin)) = (&mut profile, delivery) {
                    p.sink += begin.elapsed();
                }
                generated += 1;
                if let Some(which) = stop_hit {
                    self.last_stop_string = Some(which);
                    ended = true;
                    break;
                }
                let id = i32::try_from(id).map_err(|_| Error::Invalid("token ID overflow"))?;
                if track_hist {
                    hist.push(id);
                }
                pending = (generated < limit).then_some(id);
                if generated >= limit {
                    break;
                }
            }
            if ended {
                break;
            }
        }
        if !stops.is_empty() && self.last_stop_string.is_none() {
            let tail = stops.flush();
            if !tail.is_empty()
                && !sink(TokenEvent {
                    id: NO_TOKEN,
                    piece: &tail,
                    logprob: None,
                })
            {
                return Err(Error::Cancelled);
            }
        }
        if stats {
            let ms = spent.map(|(time, n)| time.as_secs_f32() * 1000. / n.max(1) as f32);
            if spec_tree {
                eprintln!(
                    "\nspec_ngram={spec} verify_passes={passes} drafted={drafted} accepted={kept} \
                     watched={} right={} tree_forks={tree_forks} step_and_pass_ms={ms:.1?} counts={:?}",
                    drafter.watched,
                    drafter.right,
                    spent.map(|(_, n)| n)
                );
            } else {
                eprintln!(
                    "\nspec_ngram={spec} verify_passes={passes} drafted={drafted} accepted={kept} \
                     watched={} right={} step_and_pass_ms={ms:.1?} counts={:?}",
                    drafter.watched,
                    drafter.right,
                    spent.map(|(_, n)| n)
                );
            }
        }
        let weight_bytes_read = ctx.weight_bytes_read();
        let decode = ctx.take_profile();
        if let Some(p) = &mut profile {
            p.decode_kernels.merge(&ctx.take_dispatch());
        }
        self.prefixes[slot] = ctx.into_prefix();
        if let Some(p) = &mut profile {
            p.resident_at_end = self.model.weights_resident();
        }
        self.last_profile = profile;
        self.last_tree_forks = tree_forks;
        Ok(Metrics {
            prompt_tokens: ids.len(),
            generated,
            prefill,
            decode,
            ended,
            first_token,
            elapsed: start.elapsed(),
            workspace_bytes,
            retained_bytes: self.retained_bytes(),
            weight_bytes_read,
            final_threads: budget.threads,
        })
    }
}

#[cfg(feature = "async-stream")]
pub mod streaming;

#[cfg(test)]
mod prefix_reuse_tests {
    use super::*;

    const DOCUMENT: &str = "The board reviewed the financial report and the mayor requested \
        another meeting. Several members raised concerns about the schedule, the budget and \
        the proposed changes to the downtown parking rules before any decision was taken.";

    struct Run {
        output: Vec<u8>,
        hashes: (u64, u64),
        prompt: usize,
        reused: usize,
    }

    fn run(session: &mut Session, prompt: &str, limit: usize) -> Run {
        let mut output = Vec::new();
        let m = session
            .generate(
                Input::Completion(prompt),
                limit,
                &AtomicBool::new(false),
                |piece| {
                    output.extend_from_slice(piece);
                    true
                },
            )
            .unwrap();
        Run {
            output,
            hashes: (
                m.prefill.unwrap().logits_hash,
                m.decode.unwrap().logits_hash,
            ),
            prompt: m.prompt_tokens,
            reused: session.reused_tokens(),
        }
    }

    #[test]
    #[ignore = "needs ML2_SMOL and ML2_LFM, default FP16 KV"]
    fn reused_requests_match_cold_requests() {
        for name in ["ML2_SMOL", "ML2_LFM"] {
            let config = Config {
                threads: 2,
                context: 128,
                batch: 8,
                ..Config::default()
            };
            let mut session = Session::open(std::env::var_os(name).unwrap(), config).unwrap();
            session.enable_profiling();
            let base = DOCUMENT.to_string();
            let extended = format!("{base} What was discussed? The members");
            let partial = base.replace("downtown parking", "harbour fishing");
            let other = "A recipe for bread needs flour, water, salt and patient kneading by hand.";
            let tokens = |s: &Session, text: &str| {
                let ids = s.prompt_ids(Input::Completion(text), 1);
                ids.map_or(usize::MAX, |ids| ids.len())
            };
            // The largest prompt that still leaves four output tokens.
            let mut full = base.clone();
            while tokens(&session, &format!("{full} and")) <= 124 {
                full.push_str(" and");
            }
            while tokens(&session, &full) < 124 {
                full.push('!');
            }
            assert_eq!(tokens(&session, &full), 124, "{name}");

            let cold: Vec<Run> = [&base, &extended, &partial, other, &full]
                .iter()
                .map(|p| run(&mut session, p, 4))
                .collect();
            assert!(cold.iter().all(|r| r.reused == 0));
            session.set_prefix_reuse(true);
            for (i, prompt) in [&base, &extended, &partial, other, &full]
                .into_iter()
                .enumerate()
            {
                let first = run(&mut session, &base, 4);
                assert_eq!(
                    (&first.output, first.hashes),
                    (&cold[0].output, cold[0].hashes)
                );
                let warm = run(&mut session, prompt, 4);
                assert_eq!(warm.output, cold[i].output, "{name} case {i}");
                assert_eq!(warm.hashes, cold[i].hashes, "{name} case {i}");
                // Attention reuses any token; a convolution model, whole pages.
                let grain = if name == "ML2_LFM" { PREFIX_PAGE } else { 1 };
                let whole = (warm.prompt - 1) / grain * grain;
                match i {
                    0 => assert_eq!(warm.reused, whole),
                    1 | 4 => assert!(warm.reused >= (first.prompt - 1) / grain * grain),
                    2 => {
                        assert!(warm.reused > 0 && warm.reused < (first.prompt - 1) / grain * grain)
                    }
                    _ => assert_eq!(warm.reused, 0),
                }
            }

            // Over budget: rejected before the saved state is touched.
            run(&mut session, &base, 4);
            let live = AtomicBool::new(false);
            assert!(
                session
                    .generate(Input::Completion(&full), 5, &live, |_| panic!())
                    .is_err()
            );
            assert!(run(&mut session, &base, 4).reused > 0);

            // Stopped by the consumer, or cancelled between tokens.
            for stop_with_flag in [false, true] {
                let cancel = AtomicBool::new(false);
                run(&mut session, &base, 4);
                let result = session.generate(Input::Completion(&extended), 4, &cancel, |_| {
                    cancel.store(stop_with_flag, Ordering::Relaxed);
                    stop_with_flag
                });
                assert!(matches!(result, Err(Error::Cancelled)), "{name}");
                assert!(session.prefixes[0].is_none() && session.reused_tokens() > 0);
                let after = run(&mut session, &extended, 4);
                assert_eq!(after.reused, 0);
                assert_eq!(
                    (after.output, after.hashes),
                    (cold[1].output.clone(), cold[1].hashes)
                );
            }

            // A throttled follow-up runs on fewer threads than the save.
            run(&mut session, &base, 4);
            session.set_phase_threads(1, 1).unwrap();
            let warm = run(&mut session, &extended, 4);
            assert!(warm.reused > 0, "{name}");
            assert_eq!(
                (warm.output, warm.hashes),
                (cold[1].output.clone(), cold[1].hashes)
            );
            session.set_phase_threads(2, 2).unwrap();

            run(&mut session, &base, 4);
            let held = session.retained_bytes();
            session.set_prefix_reuse(false);
            assert!(session.retained_bytes() < held);
            assert_eq!(run(&mut session, &base, 4).reused, 0);
            session.set_prefix_reuse(true);
            run(&mut session, &base, 4);
            session.trim();
            assert_eq!(session.retained_bytes(), 0);
            assert_eq!(run(&mut session, &base, 4).reused, 0);
        }
    }
}

#[cfg(test)]
mod decode_threads_tests {
    use super::decode_threads;
    #[test]
    fn decode_threads_clamp() {
        assert_eq!(decode_threads(None, 4), 4);
        assert_eq!(decode_threads(Some("2"), 4), 2);
        assert_eq!(decode_threads(Some("4"), 4), 4);
        assert_eq!(decode_threads(Some("0"), 4), 4);
        assert_eq!(decode_threads(Some("5"), 4), 4);
        assert_eq!(decode_threads(Some("x"), 4), 4);
    }
}

#[cfg(test)]
mod integration_tests {
    use super::*;
    use std::fs;
    use std::sync::atomic::{AtomicU64, Ordering};

    static TMP_COUNTER: AtomicU64 = AtomicU64::new(0);

    struct TempDir(PathBuf);

    impl TempDir {
        fn new(label: &str) -> Self {
            let seq = TMP_COUNTER.fetch_add(1, Ordering::Relaxed);
            let dir = std::env::temp_dir()
                .join(format!("ml2_runtime_{label}_{}_{seq}", std::process::id()));
            let _ = fs::remove_dir_all(&dir);
            fs::create_dir_all(&dir).unwrap();
            Self(dir)
        }

        fn path(&self) -> &Path {
            &self.0
        }
    }

    impl Drop for TempDir {
        fn drop(&mut self) {
            let _ = fs::remove_dir_all(&self.0);
        }
    }

    #[test]
    fn radix_cache_enable_insert_persist_reload_and_stats() {
        let dir = TempDir::new("radix_roundtrip");
        let model_hex = "2e8040ceae7815abe0dcb3540b9995eaa1fa0d2ca9e797d0a635ae4433c68c2d";
        let model_sha = model_sha256_bytes(model_hex);
        assert_eq!(radix::hex_encode(&model_sha), model_hex);
        assert_eq!(parse_radix_bytes(None), DEFAULT_RADIX_MIB * 1024 * 1024);
        assert_eq!(parse_radix_bytes(Some("64")), 64 * 1024 * 1024);
        assert_eq!(
            parse_radix_bytes(Some("0")),
            DEFAULT_RADIX_MIB * 1024 * 1024
        );
        assert_eq!(
            parse_radix_bytes(Some("bad")),
            DEFAULT_RADIX_MIB * 1024 * 1024
        );

        // First boot on empty directory creates a fresh cache cleanly.
        let mut cache = open_radix_cache(dir.path(), model_sha, PREFIX_PAGE, 1024 * 1024).unwrap();
        assert_eq!(cache.stats().terminal_entries, 0);

        let tokens: Vec<u32> = (1..=(PREFIX_PAGE * 2 + 3) as u32).collect();
        let pages = vec![vec![0x11u8; 64], vec![0x22u8; 64], vec![0x33u8; 16]];
        let ins = cache.insert(&tokens, pages).unwrap();
        assert_eq!(ins.inserted_pages, 3);
        assert_eq!(ins.unique_bytes, 144);

        let hit = cache.longest_prefix(&tokens);
        assert_eq!(hit.matched_tokens, tokens.len());
        assert!(hit.exact && hit.is_terminal);
        assert_eq!(hit.page_hashes.len(), 2);
        assert!(hit.partial_page.is_some());

        // Persist and reload into a fresh cache instance.
        let saved = cache.save_to_dir(dir.path()).unwrap();
        assert_eq!(saved.pages_written, 3);
        assert_eq!(saved.pages_skipped, 0);

        let mut reloaded =
            open_radix_cache(dir.path(), model_sha, PREFIX_PAGE, 1024 * 1024).unwrap();
        let stats = reloaded.stats();
        assert_eq!(stats.terminal_entries, 1);
        assert_eq!(stats.unique_pages, 3);
        assert_eq!(stats.unique_bytes, 144);
        assert_eq!(stats.max_bytes, 1024 * 1024);

        let hit2 = reloaded.longest_prefix(&tokens);
        assert_eq!(hit2.matched_tokens, tokens.len());
        assert_eq!(hit2.page_hashes, hit.page_hashes);
        assert_eq!(hit2.partial_page, hit.partial_page);
    }

    #[test]
    fn radix_cache_rejects_wrong_model_corrupt_index_and_bad_page_tokens() {
        let dir = TempDir::new("radix_reject");
        let model_a =
            model_sha256_bytes("2e8040ceae7815abe0dcb3540b9995eaa1fa0d2ca9e797d0a635ae4433c68c2d");
        let model_b =
            model_sha256_bytes("b1b3de114215d9507409a662a501a631095a479a419584e8a2ded6304b19b4f5");

        let mut cache = open_radix_cache(dir.path(), model_a, PREFIX_PAGE, 64 * 1024).unwrap();
        let tokens: Vec<u32> = (0..PREFIX_PAGE as u32).collect();
        cache.insert(&tokens, vec![vec![0xAAu8; 32]]).unwrap();
        cache.save_to_dir(dir.path()).unwrap();

        // Wrong model hash rejected.
        let err = open_radix_cache(dir.path(), model_b, PREFIX_PAGE, 64 * 1024).unwrap_err();
        assert!(matches!(err, Error::Model(_)));

        // Wrong page_tokens rejected.
        let err = open_radix_cache(dir.path(), model_a, PREFIX_PAGE * 2, 64 * 1024).unwrap_err();
        assert!(matches!(err, Error::Model(_)));

        // Corrupt index checksum rejected.
        let index_path = dir.path().join("index.ml2radx");
        let mut raw = fs::read(&index_path).unwrap();
        raw[0] ^= 0xFF;
        fs::write(&index_path, raw).unwrap();
        let err = open_radix_cache(dir.path(), model_a, PREFIX_PAGE, 64 * 1024).unwrap_err();
        assert!(matches!(err, Error::Model(_)));
    }

    #[test]
    fn spec_tree_parse_and_lossless_fallback_resolution() {
        assert!(!parse_spec_tree(None));
        assert!(!parse_spec_tree(Some("")));
        assert!(!parse_spec_tree(Some("0")));
        assert!(!parse_spec_tree(Some("2")));
        assert!(!parse_spec_tree(Some("true")));
        assert!(parse_spec_tree(Some("1")));
        assert!(parse_spec_tree(Some(" 1 ")));

        let tree = speculate::DraftTree {
            primary: vec![10, 20, 30],
            fork_at: 1,
            alt: Some(99),
            alt_continuation: vec![100, 101],
        };

        // Primary misses at fork_at=1 and model picks alt=99: pre-seed alt continuation,
        // emit only the exact greedy prefix (1 accepted primary token + argmax 99).
        assert_eq!(
            resolve_tree_step(&tree, &[10, 99, 30, 40]),
            (1, Some(vec![100, 101]), true)
        );
        // Primary misses at fork_at=1 and model picks unrelated token 77: no fork hit.
        assert_eq!(
            resolve_tree_step(&tree, &[10, 77, 30, 40]),
            (1, None, false)
        );
        // Primary matches past fork_at: no fork hit.
        assert_eq!(
            resolve_tree_step(&tree, &[10, 20, 30, 40]),
            (3, None, false)
        );
        // Truncated primary with fork_at == primary.len() never fires a false fork hit.
        let truncated = speculate::DraftTree {
            primary: vec![10],
            fork_at: 1,
            alt: Some(99),
            alt_continuation: vec![100],
        };
        assert_eq!(resolve_tree_step(&truncated, &[10, 99]), (1, None, false));

        // Non-hex model ID hashes deterministically.
        let h1 = model_sha256_bytes("custom-model-id");
        let h2 = model_sha256_bytes("custom-model-id");
        let h3 = model_sha256_bytes("other-model-id");
        assert_eq!(h1, h2);
        assert_ne!(h1, h3);
    }
}
