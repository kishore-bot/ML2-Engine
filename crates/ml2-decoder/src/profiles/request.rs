//! Step-wise CPU execution for the shared runtime's verified chat profiles.
use super::{
    Admission, Cache, CpuSettings, Model, Phases, Result, SessionLimits, Tokenizer, check_cancel,
    document, unlisted::Frame,
};
use crate::resources::{WEIGHT_HEADROOM, available_memory};
use std::{
    path::Path,
    sync::{Arc, atomic::AtomicBool},
    time::{Duration, Instant},
};

/// Hard bound for the dynamic request API. Normal app opens still cap at 32.
pub const MAX_BATCH: usize = 128;
mod prefix;
mod resume;
pub use prefix::{ExactPrefix, PrefixIdentity, StateMemory};
pub use resume::{PAGE as PREFIX_PAGE, SavedPrefix};

/// The shared runtime can keep reading this vocabulary while a request runs.
pub struct RequestVocabulary {
    tokenizer: Arc<Tokenizer>,
    stops: Vec<usize>,
    template: Template,
    frame: Frame,
    completion_only: bool,
}

#[derive(Clone, Copy)]
enum Template {
    Smol,
    Lfm,
    Qwen { think: usize, end_think: usize },
}

impl RequestVocabulary {
    pub fn stop_ids(&self) -> Vec<usize> {
        self.stops.clone()
    }
    pub fn bos(&self) -> Option<usize> {
        self.tokenizer.bos()
    }
    pub fn chat_tokens(&self, user: &str) -> Result<Vec<usize>> {
        if self.completion_only {
            return Err("checkpoint has no verified instruction template".into());
        }
        if user.contains('\0') {
            return Err("NUL in document".into());
        }
        let mut ids = document::chat_ids(&self.tokenizer, user, true, self.frame)?;
        self.push_empty_reasoning(&mut ids)?;
        Ok(ids)
    }

    /// Tokens for one user turn of a multi-turn transcript, ending at the
    /// generation prompt. `first` adds the beginning-of-sequence marker.
    pub fn turn_tokens(&self, user: &str, first: bool) -> Result<Vec<usize>> {
        if self.completion_only {
            return Err("checkpoint has no verified instruction template".into());
        }
        if user.contains('\0') {
            return Err("NUL in document".into());
        }
        let mut ids = document::turn_ids(&self.tokenizer, user, first, self.frame)?;
        self.push_empty_reasoning(&mut ids)?;
        Ok(ids)
    }

    /// Tokens that close an assistant reply already held as token IDs.
    pub fn close_turn_tokens(&self) -> Result<Vec<usize>> {
        if self.completion_only {
            return Err("checkpoint has no verified instruction template".into());
        }
        document::close_turn_ids(&self.tokenizer, self.frame)
    }

    /// Qwen3's bundled enable_thinking=false template appends an empty
    /// reasoning turn. Only the runtime inserts these control tokens.
    fn push_empty_reasoning(&self, ids: &mut Vec<usize>) -> Result<()> {
        if let Template::Qwen {
            think, end_think, ..
        } = self.template
        {
            let separator = self.tokenizer.encode_part("\n\n", false)?;
            ids.push(think);
            ids.extend_from_slice(&separator);
            ids.push(end_think);
            ids.extend(separator);
        }
        Ok(())
    }

    pub fn tokenize(&self, text: &str, limit: usize) -> Result<Vec<usize>> {
        self.tokenize_with(text, limit, false, true)
    }

    pub fn tokenize_with(
        &self,
        text: &str,
        limit: usize,
        parse_special: bool,
        add_bos: bool,
    ) -> Result<Vec<usize>> {
        if text.is_empty() || text.len() > 1 << 20 {
            return Err("prompt must contain 1..1048576 bytes".into());
        }
        let ids = if parse_special {
            let parsed = self.tokenizer.encode_special_with_fallback(text, true)?;
            if add_bos && let Some(bos) = self.tokenizer.bos() {
                let mut ids = Vec::with_capacity(parsed.len() + 1);
                ids.push(bos);
                ids.extend(parsed);
                ids
            } else {
                parsed
            }
        } else {
            self.tokenizer
                .encode_part_with_fallback(text, add_bos, true)?
        };
        if ids.is_empty() || ids.len() > limit {
            return Err("tokenized prompt is empty or exceeds the context budget".into());
        }
        Ok(ids)
    }

    pub fn raw_piece(&self, id: usize) -> Option<&[u8]> {
        self.tokenizer.piece(id)
    }

    pub fn piece(&self, id: usize) -> Option<&[u8]> {
        // llama.cpp recognizes these generation markers as control tokens
        // even when the underlying GGUF type marks them as user-defined.
        if self.is_end(id) && self.tokenizer.piece(id).is_some() {
            return Some(&[]);
        }
        self.tokenizer.visible_piece(id)
    }

    pub fn is_end(&self, id: usize) -> bool {
        self.stops.contains(&id)
    }
}

/// Longest `verify` pass that a model with convolution layers can undo in part.
pub(super) const UNDO_ROWS: usize = 16;

/// One sequence with private attention, convolution, and logit state.
pub struct RequestContext<'a> {
    model: &'a mut Model,
    reload_bytes: u64,
    reload_time: Duration,
    states: Vec<Cache>,
    workspace: super::BatchWorkspace,
    context: usize,
    batch: usize,
    reserve_bytes: u64,
    position: usize,
    ids: Vec<usize>,
    hidden: Option<Vec<f32>>,
    scores: Vec<f32>,
    failed: bool,
    record: Option<resume::Record>,
    recording: bool,
    /// Every single step keeps its trail too, see `keep_undo`.
    undo_steps: bool,
    /// Position at which the pass behind `workspace.trail` began.
    trail_start: Option<usize>,
}

impl Model {
    /// Verify the checkpoints before request admission decides whether to
    /// retain a full weight copy. Until then the reader uses two bounded tiles.
    pub fn open_for_requests(path: &Path, tile: usize, cpu: CpuSettings) -> Result<Self> {
        let mut model = Self::open_with_cpu(path, tile, 0, cpu)?;
        model.retain_weights = true;
        Ok(model)
    }

    /// Keep the verified bytes during the initial hash pass when RAM permits.
    /// Recheck the actual sequence workspace before the first evaluation.
    pub fn open_for_session(
        path: &Path,
        tile: usize,
        cpu: CpuSettings,
        reserve: u64,
        stream: bool,
    ) -> Result<Self> {
        Self::open_for_session_cancellable(
            path,
            tile,
            cpu,
            reserve,
            stream,
            &AtomicBool::new(false),
        )
    }

    pub fn open_for_session_cancellable(
        path: &Path,
        tile: usize,
        cpu: CpuSettings,
        reserve: u64,
        stream: bool,
        cancel: &AtomicBool,
    ) -> Result<Self> {
        Self::open_for_session_with_limits(
            path,
            tile,
            cpu,
            SessionLimits::maximum(reserve),
            stream,
            cancel,
        )
    }

    pub fn open_for_session_with_limits(
        path: &Path,
        tile: usize,
        cpu: CpuSettings,
        limits: SessionLimits,
        stream: bool,
        cancel: &AtomicBool,
    ) -> Result<Self> {
        let mut model = Self::load_checked(
            path,
            tile,
            Admission::Session { limits, stream },
            cpu.into(),
            cancel,
        )?
        .ok_or("unverified streaming checkpoint")?;
        let mib = std::env::var("ML2_RESIDENT_MIB").ok();
        // Without room for the whole file, keep what fits. Reading every
        // matrix again for each token is many times slower. An explicitly
        // streamed session keeps nothing unless asked to.
        model.reader.partial.configure(mib.as_deref(), stream)?;
        model.reader.repack_by_default();
        check_cancel(cancel)?;
        let started = Instant::now();
        model.place_weights()?;
        model.load_profile.retention += started.elapsed();
        model.load_profile.total += started.elapsed();
        Ok(model)
    }

    /// Give a complete copy of the weights the layout of the fast kernels.
    fn place_weights(&mut self) -> Result<()> {
        if self.weights_resident() {
            let spans = self.plan.projection_spans();
            self.reader.place(&spans, &mut self.pool)?;
        }
        Ok(())
    }

    /// Whether this checkpoint has a verified instruction chat template.
    pub fn has_chat_template(&self) -> bool {
        self.instruct
    }

    /// Return the chat vocabulary when verified, or a completion-only
    /// vocabulary whose `chat_tokens`, `turn_tokens`, and `close_turn_tokens`
    /// return `"checkpoint has no verified instruction template"`.
    pub fn request_vocabulary_or_completion(&self) -> Result<RequestVocabulary> {
        if self.instruct {
            return self.request_vocabulary();
        }
        Ok(RequestVocabulary {
            tokenizer: Arc::clone(&self.tokenizer),
            stops: vec![self.eos],
            template: Template::Smol,
            frame: Frame::ChatMl { system: false },
            completion_only: true,
        })
    }

    /// Select the instruction template for each digest-pinned checkpoint.
    pub fn request_vocabulary(&self) -> Result<RequestVocabulary> {
        if !self.instruct {
            return Err("checkpoint has no verified instruction template".into());
        }
        // A file outside the digest list names its own end markers. None of
        // the ids pinned to the verified vocabularies below apply to it.
        if let Some(chat) = &self.chat {
            let template = match chat.thinking {
                Some((think, end_think)) if self.arch == "qwen3" => {
                    Template::Qwen { think, end_think }
                }
                // Plain ChatML, which `Smol` frames without any extra turn.
                _ => Template::Smol,
            };
            return Ok(RequestVocabulary {
                tokenizer: Arc::clone(&self.tokenizer),
                stops: chat.stops.clone(),
                template,
                frame: chat.frame,
                completion_only: false,
            });
        }
        let template = match self.arch.as_str() {
            "lfm2" | "lfm2moe" => Template::Lfm,
            "llama" => Template::Smol,
            "qwen3" if self.eos == self.tokenizer.control_id("<|im_end|>")? => Template::Qwen {
                think: self.tokenizer.control_id("<think>")?,
                end_think: self.tokenizer.control_id("</think>")?,
            },
            _ => return Err("checkpoint has no verified instruction template".into()),
        };
        // The verified Qwen vocabulary has additional EOG markers beyond
        // the GGUF EOS token. Resolve their IDs once for every delivery path.
        let mut stops = vec![self.eos];
        match template {
            Template::Smol => stops.extend([0, 4]),
            Template::Lfm => stops.push(2),
            Template::Qwen { .. } => {
                for marker in [
                    "</s>",
                    "<|endoftext|>",
                    "<|fim_pad|>",
                    "<|repo_name|>",
                    "<|file_sep|>",
                ] {
                    stops.push(self.tokenizer.control_id(marker)?);
                }
            }
        }
        stops.sort_unstable();
        stops.dedup();
        Ok(RequestVocabulary {
            tokenizer: Arc::clone(&self.tokenizer),
            stops,
            template,
            frame: Frame::ChatMl { system: false },
            completion_only: false,
        })
    }

    pub fn request_context_limit(&self) -> usize {
        self.context
    }

    /// In-memory copies of model data and prompt state, separate from request workspace.
    pub fn retained_bytes(&self) -> u64 {
        self.reclaimable_bytes() + self.hot.bytes as u64
    }

    pub fn reclaimable_bytes(&self) -> u64 {
        self.reader.resident_bytes() as u64
            + self.reader.partial.bytes() as u64
            + self.reader.panels.bytes() as u64
            + self.reader.screen_bytes() as u64
    }

    /// Announce how many prompt tokens the next request will evaluate. Long
    /// prompts then build repacked copies before the first batch, and short
    /// ones never do.
    pub fn expect_prompt(&mut self, tokens: usize) {
        self.reader.expected = Some(tokens);
    }

    /// Free at least `bytes` of weight copies, which the file can replace.
    /// The full copy only goes as a whole. False when nothing was held.
    pub fn relieve(&mut self, bytes: u64) -> bool {
        if self.reclaimable_bytes() == 0 {
            return false;
        }
        if self.weights_resident() || self.reader.panels.bytes() != 0 {
            self.reader.discard_resident();
        } else {
            self.reader.drop_screen();
            self.reader.partial.release(bytes);
        }
        true
    }

    pub fn set_repack_budget(&mut self, bytes: usize) {
        self.reader.panels.configure(bytes);
        self.reader.sync_release();
    }

    /// Drop secondary caches (`screen`, `screen_gpu`, `panels`, and `partial`)
    /// while keeping resident layer weights in RAM.
    pub fn trim_light(&mut self) {
        self.reader.trim_light();
    }

    pub fn repacked_bytes(&self) -> usize {
        self.reader.panels.bytes()
    }

    /// Whether retained weights were repacked in place.
    pub fn in_place_repacked(&self) -> bool {
        self.reader.is_placed()
    }

    /// Total bytes of matrices repacked in place, or `0` when none are.
    pub fn in_place_repacked_bytes(&self) -> usize {
        self.reader.placed_bytes()
    }

    pub fn request_workspace(&self, context: usize, batch: usize) -> Result<u64> {
        self.check_shape(context, batch)?;
        let (state, scratch) = self.sequence_bytes(context, batch)?;
        // The capture buffer and, with split decode, the temporary head row.
        let scores = (self.tokenizer.size() * 2 * size_of::<f32>()) as u64;
        state
            .checked_add(
                scratch
                    .checked_mul(batch as u64)
                    .ok_or("scratch cost overflow")?,
            )
            .and_then(|n| n.checked_add(scores))
            .and_then(|n| n.checked_add(self.reader.unfilled_tile_bytes() as u64))
            .ok_or_else(|| "request cost overflow".into())
    }

    fn check_shape(&self, context: usize, batch: usize) -> Result<()> {
        if !(1..=self.context).contains(&context) {
            return Err(format!(
                "context must be in 1..={} for this checkpoint",
                self.context
            ));
        }
        if !(1..=MAX_BATCH.min(context)).contains(&batch) {
            return Err("expected a prefill batch of 1 to 128 within the context".into());
        }
        Ok(())
    }

    pub fn open_request(
        &mut self,
        context: usize,
        batch: usize,
        threads: usize,
        reserve_bytes: u64,
    ) -> Result<RequestContext<'_>> {
        self.open_request_cancellable(
            context,
            batch,
            threads,
            reserve_bytes,
            &AtomicBool::new(false),
        )
    }

    pub fn open_request_cancellable(
        &mut self,
        context: usize,
        batch: usize,
        threads: usize,
        reserve_bytes: u64,
        cancel: &AtomicBool,
    ) -> Result<RequestContext<'_>> {
        check_cancel(cancel)?;
        let workspace = self.request_workspace(context, batch)?;
        if threads == 0 {
            return Err("request needs at least one thread".into());
        }
        self.reader.begin_request()?;
        let reload_time =
            self.prepare_request_weights(workspace, reserve_bytes, threads, cancel)?;
        check_cancel(cancel)?;
        self.place_weights()?;
        if self.weights_resident() && self.reader.panels.enabled() {
            self.reader.panels.begin(
                available_memory(),
                workspace.saturating_add(reserve_bytes.max(WEIGHT_HEADROOM)),
            );
            // A model too large for both forms keeps only the repacked one.
            self.reader.sync_release();
            if self.reader.repack_open {
                let spans = self.plan.projection_spans();
                self.reader.release_q4k(&spans, &mut self.pool)?;
            }
        }
        let states = self.fresh_state(context, batch)?;
        self.hot.begin_request();
        self.reader.capture = None;
        self.reader.timer.phases = Phases::default();
        if self.reader.timer.enabled {
            let _ = self.pool.take_dispatch();
            self.pool.take_worker_times();
            self.pool.timing = Some(Default::default());
        }

        let mut request = RequestContext {
            reload_bytes: self.reader.bytes as u64,
            reload_time,
            model: self,
            states,
            workspace: super::BatchWorkspace::default(),
            context,
            batch,
            position: 0,
            reserve_bytes,
            ids: Vec::with_capacity(batch),
            hidden: None,
            scores: Vec::new(),
            failed: false,
            record: None,
            recording: false,
            undo_steps: false,
            trail_start: None,
        };
        request.set_threads(threads);
        Ok(request)
    }

    fn prepare_request_weights(
        &mut self,
        workspace: u64,
        reserve: u64,
        threads: usize,
        cancel: &AtomicBool,
    ) -> Result<Duration> {
        let needed = workspace
            .checked_add(reserve)
            .ok_or("request cost overflow")?;
        let mut available = available_memory();
        let resident_floor = workspace.saturating_add(reserve.max(WEIGHT_HEADROOM));
        if self.reclaimable_bytes() != 0 && available.is_none_or(|bytes| bytes < resident_floor) {
            match available {
                Some(bytes) if !self.weights_resident() && self.reader.panels.bytes() == 0 => {
                    self.reader.partial.release(resident_floor - bytes);
                }
                _ => self.reader.discard_resident(),
            }
            available = available_memory();
        }
        let Some(available) = available else {
            self.reader.partial.clear();
            return Ok(Duration::ZERO);
        };
        if available < needed {
            return Err("insufficient memory for KV, scratch and reserve".into());
        }
        let mut reload_time = Duration::ZERO;
        if self.retain_weights
            && !self.weights_resident()
            && available.saturating_sub(resident_floor) >= self.file_bytes
            && let Ok(length) = usize::try_from(self.file_bytes)
        {
            let started = Instant::now();
            let reload_threads = if threads > 1 {
                super::loading::threads(threads)
            } else {
                1
            };
            if self
                .reader
                .retain_cancellable_parallel(length, reload_threads, cancel)?
            {
                reload_time = started.elapsed();
            }
        }
        self.reader.partial.arm(reserve, workspace);
        if !self.weights_resident() && self.reader.partial.ceiling != 0 {
            self.reader
                .partial
                .admit(available, resident_floor, reserve);
        }
        Ok(reload_time)
    }
}

impl RequestContext<'_> {
    pub fn evaluate(&mut self, ids: &[i32]) -> Result<()> {
        self.evaluate_chunk(ids, true)
    }
    /// Append state for an intermediate prompt batch. It cannot be scored.
    /// Use evaluate for the last prompt batch and each generated token.
    pub fn append_prefix(&mut self, ids: &[i32]) -> Result<()> {
        self.evaluate_chunk(ids, false)
    }
    /// Largest token batch the context accepts right now.
    pub fn room(&self) -> usize {
        self.batch.min(self.context - self.position)
    }

    pub fn position(&self) -> usize {
        self.position
    }

    /// Whether `rewind` can undo a `verify` pass. Compressed pages cannot be
    /// undone.
    pub fn can_rewind(&self) -> bool {
        !self
            .states
            .iter()
            .any(|s| matches!(s, Cache::Attention(c) if c.compressed()))
    }

    /// Let `rewind` undo single steps of a model with convolution layers too.
    /// It costs a small copy per step, so only measurements ask for it.
    pub fn keep_undo(&mut self) {
        self.undo_steps = true;
    }

    /// Keep the convolution rows of the next pass if `wanted`.
    fn begin_trail(&mut self, wanted: bool) {
        self.workspace.keep_trail = wanted
            && self
                .states
                .iter()
                .any(|s| matches!(s, Cache::Convolution(..)));
        self.trail_start = self.workspace.keep_trail.then_some(self.position);
    }

    /// The convolution state after `len` positions, layer by layer as the older
    /// and the newer row, if the last pass kept it.
    fn trail_rows(&self, len: usize) -> Option<impl Iterator<Item = &[f32]>> {
        let start = self.trail_start?;
        let rows = self.position.checked_sub(start)? + 2;
        let at = len.checked_sub(start).filter(|&at| at + 2 <= rows)?;
        let width = self.model.width;
        Some(
            self.workspace
                .trail
                .chunks_exact(rows * width)
                .map(move |layer| &layer[at * width..][..2 * width]),
        )
    }

    /// Drop positions at and after `len`, as if they were never evaluated.
    /// With convolution layers `len` must lie in the last pass, and that pass
    /// must be a `verify` of at most `UNDO_ROWS` tokens.
    pub fn rewind(&mut self, len: usize) -> Result<()> {
        if self.failed || len == 0 || len > self.position || !self.can_rewind() {
            return Err("cannot rewind this context".into());
        }
        let convolution = self
            .states
            .iter()
            .any(|s| matches!(s, Cache::Convolution(..)));
        let mut saved = Vec::new();
        if convolution {
            let rows = self.trail_rows(len).ok_or("cannot rewind this context")?;
            rows.for_each(|layer| saved.extend_from_slice(layer));
        }
        let mut saved = saved.as_slice();
        for state in &mut self.states {
            match state {
                Cache::Attention(cache) => {
                    cache.rewind(len).inspect_err(|_| self.failed = true)?;
                }
                Cache::Convolution(old, last) => {
                    for row in [old, last] {
                        let (values, rest) = saved.split_at(row.len());
                        row.copy_from_slice(values);
                        saved = rest;
                    }
                }
            }
        }
        // The trail describes the longer pass. One rewind per pass is enough.
        self.trail_start = None;
        if let Some(row) = self.hidden.take() {
            self.workspace.recycle(row);
        }
        self.scores.clear();
        self.position = len;
        self.record_rewind(len);
        Ok(())
    }

    /// Evaluate `ids` and return the greedy next token after every position.
    /// Appends all of them to the context; `rewind` discards rejected ones.
    pub fn verify(&mut self, ids: &[i32]) -> Result<Vec<usize>> {
        self.load_ids(ids)?;
        if let Some(row) = self.hidden.take() {
            self.workspace.recycle(row);
        }
        self.scores.clear();
        self.begin_trail(ids.len() <= UNDO_ROWS);
        let result = self
            .model
            .hidden_rows(&self.ids, &mut self.states, &mut self.workspace, ids.len())
            .and_then(|mut rows| {
                self.position += ids.len();
                let tokens = self.model.head_rows(&mut rows);
                for row in rows {
                    self.workspace.recycle(row);
                }
                tokens
            });
        self.failed |= result.is_err();
        if result.is_ok() {
            self.record_chunk();
        }
        result
    }

    fn load_ids(&mut self, ids: &[i32]) -> Result<()> {
        if self.failed {
            return Err("context stopped after a model evaluation error".into());
        }
        if ids.is_empty() || ids.len() > self.batch || ids.len() > self.context - self.position {
            return Err("token batch is empty, too large, or would exceed the context".into());
        }
        let size = self.model.tokenizer.size();
        self.ids.clear();
        for &id in ids {
            let id = usize::try_from(id)
                .ok()
                .filter(|&id| id < size)
                .ok_or("invalid input token")?;
            self.ids.push(id);
        }
        Ok(())
    }

    fn evaluate_chunk(&mut self, ids: &[i32], predict: bool) -> Result<()> {
        self.admit_repack(ids.len())?;
        self.load_ids(ids)?;
        if let Some(row) = self.hidden.take() {
            self.workspace.recycle(row);
        }
        self.scores.clear();
        // A recorded prompt needs the state at every page boundary it passes.
        let pages = self.recording && resume::passes_page(self.position, self.position + ids.len());
        self.begin_trail(pages || self.undo_steps && ids.len() <= UNDO_ROWS);
        match self
            .model
            .hidden(&self.ids, &mut self.states, &mut self.workspace, predict)
        {
            Ok(hidden) => {
                if predict {
                    self.hidden = Some(hidden);
                } else {
                    self.workspace.recycle(hidden);
                }
                self.position += ids.len();
                self.record_chunk();
                Ok(())
            }
            Err(error) => {
                // A layer may have appended some positions before failing.
                self.failed = true;
                Err(error)
            }
        }
    }

    /// With `ML2_REPACK_MIN_TOKENS`, open repacking once the prompt tokens of
    /// this request reach the threshold, then release originals as at open.
    fn admit_repack(&mut self, tokens: usize) -> Result<()> {
        if self.model.reader.repack_open {
            return Ok(());
        }
        let counted = tokens > 1 || self.position == 0;
        if self.model.reader.admit_prefill(tokens, counted) {
            let spans = self.model.plan.projection_spans();
            let model = &mut *self.model;
            model.reader.release_q4k(&spans, &mut model.pool)?;
        }
        Ok(())
    }

    /// Consume the last hidden row without materializing a second vocabulary
    /// vector. Call evaluate again before requesting another prediction.
    pub fn greedy_token(&mut self) -> Result<usize> {
        let mut hidden = self.hidden.take().ok_or("no hidden state available")?;
        let result = self.model.head(&mut hidden);
        self.workspace.recycle(hidden);
        self.failed |= result.is_err();
        result
    }

    pub fn logits(&mut self) -> Result<&[f32]> {
        let size = self.model.tokenizer.size();
        if self.hidden.is_some() {
            self.scores
                .try_reserve_exact(size)
                .map_err(|e| e.to_string())?;
        }
        if let Some(mut hidden) = self.hidden.take() {
            self.model.reader.capture = Some(std::mem::take(&mut self.scores));
            let result = self.model.head(&mut hidden);
            self.workspace.recycle(hidden);
            self.scores = self.model.reader.capture.take().unwrap_or_default();
            if let Err(error) = result {
                self.scores.clear();
                self.failed = true;
                return Err(error);
            }
        }
        if self.scores.len() != size {
            return Err("no logits available for this context".into());
        }
        Ok(&self.scores)
    }

    /// Split the counters at a token boundary without disturbing sequence state.
    pub fn take_profile(&mut self) -> Option<Phases> {
        let reader = &mut self.model.reader;
        let shares = [&reader.share, &reader.head_share];
        let timer = &mut reader.timer;
        timer.enabled.then(|| {
            let mut phases = std::mem::take(&mut timer.phases);
            phases.gpu_percent = shares.map(super::choice::Choice::kept);
            phases.gpu_ratio = shares.map(super::choice::Choice::ratio);
            phases.pool_threads = self.model.pool.threads();
            phases.pinned_workers = self.model.pool.pinned();
            phases.workers = self.model.pool.take_worker_times();
            phases
        })
    }

    pub fn worker_ids(&self) -> Vec<i32> {
        self.model.pool.worker_ids()
    }
    pub fn set_threads(&mut self, threads: usize) {
        let settings = self.model.cpu.settings();
        let threads = threads.max(1);
        if settings.threads != threads {
            self.model.set_cpu(CpuSettings {
                threads,
                ..settings
            });
        }
    }

    pub fn weight_bytes_read(&self) -> u64 {
        self.model.reader.bytes as u64
    }

    pub fn reload_bytes(&self) -> u64 {
        self.reload_bytes
    }

    pub fn reload_time(&self) -> Duration {
        self.reload_time
    }

    pub fn take_dispatch(&mut self) -> ml_tensor::dispatch::KernelProfile {
        self.model.pool.take_dispatch()
    }

    /// See `Model::relieve`.
    pub fn relieve(&mut self, bytes: u64) -> bool {
        self.model.relieve(bytes)
    }

    pub fn release_reclaimable_weights(&mut self) {
        self.model.reader.discard_resident();
    }

    pub fn kernel_settings(&self) -> String {
        let settings = self.model.cpu.settings();
        format!(
            "threads={},attention_min={},decode_split={},multi_token_kernel={}",
            self.model.pool.threads(),
            settings.attention_min,
            settings.decode_split,
            settings.multi_token_kernel
        )
    }
}

impl Drop for RequestContext<'_> {
    fn drop(&mut self) {
        self.model.reader.clear_head_scratch();
        self.model.reader.panels.persist();
    }
}
