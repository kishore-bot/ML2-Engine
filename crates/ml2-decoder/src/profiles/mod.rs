//! Streaming CPU reference for digest-verified plain text checkpoints.
mod attention;
mod audit;
mod cache;
mod choice;
mod document;
mod experts;
mod fusion;
mod gpu;
mod kernels;
mod kv;
mod loading;
use loading::{Admission, Retention, check_cancel};
pub use loading::{LoadProfile, SessionLimits};
mod math;
pub use math::MathProfile;
mod phases;
mod plan;
mod workspace;
use plan::{Attention, Ffn, Mixer, Moe, Plan};
use workspace::{BatchWorkspace, Workspace, append_angles, append_angles_at, rotate};
mod pool;
pub use phases::Phases;
pub use pool::Parallelism;
mod repack;
mod repack_cache;
mod request;
pub use request::{ExactPrefix, PREFIX_PAGE, PrefixIdentity, SavedPrefix, StateMemory};
mod residency;
use pool::Pool;
pub use request::{MAX_BATCH, RequestContext, RequestVocabulary};
mod saved;
mod smollm2;
mod stream;
#[cfg(test)]
mod synthetic;
mod unlisted;
mod verify;
use crate::Tokenizer;
pub use ml_tensor::cpu_settings::{CoreSet, CpuSelection, CpuSettings};
use ml_tensor::gguf::{Header, Span, Value};
use phases::{Timer, since};
use sha2::{Digest, Sha256};
use std::{
    fs::File,
    path::Path,
    sync::{Arc, atomic::AtomicBool},
    time::Instant,
};
use stream::Reader;
type Result<T> = std::result::Result<T, String>;
impl From<CpuSettings> for Parallelism {
    fn from(s: CpuSettings) -> Self {
        Self {
            threads: s.threads,
            pin_fast: s.core_set == CoreSet::FastCluster,
            attention_min: s.attention_min,
            split_decode: s.decode_split,
            multi_token_kernel: s.multi_token_kernel,
        }
    }
}
impl From<Parallelism> for CpuSettings {
    fn from(p: Parallelism) -> Self {
        Self {
            threads: p.threads,
            core_set: if p.pin_fast {
                CoreSet::FastCluster
            } else {
                CoreSet::OsPlacement
            },
            attention_min: p.attention_min,
            decode_split: p.split_decode,
            multi_token_kernel: p.multi_token_kernel,
        }
    }
}
enum Cache {
    Attention(kv::PagedKv),
    Convolution(Vec<f32>, Vec<f32>),
}
/// Add a per-channel bias to every row, in f32 as llama.cpp does.
fn add_bias(rows: &mut [Vec<f32>], bias: &[f32]) {
    for row in rows {
        for (x, b) in row.iter_mut().zip(bias) {
            *x += b;
        }
    }
}
fn unpack(x: u16) -> f32 {
    ml_tensor::cpu::decode_half(x.to_le_bytes())
}
/// Round a row to FP16 values, with the bits of `encode_half` and `unpack`.
fn round_halves(row: &mut [f32]) -> Result<()> {
    let mut half = [0u16; 64];
    for part in row.chunks_mut(64) {
        let half = &mut half[..part.len()];
        ml_tensor::quant::encode_halves(part, half)?;
        #[cfg(target_arch = "aarch64")]
        if part.len().is_multiple_of(4) {
            attention::unpack_row(half, part);
            continue;
        }
        for (x, &h) in part.iter_mut().zip(&*half) {
            *x = unpack(h);
        }
    }
    Ok(())
}
pub struct Model {
    load_profile: LoadProfile,
    audit: bool,
    prune_last: bool,
    file_bytes: u64,
    reader: Reader,
    pool: Pool,
    cpu: CpuSelection,
    hot: cache::Cache,
    plan: Plan,
    pub(crate) tokenizer: Arc<Tokenizer>,
    digest: String,
    arch: String,
    instruct: bool,
    /// Reply framing read from the metadata of a file outside the digest list.
    chat: Option<unlisted::Chat>,
    context: usize,
    width: usize,
    head: usize,
    rotary_inc: f32,
    eps: f32,
    eos: usize,
    /// Llama 3 frequency factors, applied to every attention layer.
    rope_factors: Option<Span>,
    /// NEOX pairing (element `j` with `j + half`). Llama pairs neighbors.
    split_rope: bool,
    /// Gemma 3 settings. None for every other family.
    gemma: Option<Gemma>,

    /// The caller's weight budget covers the file. The copy may be released
    /// under pressure or by a trim, and is read again when memory allows.
    retain_weights: bool,
    /// When the pass over one token began, until its prediction is there.
    step: Option<Instant>,
}
/// Gemma 3 settings that the shared decoder does not use.
#[derive(Clone, Copy, Debug, PartialEq)]
struct Gemma {
    /// Keys more than `window` positions back are masked on local layers.
    window: usize,
    /// Applied to each embedding row, never to the output head.
    embed_scale: f32,
    /// Rotary increment of local layers, from `rope.freq_base_swa` (10000 if absent).
    local_inc: f32,
    /// Position scale of global layers: 1 / `rope.scaling.factor`, or 1.
    global_scale: f32,
}

// Range-reduced exponential for SwiGLU. Match the polynomial coefficients
// of ggml-cpu vec.cpp so small errors do not move Q8_K rounding boundaries.
fn gate_exp(x: f32) -> f32 {
    if !GATE_RANGE.contains(&x) {
        return far_exp(x);
    }
    gate_exp_core(x)
}

/// Out of line: inlined, LLVM calls `expf` for every lane of a vectorized
/// loop, although almost no gate is this large.
#[cold]
#[inline(never)]
fn far_exp(x: f32) -> f32 {
    x.exp()
}

const GATE_RANGE: std::ops::RangeInclusive<f32> = -86.0..=86.0;

/// `gate_exp` inside `GATE_RANGE`, without branches so loops over it vectorize.
#[inline(always)]
fn gate_exp_core(x: f32) -> f32 {
    let n = (x * std::f32::consts::LOG2_E).round_ties_even();
    let r = (-n).mul_add(
        f32::from_bits(0x35bfbe8e),
        (-n).mul_add(f32::from_bits(0x3f317200), x),
    );
    let power = f32::from_bits((127i32.wrapping_add(n as i32) as u32) << 23);
    let square = r * r;
    let high = f32::from_bits(0x3c072010).mul_add(r, f32::from_bits(0x3d2b9f17));
    let middle = f32::from_bits(0x3e2aaf33).mul_add(r, f32::from_bits(0x3efffedb));
    let poly = high
        .mul_add(square, middle)
        .mul_add(square, r * f32::from_bits(0x3f7ffff6));
    power.mul_add(poly, power)
}
#[inline]
fn norm_scale(x: &[f32], eps: f32) -> f32 {
    ((x.iter().map(|v| f64::from(v * v)).sum::<f64>() / x.len() as f64) as f32 + eps)
        .sqrt()
        .recip()
}

// Keep the residual intact. Write the normalized activation directly to its
// destination, preserving the ordered f64 reduction and both f32 multiplies.
fn norm_rows(src: &[Vec<f32>], dst: &mut [Vec<f32>], w: &[f32], eps: f32) -> Result<()> {
    if src.len() != dst.len() || w.is_empty() {
        return Err("invalid normalization shape".into());
    }
    for (x, z) in src.iter().zip(dst) {
        if x.len() != w.len() || z.len() != w.len() {
            return Err("normalization width mismatch".into());
        }
        kernels::rms(Some(x), z, w, eps);
    }
    Ok(())
}

fn norm(x: &mut [f32], w: &[f32], eps: f32) {
    kernels::rms(None, x, w, eps);
}
impl Model {
    pub fn open(path: &Path, tile: usize) -> Result<Self> {
        Self::open_if_verified(path, tile)?.ok_or_else(|| "unverified streaming checkpoint".into())
    }
    pub(crate) fn open_if_verified(path: &Path, tile: usize) -> Result<Option<Self>> {
        Self::load(path, tile, 0)
    }
    /// Like [`Self::open_with_weight_budget`] with the given CPU settings,
    /// taken as they are. No environment variable is read unless the caller
    /// applied [`CpuSelection::with_env_overrides`].
    pub fn open_with_cpu(
        path: &Path,
        tile: usize,
        budget: usize,
        cpu: impl Into<CpuSelection>,
    ) -> Result<Self> {
        Self::load_with(path, tile, budget, cpu.into())?
            .ok_or_else(|| "unverified streaming checkpoint".into())
    }
    /// Retain a verified checkpoint when both the caller budget and free RAM
    /// allow it. A failed reservation keeps the original two-tile path.
    pub fn open_with_weight_budget(path: &Path, tile: usize, budget: usize) -> Result<Self> {
        Self::load(path, tile, budget)?.ok_or_else(|| "unverified streaming checkpoint".into())
    }
    /// The entry points without a settings argument: fixed defaults, with the
    /// environment variables as overrides.
    pub(crate) fn load(path: &Path, tile: usize, budget: usize) -> Result<Option<Self>> {
        let cpu = CpuSelection::default().with_env_overrides()?;
        Self::load_with(path, tile, budget, cpu)
    }
    pub(crate) fn load_with(
        path: &Path,
        tile: usize,
        budget: usize,
        cpu: CpuSelection,
    ) -> Result<Option<Self>> {
        Self::load_checked(
            path,
            tile,
            Admission::Budget(budget),
            cpu,
            &AtomicBool::new(false),
        )
    }
    fn load_checked(
        path: &Path,
        tile: usize,
        admission: Admission,
        cpu: CpuSelection,
        cancel: &AtomicBool,
    ) -> Result<Option<Self>> {
        let start = Instant::now();
        check_cancel(cancel)?;
        if !(stream::PAGE..=8 << 20).contains(&tile) {
            return Err("tile must be 64 KiB to 8 MiB".into());
        }
        let mut file = File::open(path).map_err(|e| e.to_string())?;
        let size = file.metadata().map_err(|e| e.to_string())?.len();
        if size == 0 {
            return Ok(None);
        }
        if size > loading::MAX_SIZE {
            return Err("model file is larger than 8 GiB".into());
        }
        let mut profile = LoadProfile {
            file_open: start.elapsed(),
            ..Default::default()
        };
        let retention = Instant::now();
        let mut prefix = Vec::new();
        let size = usize::try_from(size).map_err(|_| "oversize model")?;
        let limits = match &admission {
            Admission::Session { limits, .. } => Some(*limits),
            Admission::Budget(_) => None,
        };
        let available = crate::resources::available_memory();
        let mut decision = admission.plan(size, tile, cpu.settings().threads, available)?;
        if decision == Retention::Resident && prefix.try_reserve_exact(size).is_err() {
            decision = Retention::Retry("reservation_failed");
        }
        profile.retention_reason = decision.reason();
        let mut retain = decision == Retention::Resident;
        let keep = if retain {
            size
        } else {
            let header = size.min(loading::HEADER);
            prefix
                .try_reserve_exact(header)
                .map_err(|e| e.to_string())?;
            header
        };
        profile.retention = retention.elapsed();
        let threads = cpu.settings().threads;
        #[cfg(unix)]
        let blocks = retain && threads > 1 && !crate::ablation::disabled("resident");
        #[cfg(not(unix))]
        let blocks = false;
        let mut early = None;
        let (hash, pages) = if blocks {
            #[cfg(unix)]
            {
                let pages = std::thread::scope(|scope| {
                    // The speculative prefix read can overlap the first weight
                    // pages. Large resident checkpoints parse the verified
                    // allocation below, keeping a single pass over the file.
                    let tokenizer = (size as u64 <= 4 << 30)
                        .then(|| {
                            std::thread::Builder::new()
                                .name("ml2-words".into())
                                .spawn_scoped(scope, || verify::early_tokenizer(&file, size))
                                .ok()
                        })
                        .flatten();
                    let pages = verify::read_blocks(
                        &file,
                        size,
                        verify::cached(size, available),
                        &mut prefix,
                        loading::threads(threads),
                        cancel,
                        &mut profile,
                    );
                    early = tokenizer.and_then(|t| t.join().ok()).flatten();
                    pages
                })?;
                (None, pages)
            }
            #[cfg(not(unix))]
            unreachable!()
        } else {
            let (hash, pages) = verify::read(
                &mut file,
                size,
                keep,
                &mut prefix,
                threads,
                cancel,
                &mut profile,
            )?;
            (Some(hash), pages)
        };
        if file.metadata().map_err(|e| e.to_string())?.len() != size as u64 {
            return Err("checkpoint length changed during verification".into());
        }
        check_cancel(cancel)?;
        let finalize = Instant::now();
        let arch = Header::parse(&prefix).ok().and_then(|header| {
            match header.metadata().get("general.architecture") {
                Some(Value::Text(name)) => Some(name.to_string()),
                _ => None,
            }
        });
        let digest = loading::name(&pages, size as u64, arch.as_deref(), || {
            let hash = hash.unwrap_or_else(|| Sha256::new_with_prefix(&prefix));
            loading::hex(hash.finalize())
        });
        profile.file_hash += finalize.elapsed();
        let listed = loading::identify(&digest, size as u64)?;
        let parse = Instant::now();
        let header = match Header::parse(&prefix) {
            Ok(header) => header,
            Err(_) if listed.is_none() => return Ok(None),
            Err(error) => return Err(error.into()),
        };
        let Some(arch) = listed.or_else(|| unlisted::arch(header.metadata())) else {
            return Ok(None);
        };
        let spans = header.index(size)?;
        let m = header.metadata();
        let uint = |key: &str| match m.get(key) {
            Some(Value::Uint(n)) => Ok(*n as usize),
            _ => Err("missing integer"),
        };
        let float = |key: &str| match m.get(key) {
            Some(Value::Float(v)) => Ok(*v),
            _ => Err("missing float"),
        };
        if !matches!(m.get("general.architecture"), Some(Value::Text(name)) if *name == arch) {
            return Err("checkpoint architecture mismatch".into());
        }
        let width = uint(&format!("{arch}.embedding_length"))?;
        let head = if matches!(arch, "qwen3" | "gemma3") {
            uint(&format!("{arch}.attention.key_length"))?
        } else {
            width
                .checked_div(uint(&format!("{arch}.attention.head_count"))?)
                .ok_or("zero attention head count")?
        };
        check_cancel(cancel)?;
        // Only if it came from exactly the bytes that were verified.
        let tokenizer = match early.filter(|(bytes, _)| prefix.starts_with(bytes)) {
            Some((_, tokenizer)) => tokenizer,
            None => Tokenizer::load(&header)?,
        };
        let blocks = uint(&format!("{arch}.block_count"))?;
        let tensors = spans.len();
        if listed.is_none() {
            unlisted::metadata(
                m,
                &header.opaque_keys(),
                arch,
                (width, head),
                blocks,
                tensors,
            )?;
        }
        // Only a file outside the digest list may carry its own output head.
        let output = spans.get("output.weight").copied();
        // Expert settings are required for `lfm2moe` and absent otherwise.
        let moe = (arch == "lfm2moe")
            .then(|| -> Result<Moe> {
                Ok(Moe {
                    leading: uint(&format!("{arch}.leading_dense_block_count"))?,
                    count: uint(&format!("{arch}.expert_count"))?,
                    used: uint(&format!("{arch}.expert_used_count"))?,
                    hidden: uint(&format!("{arch}.expert_feed_forward_length"))?,
                })
            })
            .transpose()?;
        let mut plan = Plan::compile(spans, arch, blocks, head, moe)?;
        let rope_factors = plan.rope_freqs;
        let gemma = (arch == "gemma3")
            .then(|| -> Result<Gemma> {
                let global_scale = match m.get("gemma3.rope.scaling.factor") {
                    Some(Value::Float(factor)) => 1. / factor,
                    _ => 1.,
                };
                let base = match m.get("gemma3.rope.freq_base_swa") {
                    Some(Value::Float(base)) => *base,
                    _ => 10000.,
                };
                Ok(Gemma {
                    window: uint("gemma3.attention.sliding_window")?,
                    embed_scale: (width as f32).sqrt(),
                    local_inc: base.powf(-2. / head as f32),
                    global_scale,
                })
            })
            .transpose()?;
        let mut chat = None;
        let instruct = if listed.is_none() {
            if let Some(output) = output {
                plan.head = output;
            }
            unlisted::shapes(&plan, tensors, width, head, tokenizer.size())?;
            if uint("tokenizer.ggml.eos_token_id")? >= tokenizer.size() {
                return Err("special token outside the vocabulary".into());
            }
            // The request template is ChatML. Require the file to say so.
            chat = unlisted::chat(m, &tokenizer)?;
            chat.is_some()
        } else {
            digest != "f4ef55b8a42ef4df4b1a53e6007a4c707019b18eb23e42d3d9f163ea12c33eff"
        };
        profile.parse = parse.elapsed();
        check_cancel(cancel)?;
        let setup = Instant::now();
        let mut reader = Reader::verified(file, tile, size, pages)?;
        reader
            .panels
            .set_cache(repack_cache::RepackCache::from_env(&digest, size as u64));
        let create = Instant::now();
        let pool = Pool::new(cpu.settings().into());
        profile.pool_creation = create.elapsed();
        profile.pool_setup = setup.elapsed();
        let mut model = Self {
            load_profile: profile,
            prune_last: cfg!(target_arch = "aarch64")
                && std::env::var("ML2_LAST_ONLY").as_deref() == Ok("1"),
            audit: std::env::var("ML2_TRACE_LAYERS").as_deref() == Ok("1"),
            reader,
            pool,
            cpu,
            file_bytes: size as u64,
            hot: cache::Cache::new(tile.min(1 << 20)),
            plan,
            tokenizer: Arc::new(tokenizer),
            arch: arch.into(),
            instruct,
            chat,
            digest,
            context: uint(&format!("{arch}.context_length"))?.min(8192),
            width,
            head,
            rotary_inc: float(&format!("{arch}.rope.freq_base"))?.powf(-2. / head as f32),
            eps: float(&format!("{arch}.attention.layer_norm_rms_epsilon"))?,
            eos: uint("tokenizer.ggml.eos_token_id")?,
            rope_factors,
            // Llama pairs neighbors. The other families here use NEOX pairing.
            split_rope: arch != "llama",
            gemma,

            retain_weights: decision != Retention::Stream,
            step: None,
        };
        check_cancel(cancel)?;
        let retention = Instant::now();
        // The size was not on the list, so admission could not price the
        // request. Now that the layer plan is known, keep the copy only if a
        // full session still fits beside it.
        if retain
            && let Some(limits) = limits
            && !loading::known_size(size as u64)
        {
            let context = limits.context.min(model.context);
            // The copy is already in memory, so the free memory excludes it.
            let fits = model
                .request_workspace(context, limits.batch.min(context))
                .ok()
                .zip(crate::resources::available_memory())
                .is_some_and(|(work, free)| loading::session_fits(work, limits.reserve, free));
            if !fits {
                retain = false;
                model.load_profile.retention_reason = "insufficient_memory";
            }
        }
        if retain {
            model.load_profile.retained_bytes = prefix.len() as u64;
            model.reader.resident = prefix;
        } else {
            drop(prefix);
        }
        model.load_profile.retention += retention.elapsed();
        model.load_profile.total = start.elapsed();
        Ok(Some(model))
    }
    pub fn load_profile(&self) -> LoadProfile {
        self.load_profile
    }
    /// SHA-256 of the loaded file if it is listed. For any other file, the
    /// SHA-256 of the SHA-256 digests of its 64 KiB pages.
    pub fn model_sha256(&self) -> &str {
        &self.digest
    }

    /// Whether this model currently holds a copy of the complete weight file.
    pub fn weights_resident(&self) -> bool {
        !self.reader.resident.is_empty()
    }

    /// Whether experts are read from the file, as far as they are not cached.
    /// A larger prompt batch then reads each of them fewer times.
    pub fn streams_experts(&self) -> bool {
        !self.weights_resident()
            && (self.plan.blocks.iter()).any(|b| matches!(b.ffn, Ffn::Experts(_)))
    }

    /// Running hash of every scored vocabulary row in the latest generation.
    pub fn generation_logits_hash(&self) -> Option<u64> {
        self.reader
            .timer
            .enabled
            .then_some(self.reader.timer.phases.logits_hash)
    }

    fn tensor(&mut self, span: Span) -> Result<Arc<[f32]>> {
        self.hot.load(&mut self.reader, span)
    }
    fn linear(&mut self, s: Span, x: &[Vec<f32>], out: &mut [Vec<f32>]) -> Result<()> {
        for row in out.iter_mut() {
            row.resize(s.rows, 0.);
        }
        self.reader
            .project_batch(&mut self.pool, s, x, out, |_, value| value)
    }
    fn residual(&mut self, s: Span, input: &[Vec<f32>], x: &mut [Vec<f32>]) -> Result<()> {
        self.reader
            .project_batch(&mut self.pool, s, input, x, |a, b| a + b)
    }
    /// Output projection plus residual. Gemma 3 normalizes the projection first.
    fn residual_normed(
        &mut self,
        out: Span,
        post: Span,
        input: &[Vec<f32>],
        x: &mut [Vec<f32>],
    ) -> Result<()> {
        let mut y = vec![vec![0.; self.width]; input.len()];
        self.linear(out, input, &mut y)?;
        let weights = self.tensor(post)?;
        for (row, dst) in y.iter_mut().zip(x.iter_mut()) {
            norm(row, &weights, self.eps);
            for (d, s) in dst.iter_mut().zip(row.iter()) {
                *d += *s;
            }
        }
        Ok(())
    }
    #[allow(clippy::too_many_arguments)]
    fn attend(
        &mut self,
        (layer_index, layer): (usize, Attention),
        post: Option<Span>,
        z: &[Vec<f32>],
        cache: &mut kv::PagedKv,
        scratch: &mut Workspace,
        x: &mut [Vec<f32>],
        first: usize,
    ) -> Result<()> {
        let Workspace {
            projection: queries,
            keys,
            values,
            angles: rotations,
            local_angles,
            outputs,
        } = scratch;
        let qkv_start = self.reader.timer.start();
        // Only the final layer can leave queries unevaluated. Keys and values
        // always include every position, including intermediate prompt chunks.
        if first > 0 {
            self.linear(layer.key, z, keys)?;
            self.linear(layer.value, z, values)?;
            if first < z.len() {
                self.linear(layer.query, &z[first..], &mut queries[first..])?;
            }
        } else {
            self.reader.project_qkv(
                &mut self.pool,
                [layer.query, layer.key, layer.value],
                z,
                [queries, keys, values],
            )?;
        }
        // Qwen2 adds a bias to each projection. Queries before `first` are
        // not computed, so only the rows that are used take the bias.
        if let Some([bq, bk, bv]) = layer.bias {
            let (bq, bk, bv) = (self.tensor(bq)?, self.tensor(bk)?, self.tensor(bv)?);
            add_bias(keys, &bk);
            add_bias(values, &bv);
            add_bias(&mut queries[first..], &bq);
        }
        if self.audit && layer_index == 0 {
            let last = z.len() - 1;
            audit::row(0, "query", &queries[last])?;
            audit::row(0, "key", &keys[last])?;
            audit::row(0, "value", &values[last])?;
        }
        if let Some(t) = qkv_start {
            let m = &mut self.reader.timer.phases.math;
            m.qkv += t.elapsed();
            m.projection(layer.key, z.len());
            m.projection(layer.value, z.len());
            m.projection(layer.query, z.len() - first);
            m.skip(layer.query, first);
            m.skip(layer.output, first);
            m.attention(
                cache.len() + z.len(),
                z.len(),
                z.len() - first,
                layer.query.rows / self.head,
                self.head,
            );
        }
        let started = self.reader.timer.start();
        let width = layer.key.rows;
        let (qw, kw) = match layer.norms {
            Some((q, k)) => (Some(self.tensor(q)?), Some(self.tensor(k)?)),
            None => (None, None),
        };
        // Every attention layer has the same positions, head size and RoPE
        // increment. prepare() invalidates the table at the next batch.
        if crate::ablation::disabled("rope") {
            rotations.clear();
        }
        if rotations.is_empty() {
            let factors = match self.rope_factors {
                Some(s) => Some(self.tensor(s)?),
                None => None,
            };
            // Gemma 3 global layers scale positions; local layers use their own base.
            let (global_scale, local_inc) = match self.gemma {
                Some(g) => (g.global_scale, Some(g.local_inc)),
                None => (1., None),
            };
            local_angles.clear();
            for pos in cache.len()..cache.len() + queries.len() {
                append_angles_at(
                    rotations,
                    self.head,
                    pos as f32 * global_scale,
                    self.rotary_inc,
                    factors.as_deref(),
                );
                if let Some(inc) = local_inc {
                    append_angles(local_angles, self.head, pos, inc, None);
                }
            }
        }
        // Positions are independent until the cache takes them in order.
        let (eps, half, ggml, split) = (
            self.eps,
            self.head / 2,
            self.reader.ggml_repack,
            self.split_rope,
        );
        let (qw, kw) = (qw.as_deref(), kw.as_deref());
        let angles: &[(f32, f32)] = if layer.local {
            &local_angles[..]
        } else {
            &rotations[..]
        };
        let mut rows: Vec<_> = queries.iter_mut().zip(keys.iter_mut()).collect();
        let parallel = rows.len() > 1;
        self.pool.for_each(parallel, &mut rows, |i, (q, k)| {
            let angles = &angles[i * half..(i + 1) * half];
            if i >= first {
                rotate(q, qw, eps, angles, ggml, split);
                round_halves(q)?;
            }
            rotate(k, kw, eps, angles, ggml, split);
            Ok(())
        })?;
        drop(rows);
        cache.push_rows(&mut self.pool, keys, values)?;
        self.reader.timer.phases.kv += since(started);
        if first == z.len() {
            return Ok(());
        }
        // prefill derives each query's position from cache.len()-queries.len().
        let queries = &queries[first..];
        let outputs = &mut outputs[first..];
        let started = self.reader.timer.start();
        // Cost grows with both, and a small job does not repay waking workers.
        // Where decode keeps them busy anyway, it does much sooner: on SM7635
        // a reply to 177 tokens ran 8% faster, the same from 1 to 128.
        let config = self.pool.config;
        let least = if config.split_decode {
            config.attention_min.min(32)
        } else {
            config.attention_min
        };
        let parallel = queries.len() * cache.len() >= least;
        if crate::ablation::disabled("scratch") {
            for row in outputs.iter_mut() {
                *row = Vec::new();
            }
        }
        cache.profile(started.is_some());
        let threads = match self.gemma {
            // Every Gemma 3 layer uses the windowed kernel. Global layers have
            // no window. Its head sizes are not the SIMD kernels' sizes.
            Some(gemma) => {
                let window = if layer.local {
                    gemma.window
                } else {
                    usize::MAX
                };
                attention::windowed(
                    queries,
                    cache,
                    self.head,
                    width,
                    window,
                    if parallel { Some(&mut self.pool) } else { None },
                    outputs,
                )?
            }
            None => attention::prefill(
                queries,
                cache,
                self.head,
                width,
                &mut self.pool,
                parallel,
                outputs,
            )?,
        };
        if started.is_some() {
            Timer::threads(&mut self.reader.timer.phases.attention_calls, threads);
            self.reader.timer.phases.attention += since(started);
            cache.finish_profile(&mut self.reader.timer.phases);
        }
        let start = self.reader.timer.start();
        match post {
            Some(post) => self.residual_normed(layer.output, post, outputs, &mut x[first..])?,
            None => self.residual(layer.output, outputs, &mut x[first..])?,
        }
        if let Some(t) = start {
            let m = &mut self.reader.timer.phases.math;
            m.attention_output += t.elapsed();
            m.projection(layer.output, z.len() - first);
        }
        Ok(())
    }
    /// Replace the prefill workers. Outputs are bit-identical for every setting.
    pub fn set_parallelism(&mut self, config: Parallelism) {
        self.set_cpu(CpuSettings::from(config));
    }
    /// The same, keeping the reasons for telemetry.
    pub fn set_cpu(&mut self, cpu: impl Into<CpuSelection>) {
        let cpu = cpu.into();
        let settings = cpu.settings();
        self.cpu = cpu;
        let config = Parallelism::from(settings);
        if config.threads <= self.pool.capacity() && config.pin_fast == self.pool.config.pin_fast {
            self.pool.activate(config);
        } else {
            let mut timing = self
                .pool
                .timing
                .is_some()
                .then(|| self.pool.take_worker_times());
            let dispatch = self.pool.take_dispatch();
            let start = timing.as_ref().map(|_| Instant::now());
            self.pool = Pool::new(config);
            if let (Some(t), Some(start)) = (&mut timing, start) {
                t.rebuilds += 1;
                t.rebuild_time += start.elapsed();
            }
            self.pool.merge_dispatch(&dispatch);
            self.pool.timing = timing;
        }
    }
    /// The CPU settings in use and why each was chosen.
    pub fn cpu_selection(&self) -> &CpuSelection {
        &self.cpu
    }
    /// Configured ARM experiments and detected L1 capacity.
    pub fn arm_config(&self) -> (bool, bool, bool, Option<usize>) {
        let flags = ml_tensor::quant::ArmTiles::current();
        (
            flags.decode,
            flags.gemm,
            self.pool.cache_sizing,
            self.pool.l1_bytes,
        )
    }

    /// Collect a prefill breakdown for later requests. Off by default.
    pub fn enable_phase_timing(&mut self) {
        self.reader.timer.enabled = true;
        self.pool.timing = Some(Default::default());
    }
    /// Use reference-style x86 Q4_K 8x8 GEMM for verified SmolLM2 and LFM2.5.
    /// This deliberately makes results depend on prompt batch boundaries.
    pub fn set_ggml_repack(&mut self, enabled: bool) -> Result<()> {
        #[cfg(target_arch = "x86_64")]
        let supported = (self.model_sha256()
            == "2e8040ceae7815abe0dcb3540b9995eaa1fa0d2ca9e797d0a635ae4433c68c2d"
            || self.model_sha256()
                == "b1b3de114215d9507409a662a501a631095a479a419584e8a2ded6304b19b4f5")
            && is_x86_feature_detected!("avx2")
            && is_x86_feature_detected!("fma");
        #[cfg(not(target_arch = "x86_64"))]
        let supported = false;
        if enabled && !supported {
            return Err(
                "ggml Q4_K repacking requires verified SmolLM2 or LFM2.5-1.2B Q4_K_M and x86 AVX2/FMA".into(),
            );
        }
        self.reader.ggml_repack = enabled;
        Ok(())
    }
    pub fn phase_timing_enabled(&self) -> bool {
        self.reader.timer.enabled
    }
    pub fn disable_phase_timing(&mut self) {
        self.reader.timer.enabled = false;
        self.pool.timing = None;
    }
    fn hidden(
        &mut self,
        ids: &[usize],
        states: &mut [Cache],
        workspace: &mut BatchWorkspace,
        predict: bool,
    ) -> Result<Vec<f32>> {
        self.forward(ids, states, workspace, usize::from(predict))?;
        workspace.x.pop().ok_or_else(|| "empty batch".into())
    }

    /// Hidden rows of the last `score` positions, in order. Used to verify
    /// speculative drafts; hand each row back to the workspace when done.
    fn hidden_rows(
        &mut self,
        ids: &[usize],
        states: &mut [Cache],
        workspace: &mut BatchWorkspace,
        score: usize,
    ) -> Result<Vec<Vec<f32>>> {
        if score == 0 || score > ids.len() {
            return Err("invalid scored row count".into());
        }
        self.forward(ids, states, workspace, score)?;
        Ok(workspace.x.split_off(ids.len() - score))
    }

    /// Set the threads of the next pass and its prediction. One token is limited by
    /// how fast the weights are read, so it may do without some of them. Returns
    /// the threads it could use, or 1 if it cannot share its work.
    fn narrow(&mut self, one: bool) -> usize {
        let full = self.cpu.settings().threads.clamp(1, self.pool.capacity());
        let shared = one && self.pool.config.split_decode;
        let less = if !shared {
            0
        } else if self.reader.trying() {
            self.reader.less.kept()
        } else {
            // Two threads always stay.
            self.reader.less.next(if full > 2 { full } else { 1 })
        };
        let threads = full - less.min(full.saturating_sub(2));
        if self.pool.threads() != threads {
            self.pool.activate(Parallelism {
                threads,
                ..self.pool.config
            });
        }
        if shared { full } else { 1 }
    }

    /// Run every layer, appending all positions to the caches. Only the last
    /// `score` rows are carried through the final layer's FFN. They are left
    /// at the end of `workspace.x`.
    fn forward(
        &mut self,
        ids: &[usize],
        states: &mut [Cache],
        workspace: &mut BatchWorkspace,
        score: usize,
    ) -> Result<()> {
        self.step = None;
        let threads = self.narrow(ids.len() == 1);
        if ids.len() == 1 {
            self.step = Some(Instant::now());
            self.reader.start_token(threads);
        }
        let result = self.layers(ids, states, workspace, score);
        // Also after an error, or the GPU would wait for the rest.
        self.reader.end_token();
        result
    }

    fn layers(
        &mut self,
        ids: &[usize],
        states: &mut [Cache],
        workspace: &mut BatchWorkspace,
        score: usize,
    ) -> Result<()> {
        let _graph = self.pool.graph();
        let available = workspace.memory.available();
        // The full copy can only go as a whole. The partial one then takes
        // over within this request, as far as memory allows.
        if available.unwrap_or(0) < (512 << 20)
            && (self.weights_resident() || self.reader.panels.bytes() != 0)
        {
            self.reader.discard_resident();
        }
        if available.unwrap_or(0) < (512 << 20) {
            self.reader.drop_screen();
        }
        let grow = !self.weights_resident();
        self.reader.partial.pressure(available, grow);
        self.reader.partial.pass();
        self.reader.panels.pressure(available);
        self.reader.sync_release();
        self.hot.pressure(available);
        let emb = self.plan.embedding;
        if self.reader.timer.enabled {
            let reused = workspace.x.len().min(ids.len());
            let p = &mut self.reader.timer.phases;
            p.scratch_reused_rows += reused as u64;
            p.scratch_new_rows += (ids.len() - reused) as u64;
            p.activation_copy_bytes += (ids.len() * self.width * size_of::<f32>()) as u64;
        }
        workspace.prepare(
            ids.len(),
            self.width,
            self.plan.projection_rows,
            self.plan.kv_rows,
            self.head,
        );
        let BatchWorkspace {
            x,
            z,
            scratch,
            keep_trail,
            trail,
            ..
        } = workspace;
        trail.clear();
        let start = self.reader.timer.start();
        for (&id, row) in ids.iter().zip(x.iter_mut()) {
            self.reader
                .rows(emb, id, 1, |_, src| row.copy_from_slice(src))?;
            if let Some(gemma) = self.gemma {
                row.iter_mut().for_each(|v| *v *= gemma.embed_scale);
            }
        }
        if let Some(t) = start {
            let m = &mut self.reader.timer.phases.math;
            m.batches += 1;
            m.tokens += ids.len() as u64;
            m.embedding += t.elapsed();
        }
        let allow_prune = self.prune_last && !self.audit && !self.reader.ggml_repack;
        if self.audit {
            audit::row(0, "input", &x[ids.len() - 1])?;
        }
        for (i, state) in states.iter_mut().enumerate() {
            let layer = self.plan.blocks[i];
            let final_layer = i + 1 == self.plan.blocks.len();
            let first = if final_layer && allow_prune {
                ids.len() - score
            } else {
                0
            };
            let start = self.reader.timer.start();
            let weights = self.tensor(layer.norm)?;
            norm_rows(x, z, &weights, self.eps)?;
            self.reader.timer.phases.math.normalization += since(start);
            if self.audit {
                audit::row(i, "mixer_norm", &z[ids.len() - 1])?;
            }
            match (layer.mixer, state) {
                (
                    Mixer::Convolution {
                        input,
                        kernel,
                        output,
                    },
                    Cache::Convolution(old, last),
                ) => {
                    let start = self.reader.timer.start();
                    let projected = &mut scratch.projection;
                    self.linear(input, z, projected)?;
                    if self.audit {
                        audit::row(i, "conv_input", &projected[ids.len() - 1])?;
                    }
                    let kernel = self.tensor(kernel)?;
                    if *keep_trail {
                        trail.extend_from_slice(old);
                        trail.extend_from_slice(last);
                    }
                    for (row, abc) in z.iter_mut().zip(projected) {
                        kernels::conv3(abc, &kernel, old, last, row)?;
                        if *keep_trail {
                            trail.extend_from_slice(last);
                        }
                    }
                    if first < ids.len() {
                        self.residual(output, &z[first..], &mut x[first..])?;
                    }
                    if let Some(t) = start {
                        let m = &mut self.reader.timer.phases.math;
                        m.convolution += t.elapsed();
                        m.projection(input, ids.len());
                        m.projection(output, ids.len() - first);
                        m.skip(output, first);
                    }
                }
                (Mixer::Attention(a), Cache::Attention(cache)) => {
                    self.attend((i, a), layer.post_mixer, z, cache, scratch, x, first)?;
                    if self.audit {
                        audit::row(i, "attention", &scratch.outputs[ids.len() - 1])?;
                    }
                }
                _ => return Err("layer cache mismatch".into()),
            }
            if self.audit {
                audit::row(i, "mixer", &x[ids.len() - 1])?;
            }
            // The final FFN has no recurrent state. Once the final mixer has
            // appended all positions, only the last row reaches the head.
            if first == ids.len() {
                if self.reader.timer.enabled {
                    let m = &mut self.reader.timer.phases.math;
                    // The reference already computes only one final FFN row.
                    m.skipped_ffn_rows += 1;
                    for span in layer.ffn.dense_spans() {
                        m.skip(span, 1);
                    }
                }
                break;
            }
            let first = if final_layer {
                ids.len() - score.max(1)
            } else {
                0
            };
            let x = &mut x[first..];
            let z = &mut z[first..];
            let start = self.reader.timer.start();
            let weights = self.tensor(layer.ffn_norm)?;
            norm_rows(x, z, &weights, self.eps)?;
            self.reader.timer.phases.math.normalization += since(start);
            let started = self.reader.timer.start();
            let gate = &mut scratch.projection[first..];
            if self.audit {
                audit::row(i, "ffn_norm", &z[z.len() - 1])?;
            }
            match layer.ffn {
                Ffn::Dense { gate: g, up, down } => match layer.post_ffn {
                    // Gemma 3 normalizes the feed-forward output before the add.
                    Some(post) => {
                        self.feed_forward(g, up, z, gate)?;
                        self.residual_normed(down, post, gate, x)?;
                    }
                    None => self.feed_forward_residual([g, up, down], z, gate, x)?,
                },
                Ffn::Experts(experts) => self.expert_residual(experts, z, x)?,
            }
            if let Some(t) = started {
                let m = &mut self.reader.timer.phases.math;
                m.feed_forward += t.elapsed();
                for span in layer.ffn.dense_spans() {
                    m.projection(span, z.len());
                }
            }
            if self.audit {
                audit::row(i, "swiglu", &gate[gate.len() - 1])?;
                audit::row(i, "ffn", &x[x.len() - 1])?;
            }
        }
        Ok(())
    }

    /// Greedy token for each row, with the same norm and ordered tie rule as
    /// `head`. One pass over the output matrix serves every row.
    fn head_rows(&mut self, rows: &mut [Vec<f32>]) -> Result<Vec<usize>> {
        for x in rows.iter_mut() {
            norm(x, &self.tensor(self.plan.output_norm)?, self.eps);
        }
        let head = self.plan.head;
        let started = self.reader.timer.start();
        let best =
            ml_tensor::dispatch::with_head(|| self.reader.argmax_rows(&mut self.pool, head, rows))?;
        self.reader.timer.phases.head += since(started);
        best.into_iter()
            .map(|(score, id)| {
                if score.is_finite() {
                    Ok(id)
                } else {
                    Err("invalid logits".into())
                }
            })
            .collect()
    }

    fn head(&mut self, x: &mut Vec<f32>) -> Result<usize> {
        let start = self.reader.timer.start();
        norm(x, &self.tensor(self.plan.output_norm)?, self.eps);
        if let Some(t) = start {
            self.reader.timer.phases.math.normalization += t.elapsed();
            self.reader.timer.phases.math.projection(self.plan.head, 1);
        }
        let emb = self.plan.head;

        let started = self.reader.timer.start();
        let mut hash = self.reader.timer.phases.logits_hash;
        let best = ml_tensor::dispatch::with_head(|| {
            self.reader.argmax(
                &mut self.pool,
                emb,
                x,
                started.is_some().then_some(&mut hash),
            )
        })?;
        self.reader.timer.phases.logits_hash = hash;
        self.reader.timer.phases.head += since(started);
        if !best.0.is_finite() {
            return Err("invalid logits".into());
        }
        if self.audit {
            audit::head(&mut self.reader, emb, x, best)?;
        }
        if let Some(begun) = self.step.take() {
            self.reader.end_step(begun.elapsed());
        }
        Ok(best.1)
    }
    /// Restrict the decoded tensor cache. Shrinks apply immediately and growth
    /// remains subject to the available-memory check at each execution step.
    /// Zero also releases retained weights until a later request reads them.
    pub fn set_cache_budget(&mut self, bytes: u64) {
        if bytes == 0 {
            self.reader.discard_resident();
        }
        self.set_hot_budget(bytes);
    }

    /// The same limit for decoded tensors, leaving retained weights alone.
    pub(crate) fn set_hot_budget(&mut self, bytes: u64) {
        self.hot
            .set_budget(usize::try_from(bytes).unwrap_or(usize::MAX));
    }
    fn fresh_state(&self, positions: usize, batch: usize) -> Result<Vec<Cache>> {
        self.plan
            .blocks
            .iter()
            .map(|layer| {
                Ok(match layer.mixer {
                    Mixer::Convolution { .. } => {
                        Cache::Convolution(vec![0.; self.width], vec![0.; self.width])
                    }
                    Mixer::Attention(a) => {
                        // The windowed Gemma kernel reads FP16 rows only.
                        let cache = match self.gemma {
                            Some(_) => kv::PagedKv::with_bits(a.key.rows, positions, 16, batch)?,
                            None => kv::PagedKv::new(a.key.rows, positions, batch)?,
                        };
                        Cache::Attention(attention::arrange(cache, self.head))
                    }
                })
            })
            .collect()
    }

    fn sequence_bytes(&self, positions: usize, batch: usize) -> Result<(u64, u64)> {
        let width = self.width as u128;
        let mut state = self.plan.blocks.len() as u128 * size_of::<Cache>() as u128;
        let mut transient = 0;
        for layer in &self.plan.blocks {
            let mixing = match layer.mixer {
                Mixer::Convolution { .. } => {
                    // The state, and the trail of the longest pass that keeps one.
                    let rows = batch.max(request::UNDO_ROWS) as u128;
                    state += (2 + 2 + rows) * width * 4;
                    width
                }
                Mixer::Attention(a) => {
                    // Gemma keeps FP16 rows whatever the history setting.
                    state += match self.gemma {
                        Some(_) => kv::PagedKv::estimate(a.key.rows, positions, 16, batch)?,
                        None => kv::PagedKv::projected_bytes(a.key.rows, positions, batch)?,
                    } as u128;
                    let q = a.query.rows as u128;
                    q + q.max(width)
                }
            };
            transient = transient
                .max(mixing)
                .max(match layer.ffn {
                    Ffn::Dense { gate, .. } => gate.rows as u128,
                    // Per token: the gathered input, its gate and up rows, and
                    // the expert output, while one expert's tokens are gathered.
                    Ffn::Experts(e) => 2 * e.hidden as u128 + 2 * width,
                })
                .max(width);
        }
        // Per-token projection + K/V allocations coexist with temporary
        // packed activations and attention output. One angle table per batch.
        let workspace = self.plan.projection_rows as u128
            + 2 * self.plan.kv_rows as u128
            + self.head as u128
            + transient;
        // Residual, normalized input and transient norm/conv weights (up to
        // two copies of the 3-wide kernel). Packed rows cost less than FP32.
        // The pending hidden row is moved out of x, never duplicated. Charge
        // matrix headers and token IDs at the admitted maximum batch size.
        let scratch = (10 * width + workspace) * 4
            + 12 * size_of::<Vec<f32>>() as u128
            + size_of::<usize>() as u128;
        Ok((
            state.try_into().map_err(|_| "KV cost overflow")?,
            scratch.try_into().map_err(|_| "scratch cost overflow")?,
        ))
    }
}
