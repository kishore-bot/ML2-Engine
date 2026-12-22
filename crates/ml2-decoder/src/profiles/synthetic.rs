//! Tiny GGUF files built in memory, so the loader for files outside the
//! digest list can be exercised without a real model.
//!
//! The weights make the result predictable. Every block is zero, so the
//! residual stream carries the input embedding to the output head. Embedding
//! row `r` is a one-hot vector on channel `r % 64`. A separate head row `j`
//! is one-hot on channel `63 - j % 64`.
use super::{CpuSettings, Model, SessionLimits, stream::PAGE};
use ml_tensor::gguf::{Header, Kind};
use std::{
    path::PathBuf,
    sync::atomic::{AtomicBool, AtomicUsize, Ordering},
};

pub(super) const WIDTH: usize = 64;
pub(super) const BYTES: usize = 256;

pub(super) enum Meta {
    U32(u32),
    F32(f32),
    U64(u64),
    Text(String),
    Bool(bool),
    Texts(Vec<String>),
    I32s(Vec<i32>),
}

pub(super) struct Spec {
    pub arch: &'static str,
    /// The kind of a separate `output.weight`, if the file has one.
    pub head: Option<Kind>,
    pub template: Option<&'static str>,
    pub eos: u32,
    pub eot: Option<u32>,
    /// One entry per block. True is a convolution, false is attention.
    pub blocks: Vec<bool>,
    /// Columns and rows of the convolution kernel tensor.
    pub kernel: (usize, usize),
    pub in_proj_rows: usize,
    /// Special tokens after `<|im_start|>`, `<|im_end|>` and `<|endoftext|>`.
    pub more_tokens: Vec<&'static str>,
    pub extra: Vec<(&'static str, Meta)>,
    /// Expert settings `(leading dense blocks, experts, used, hidden)`. The
    /// hidden width must equal `WIDTH`, so every stack is 64 columns wide.
    pub moe: Option<(usize, usize, usize, usize)>,
}

pub(super) const CHATML: &str =
    "{% for m in messages %}<|im_start|>{{ m.role }}\n{{ m.content }}<|im_end|>\n{% endfor %}";

impl Spec {
    pub fn llama() -> Self {
        Self {
            arch: "llama",
            head: None,
            template: Some(CHATML),
            eos: BYTES as u32 + 1,
            eot: None,
            blocks: vec![false],
            kernel: (3, WIDTH),
            in_proj_rows: 3 * WIDTH,
            more_tokens: Vec::new(),
            extra: Vec::new(),
            moe: None,
        }
    }

    pub fn lfm2() -> Self {
        Self {
            arch: "lfm2",
            blocks: vec![true, false],
            extra: vec![("lfm2.shortconv.l_cache", Meta::U32(3))],
            ..Self::llama()
        }
    }

    /// Dense lead convolution, then two expert convolution/attention blocks.
    /// Four experts, two used per token.
    pub fn lfm2moe() -> Self {
        Self {
            arch: "lfm2moe",
            blocks: vec![true, true, false],
            extra: vec![("lfm2moe.shortconv.l_cache", Meta::U32(3))],
            moe: Some((1, 4, 2, WIDTH)),
            ..Self::llama()
        }
    }

    pub fn qwen3() -> Self {
        Self {
            arch: "qwen3",
            ..Self::llama()
        }
    }

    pub fn vocabulary(&self) -> usize {
        BYTES + 3 + self.more_tokens.len()
    }

    pub fn with(mut self, key: &'static str, value: Meta) -> Self {
        self.extra.retain(|(k, _)| *k != key);
        self.extra.push((key, value));
        self
    }

    pub fn build(&self) -> Vec<u8> {
        let arch = self.arch;
        // Byte tokens follow the GPT-2 table, which skips unprintable bytes.
        let mut tokens: Vec<String> = Vec::new();
        let mut extra = 256;
        for i in 0..BYTES as u32 {
            let c = if matches!(i, 33..=126 | 161..=172 | 174..=255) {
                i
            } else {
                extra += 1;
                extra - 1
            };
            tokens.push(char::from_u32(c).unwrap().to_string());
        }
        let mut kinds = vec![1i32; BYTES];
        for name in ["<|im_start|>", "<|im_end|>", "<|endoftext|>"]
            .into_iter()
            .chain(self.more_tokens.iter().copied())
        {
            tokens.push(name.into());
            kinds.push(3);
        }
        let head = WIDTH; // One head spans the whole embedding.
        let mut meta: Vec<(String, Meta)> = vec![
            ("general.architecture".into(), Meta::Text(arch.into())),
            (format!("{arch}.embedding_length"), Meta::U32(WIDTH as u32)),
            (format!("{arch}.attention.head_count"), Meta::U32(1)),
            (
                format!("{arch}.block_count"),
                Meta::U32(self.blocks.len() as u32),
            ),
            (format!("{arch}.context_length"), Meta::U32(128)),
            (format!("{arch}.rope.freq_base"), Meta::F32(10000.)),
            (
                format!("{arch}.attention.layer_norm_rms_epsilon"),
                Meta::F32(1e-5),
            ),
            ("tokenizer.ggml.tokens".into(), Meta::Texts(tokens.clone())),
            ("tokenizer.ggml.merges".into(), Meta::Texts(Vec::new())),
            ("tokenizer.ggml.token_type".into(), Meta::I32s(kinds)),
            (
                "tokenizer.ggml.pre".into(),
                Meta::Text(
                    match arch {
                        "llama" => "smollm",
                        "lfm2" | "lfm2moe" => "lfm2",
                        _ => "qwen2",
                    }
                    .into(),
                ),
            ),
            ("tokenizer.ggml.eos_token_id".into(), Meta::U32(self.eos)),
        ];
        if arch == "qwen3" {
            meta.push(("qwen3.attention.key_length".into(), Meta::U32(head as u32)));
        }
        if let Some((lead, count, used, hidden)) = self.moe {
            assert_eq!(hidden, WIDTH, "synthetic experts are WIDTH wide");
            for (key, value) in [
                ("leading_dense_block_count", lead),
                ("expert_count", count),
                ("expert_used_count", used),
                ("expert_feed_forward_length", hidden),
            ] {
                meta.push((format!("{arch}.{key}"), Meta::U32(value as u32)));
            }
            meta.push((format!("{arch}.expert_gating_func"), Meta::U32(2)));
        }
        if let Some(template) = self.template {
            meta.push((
                "tokenizer.chat_template".into(),
                Meta::Text(template.into()),
            ));
        }
        if let Some(eot) = self.eot {
            meta.push(("tokenizer.ggml.eot_token_id".into(), Meta::U32(eot)));
        }
        for (key, value) in &self.extra {
            meta.retain(|(k, _)| k != key);
            meta.push((key.to_string(), clone(value)));
        }

        let vocabulary = self.vocabulary();
        let mut tensors = vec![
            Tensor::quantized("token_embd.weight", Kind::Q8_0, vocabulary, |r| {
                one_hot(r % WIDTH, 16)
            }),
            Tensor::ones(
                if matches!(arch, "lfm2" | "lfm2moe") {
                    "token_embd_norm.weight"
                } else {
                    "output_norm.weight"
                },
                WIDTH,
            ),
        ];
        if let Some(kind) = self.head {
            tensors.push(Tensor::quantized("output.weight", kind, vocabulary, |j| {
                one_hot(WIDTH - 1 - j % WIDTH, 7)
            }));
        }
        for (i, &conv) in self.blocks.iter().enumerate() {
            let zero = |name: &str, rows, cols| {
                Tensor::zeros(&format!("blk.{i}.{name}.weight"), Kind::Q8_0, rows, cols)
            };
            tensors.push(Tensor::ones(&format!("blk.{i}.attn_norm.weight"), WIDTH));
            tensors.push(Tensor::ones(&format!("blk.{i}.ffn_norm.weight"), WIDTH));
            if conv {
                tensors.push(zero("shortconv.in_proj", self.in_proj_rows, WIDTH));
                tensors.push(Tensor::zeros(
                    &format!("blk.{i}.shortconv.conv.weight"),
                    Kind::F32,
                    self.kernel.1,
                    self.kernel.0,
                ));
                tensors.push(zero("shortconv.out_proj", WIDTH, WIDTH));
            } else {
                for name in ["attn_q", "attn_k", "attn_v", "attn_output"] {
                    tensors.push(zero(name, WIDTH, WIDTH));
                }
                if arch != "llama" {
                    for name in ["attn_q_norm", "attn_k_norm"] {
                        tensors.push(Tensor::ones(&format!("blk.{i}.{name}.weight"), head));
                    }
                }
            }
            match self.moe {
                Some((lead, count, _, _)) if i >= lead => {
                    // Non-zero experts, so routing changes the output. The
                    // router and bias pick different experts per token.
                    let router = |e: usize, c: usize| ((e * 5 + c * 3) % 7) as f32 * 0.1 - 0.3;
                    tensors.push(Tensor::floats(
                        &format!("blk.{i}.ffn_gate_inp.weight"),
                        &[WIDTH, count],
                        (0..count * WIDTH).map(|k| router(k / WIDTH, k % WIDTH)),
                    ));
                    let bias = [0.0, 0.2, -0.1, 0.05];
                    tensors.push(Tensor::floats(
                        &format!("blk.{i}.exp_probs_b.bias"),
                        &[count],
                        (0..count).map(|e| bias[e % 4]),
                    ));
                    for (which, name) in ["ffn_gate_exps", "ffn_up_exps", "ffn_down_exps"]
                        .into_iter()
                        .enumerate()
                    {
                        // Every stack holds `count` experts of WIDTH rows.
                        tensors.push(Tensor::quantized(
                            &format!("blk.{i}.{name}.weight"),
                            Kind::Q8_0,
                            WIDTH * count,
                            |r| {
                                (0..WIDTH)
                                    .map(|c| ((r * 7 + c * 5 + which * 3 + i * 11) % 5) as i8 - 2)
                                    .collect()
                            },
                        ));
                    }
                }
                _ => {
                    for name in ["ffn_gate", "ffn_up", "ffn_down"] {
                        tensors.push(zero(name, WIDTH, WIDTH));
                    }
                }
            }
        }
        write(&meta, &tensors)
    }
}

fn clone(value: &Meta) -> Meta {
    match value {
        Meta::U32(v) => Meta::U32(*v),
        Meta::F32(v) => Meta::F32(*v),
        Meta::U64(v) => Meta::U64(*v),
        Meta::Text(v) => Meta::Text(v.clone()),
        Meta::Bool(v) => Meta::Bool(*v),
        Meta::Texts(v) => Meta::Texts(v.clone()),
        Meta::I32s(v) => Meta::I32s(v.clone()),
    }
}

fn one_hot(channel: usize, value: i8) -> Vec<i8> {
    let mut row = vec![0; WIDTH];
    row[channel] = value;
    row
}

struct Tensor {
    name: String,
    code: u32,
    dims: Vec<usize>,
    data: Vec<u8>,
}

impl Tensor {
    /// An F32 tensor with the given dimensions, values in row-major order.
    fn floats(name: &str, dims: &[usize], values: impl Iterator<Item = f32>) -> Self {
        Self {
            name: name.into(),
            code: 0,
            dims: dims.to_vec(),
            data: values.flat_map(|v| v.to_le_bytes()).collect(),
        }
    }

    fn ones(name: &str, n: usize) -> Self {
        Self {
            name: name.into(),
            code: 0,
            dims: vec![n],
            data: (0..n).flat_map(|_| 1f32.to_le_bytes()).collect(),
        }
    }

    fn zeros(name: &str, kind: Kind, rows: usize, cols: usize) -> Self {
        let (code, stride) = match kind {
            Kind::F32 => (0, cols * 4),
            Kind::Q4_0 => (2, cols / 32 * 18),
            _ => (8, cols / 32 * 34),
        };
        Self {
            name: name.into(),
            code,
            dims: vec![cols, rows],
            data: vec![0; rows * stride],
        }
    }

    /// One 32-channel block per row with a unit scale. Values are -8..=7 for
    /// Q4_0, where the stored nibble is the value plus eight.
    fn quantized(name: &str, kind: Kind, rows: usize, row: impl Fn(usize) -> Vec<i8>) -> Self {
        let mut data = Vec::new();
        for r in 0..rows {
            for q in row(r).chunks(32) {
                data.extend(0x3c00u16.to_le_bytes());
                match kind {
                    Kind::Q8_0 => data.extend(q.iter().map(|&v| v as u8)),
                    Kind::Q4_0 => data.extend((0..16).map(|i| {
                        let nibble = |v: i8| (v + 8) as u8;
                        nibble(q[i]) | nibble(q[i + 16]) << 4
                    })),
                    _ => unreachable!(),
                }
            }
        }
        Self {
            name: name.into(),
            code: if kind == Kind::Q4_0 { 2 } else { 8 },
            dims: vec![WIDTH, rows],
            data,
        }
    }
}

fn text(out: &mut Vec<u8>, s: &str) {
    out.extend((s.len() as u64).to_le_bytes());
    out.extend(s.as_bytes());
}

fn write(meta: &[(String, Meta)], tensors: &[Tensor]) -> Vec<u8> {
    let mut out = b"GGUF".to_vec();
    out.extend(3u32.to_le_bytes());
    out.extend((tensors.len() as u64).to_le_bytes());
    out.extend((meta.len() as u64).to_le_bytes());
    for (key, value) in meta {
        text(&mut out, key);
        match value {
            Meta::U32(v) => {
                out.extend(4u32.to_le_bytes());
                out.extend(v.to_le_bytes());
            }
            Meta::F32(v) => {
                out.extend(6u32.to_le_bytes());
                out.extend(v.to_le_bytes());
            }
            Meta::U64(v) => {
                out.extend(10u32.to_le_bytes());
                out.extend(v.to_le_bytes());
            }
            Meta::Bool(v) => {
                out.extend(7u32.to_le_bytes());
                out.push(u8::from(*v));
            }
            Meta::Text(v) => {
                out.extend(8u32.to_le_bytes());
                text(&mut out, v);
            }
            Meta::Texts(v) => {
                out.extend(9u32.to_le_bytes());
                out.extend(8u32.to_le_bytes());
                out.extend((v.len() as u64).to_le_bytes());
                for s in v {
                    text(&mut out, s);
                }
            }
            Meta::I32s(v) => {
                out.extend(9u32.to_le_bytes());
                out.extend(5u32.to_le_bytes());
                out.extend((v.len() as u64).to_le_bytes());
                for n in v {
                    out.extend(n.to_le_bytes());
                }
            }
        }
    }
    let mut offset = 0usize;
    for t in tensors {
        text(&mut out, &t.name);
        out.extend((t.dims.len() as u32).to_le_bytes());
        for d in &t.dims {
            out.extend((*d as u64).to_le_bytes());
        }
        out.extend(t.code.to_le_bytes());
        out.extend((offset as u64).to_le_bytes());
        offset += t.data.len().next_multiple_of(32);
    }
    out.resize(out.len().next_multiple_of(32), 0);
    for t in tensors {
        out.extend(&t.data);
        out.resize(out.len().next_multiple_of(32), 0);
    }
    out
}

/// A file in the temp directory, removed when dropped.
pub(super) struct File(PathBuf);

impl File {
    pub fn new(bytes: &[u8]) -> Self {
        static COUNTER: AtomicUsize = AtomicUsize::new(0);
        let path = std::env::temp_dir().join(format!(
            "ml2-synthetic-{}-{}.gguf",
            std::process::id(),
            COUNTER.fetch_add(1, Ordering::Relaxed)
        ));
        std::fs::write(&path, bytes).unwrap();
        Self(path)
    }

    pub fn open(&self) -> Result<Model, String> {
        Model::open(&self.0, PAGE)
    }

    pub fn session(&self, limits: SessionLimits) -> Result<Model, String> {
        Model::open_for_session_with_limits(
            &self.0,
            PAGE,
            CpuSettings::default(),
            limits,
            false,
            &AtomicBool::new(false),
        )
    }
}

impl Drop for File {
    fn drop(&mut self) {
        let _ = std::fs::remove_file(&self.0);
    }
}

pub(super) fn open(spec: &Spec) -> Result<Model, String> {
    File::new(&spec.build()).open()
}

fn next_token(model: &mut Model, id: i32) -> usize {
    let mut request = model.open_request(8, 1, 1, 0).unwrap();
    request.evaluate(&[id]).unwrap();
    request.greedy_token().unwrap()
}

#[test]
fn builder_makes_a_file_the_parser_accepts() {
    let bytes = Spec::llama().build();
    let header = Header::parse(&bytes).unwrap();
    assert_eq!(header.strings("tokenizer.ggml.tokens").unwrap().len(), 259);
    assert!(header.index(bytes.len()).is_ok());
}

#[test]
fn untied_output_head_is_used_with_its_own_quantization() {
    // Tied: the embedding row that shares the input's channel wins.
    let mut tied = open(&Spec::llama()).unwrap();
    assert_eq!(next_token(&mut tied, 5), 5);
    assert_eq!(next_token(&mut tied, 40), 40);
    // Untied, in a different quantization: the head row for that channel.
    let mut untied = open(&Spec {
        head: Some(Kind::Q4_0),
        ..Spec::llama()
    })
    .unwrap();
    assert_eq!(next_token(&mut untied, 5), 58);
    assert_eq!(next_token(&mut untied, 40), 23);
    let mut request = untied.open_request(8, 1, 1, 0).unwrap();
    request.evaluate(&[5]).unwrap();
    let scores = request.logits().unwrap();
    assert_eq!(scores.len(), 259);
    let best = scores
        .iter()
        .enumerate()
        .max_by(|a, b| a.1.partial_cmp(b.1).unwrap().then_with(|| b.0.cmp(&a.0)));
    assert_eq!(best.map(|(i, _)| i), Some(58));
    // The batched verification path reads the same head.
    drop(request);
    let mut request = untied.open_request(8, 4, 1, 0).unwrap();
    assert_eq!(request.verify(&[5, 40]).unwrap(), [58, 23]);
}

#[test]
fn a_head_with_the_wrong_shape_or_type_is_rejected_at_load() {
    // F16 rows cannot be projected by the dot kernels.
    let bytes = Spec {
        head: Some(Kind::Q4_0),
        ..Spec::llama()
    }
    .build();
    // Corrupt the type code of output.weight (Q4_0 = 2) to F16 (1).
    let at = bytes
        .windows(b"output.weight".len())
        .position(|w| w == b"output.weight")
        .unwrap()
        + b"output.weight".len();
    // rank, two dims, then the type.
    let type_at = at + 4 + 16;
    assert_eq!(bytes[type_at], 2);
    let mut f16 = bytes.clone();
    f16[type_at] = 1;
    assert!(File::new(&f16).open().is_err());
    // Fewer rows than the vocabulary.
    let mut short = bytes.clone();
    short[at + 4 + 8] -= 1;
    assert!(File::new(&short).open().is_err());
}

fn stops(model: &Model) -> Result<Vec<usize>, String> {
    model.request_vocabulary().map(|v| v.stop_ids())
}

#[test]
fn reply_markers_come_from_the_file_not_from_the_architecture() {
    // Ids 0, 2 and 4 are plain byte tokens here. They must not stop a reply.
    for spec in [Spec::llama(), Spec::lfm2(), Spec::qwen3()] {
        assert_eq!(
            stops(&open(&spec).unwrap()).unwrap(),
            [257],
            "{}",
            spec.arch
        );
    }
    // The end of turn may differ from the end of text.
    let mut model = open(&Spec {
        eos: 258,
        eot: Some(257),
        ..Spec::llama()
    })
    .unwrap();
    assert_eq!(stops(&model).unwrap(), [257, 258]);
    let vocabulary = model.request_vocabulary().unwrap();
    assert!(vocabulary.is_end(257) && vocabulary.is_end(258) && !vocabulary.is_end(4));
    // Framing: <|im_start|> user, text, <|im_end|>, newline, <|im_start|> assistant.
    let ids = vocabulary.chat_tokens("hi").unwrap();
    assert_eq!(ids[0], 256);
    assert_eq!(ids.iter().filter(|&&id| id == 256).count(), 2);
    assert_eq!(ids.iter().filter(|&&id| id == 257).count(), 1);
    drop(vocabulary);
    // The end-of-turn id in a request is accepted as a prompt token.
    assert_eq!(next_token(&mut model, 5), 5);
    // An end-of-message id is a stop as well.
    let spec = Spec::llama().with("tokenizer.ggml.eom_token_id", Meta::U32(258));
    assert_eq!(stops(&open(&spec).unwrap()).unwrap(), [257, 258]);
}

#[test]
fn files_without_a_chatml_template_load_but_have_no_chat() {
    for template in [None, Some("{{ messages }} [INST]")] {
        let spec = Spec {
            template,
            ..Spec::llama()
        };
        let model = open(&spec).unwrap();
        assert!(model.request_vocabulary().is_err());
    }
    // The vocabulary must define both markers.
    let mut bytes = Spec::llama().build();
    let at = bytes
        .windows(12)
        .position(|w| w == b"<|im_start|>")
        .unwrap();
    assert!(at > 0);
    bytes[at..at + 12].copy_from_slice(b"<|im_stort|>");
    let model = File::new(&bytes).open().unwrap();
    assert!(model.request_vocabulary().is_err());
}

#[test]
fn thinking_turn_is_added_only_when_the_template_and_vocabulary_have_it() {
    let with = |tokens: Vec<&'static str>, template: &'static str| {
        let model = open(&Spec {
            template: Some(template),
            more_tokens: tokens,
            ..Spec::qwen3()
        })
        .unwrap();
        model
            .request_vocabulary()
            .unwrap()
            .chat_tokens("hi")
            .unwrap()
    };
    const THINKING: &str = "<|im_start|><|im_end|><think>";
    let plain = with(vec![], CHATML);
    let missing = with(vec![], THINKING);
    let framed = with(vec!["<think>", "</think>"], THINKING);
    assert_eq!(plain, missing);
    assert!(framed.len() > plain.len() && framed.contains(&259) && framed.contains(&260));
    assert!(!plain.contains(&259));
}

#[test]
fn special_ids_outside_the_vocabulary_are_rejected() {
    for spec in [
        Spec {
            eos: 259,
            ..Spec::llama()
        },
        Spec {
            eot: Some(u32::MAX),
            ..Spec::llama()
        },
        Spec::llama()
            .with("tokenizer.ggml.add_bos_token", Meta::Bool(true))
            .with("tokenizer.ggml.bos_token_id", Meta::U32(1 << 20)),
    ] {
        assert!(open(&spec).is_err());
    }
}

#[test]
fn convolution_blocks_run_and_malformed_ones_are_refused_at_load() {
    let mut model = open(&Spec::lfm2()).unwrap();
    assert_eq!(next_token(&mut model, 5), 5);
    for (what, spec) in [
        (
            "four taps",
            Spec {
                kernel: (4, WIDTH),
                ..Spec::lfm2()
            },
        ),
        (
            "transposed kernel",
            Spec {
                kernel: (WIDTH, 3),
                ..Spec::lfm2()
            },
        ),
        (
            "short kernel",
            Spec {
                kernel: (3, WIDTH - 1),
                ..Spec::lfm2()
            },
        ),
        (
            "input projection",
            Spec {
                in_proj_rows: 2 * WIDTH,
                ..Spec::lfm2()
            },
        ),
        (
            "wide input projection",
            Spec {
                in_proj_rows: 4 * WIDTH,
                ..Spec::lfm2()
            },
        ),
        (
            "window setting",
            Spec::lfm2().with("lfm2.shortconv.l_cache", Meta::U32(4)),
        ),
        (
            "window setting type",
            Spec::lfm2().with("lfm2.shortconv.l_cache", Meta::U64(3)),
        ),
    ] {
        let error = open(&spec).err().unwrap_or_default();
        assert!(!error.is_empty(), "{what} was accepted");
    }
}

#[test]
fn unreadable_or_exotic_settings_are_not_silently_ignored() {
    for (key, value) in [
        ("llama.rope.scaling.factor", Meta::U64(2)),
        ("llama.attention.sliding_window", Meta::U64(8)),
        ("llama.rope.scaling.type", Meta::I32s(vec![1])),
        ("llama.rope.freq_base", Meta::F32(f32::NAN)),
        ("llama.rope.freq_base", Meta::F32(-1.)),
        ("llama.attention.layer_norm_rms_epsilon", Meta::F32(0.)),
        // 64 channels cannot be split into three equal heads.
        ("llama.attention.head_count", Meta::U32(3)),
    ] {
        assert!(open(&Spec::llama().with(key, value)).is_err(), "{key}");
    }
    // Shape arrays and unrelated keys stay fine.
    let spec = Spec::llama()
        .with("llama.attention.head_count_kv", Meta::I32s(vec![1]))
        .with("general.name", Meta::U64(7))
        .with("llama.vocab_size", Meta::U32(259));
    assert!(open(&spec).is_ok());
}

#[test]
fn hostile_headers_error_without_panicking() {
    let base = Spec {
        head: Some(Kind::Q4_0),
        ..Spec::lfm2()
    }
    .build();
    let table = Header::parse(&base).unwrap();
    let first = table.index(base.len()).unwrap();
    let data = first.values().map(|s| s.start).min().unwrap();
    for at in (0..data).step_by(3) {
        for value in [0x00, 0xff] {
            let mut bytes = base.clone();
            bytes[at] = value;
            if let Ok(header) = Header::parse(&bytes) {
                let _ = header.index(bytes.len());
                let _ = header.opaque_keys();
                let _ = crate::Tokenizer::load(&header);
            }
        }
    }
    for n in (0..data).step_by(7) {
        if let Ok(header) = Header::parse(&base[..n]) {
            let _ = header.index(base.len());
            let _ = crate::Tokenizer::load(&header);
        }
    }
}

#[test]
fn hostile_models_are_refused_by_the_full_loader() {
    let base = Spec::lfm2().build();
    // A tensor that runs past the end of the file.
    assert!(File::new(&base[..base.len() - 64]).open().is_err());
    for (key, value) in [
        ("lfm2.block_count", Meta::U32(u32::MAX)),
        ("lfm2.block_count", Meta::U32(0)),
        ("lfm2.embedding_length", Meta::U32(u32::MAX)),
        ("lfm2.embedding_length", Meta::U32(0)),
        ("lfm2.attention.head_count", Meta::U32(0)),
        ("lfm2.attention.head_count", Meta::U32(u32::MAX)),
    ] {
        assert!(open(&Spec::lfm2().with(key, value)).is_err(), "{key}");
    }
    // A zero context loads, but no request can be opened on it.
    let mut model = open(&Spec::lfm2().with("lfm2.context_length", Meta::U32(0))).unwrap();
    assert!(model.open_request(1, 1, 1, 0).is_err());
}

#[test]
fn unlisted_file_is_read_into_its_final_allocation_once() {
    let Some(free) = crate::resources::available_memory() else {
        return;
    };
    if free < 4 << 30 {
        return;
    }
    let file = File::new(&Spec::llama().build());
    let limits = SessionLimits {
        context: 64,
        batch: 4,
        reserve: 0,
    };
    let mut model = file.session(limits).unwrap();
    let profile = model.load_profile();
    assert_eq!(profile.retention_reason, "resident");
    assert_eq!(profile.bytes_read, profile.retained_bytes);
    assert!(model.weights_resident());
    // No further read happens when the first request starts.
    let request = model.open_request(8, 1, 1, 0).unwrap();
    assert_eq!(request.reload_bytes(), 0);
    drop(request);
    assert_eq!(next_token(&mut model, 5), 5);
    // Streaming sessions keep nothing.
    let streamed = Model::open_for_session_with_limits(
        &file.0,
        PAGE,
        CpuSettings::default(),
        limits,
        true,
        &AtomicBool::new(false),
    )
    .unwrap();
    assert_eq!(streamed.load_profile().retention_reason, "stream");
    assert!(!streamed.weights_resident());
}

#[test]
fn lfm2moe_is_refused_unless_its_expert_settings_are_exact() {
    open(&Spec::lfm2moe()).expect("synthetic lfm2moe should load");
    for (what, spec) in [
        (
            "softmax gating",
            Spec::lfm2moe().with("lfm2moe.expert_gating_func", Meta::U32(1)),
        ),
        (
            "expert count",
            Spec::lfm2moe().with("lfm2moe.expert_count", Meta::U32(3)),
        ),
        (
            "no used experts",
            Spec::lfm2moe().with("lfm2moe.expert_used_count", Meta::U32(0)),
        ),
        (
            "more used than experts",
            Spec::lfm2moe().with("lfm2moe.expert_used_count", Meta::U32(5)),
        ),
        // The tensors follow the lead count of the spec (1), only the
        // metadata changes, so the two disagree.
        (
            "too many leading dense blocks",
            Spec::lfm2moe().with("lfm2moe.leading_dense_block_count", Meta::U32(2)),
        ),
        (
            "too few leading dense blocks",
            Spec::lfm2moe().with("lfm2moe.leading_dense_block_count", Meta::U32(0)),
        ),
        (
            "expert width",
            Spec::lfm2moe().with("lfm2moe.expert_feed_forward_length", Meta::U32(32)),
        ),
        (
            "weight normalization",
            Spec::lfm2moe().with("lfm2moe.expert_weights_norm", Meta::U32(1)),
        ),
        (
            "weight scale",
            Spec::lfm2moe().with("lfm2moe.expert_weights_scale", Meta::F32(2.)),
        ),
        (
            "group limit",
            Spec::lfm2moe().with("lfm2moe.expert_group_count", Meta::U32(2)),
        ),
        (
            "no expert settings",
            Spec {
                moe: None,
                ..Spec::lfm2moe()
            },
        ),
    ] {
        assert!(open(&spec).is_err(), "{what} was accepted");
    }
}

#[test]
fn expert_logits_are_identical_across_threads_and_prompt_batching() {
    let prompt = [5, 9, 3, 200, 17, 5, 42, 8];
    let mut reference: Option<Vec<f32>> = None;
    for threads in [1, 2, 4] {
        let mut model = open(&Spec::lfm2moe()).unwrap();
        let batched = {
            let mut request = model.open_request(16, 8, threads, 0).unwrap();
            request.evaluate(&prompt).unwrap();
            request.logits().unwrap().to_vec()
        };
        let stepped = {
            let mut request = model.open_request(16, 1, threads, 0).unwrap();
            for id in prompt {
                request.evaluate(&[id]).unwrap();
            }
            request.logits().unwrap().to_vec()
        };
        assert_eq!(
            batched, stepped,
            "batch versus one token, threads {threads}"
        );
        match &reference {
            Some(first) => assert_eq!(*first, batched, "threads {threads}"),
            None => reference = Some(batched),
        }
    }
    assert!(reference.unwrap().iter().all(|v| v.is_finite()));
}
