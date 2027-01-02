//! Tiny GGUF files built in memory, so the loader for files outside the
//! digest list can be exercised without a real model.
//!
//! The weights make the result predictable. Every block is zero, so the
//! residual stream carries the input embedding to the output head. Embedding
//! row `r` is a one-hot vector on channel `r % 64`. A separate head row `j`
//! is one-hot on channel `63 - j % 64`.
use super::{CpuSettings, Model, SessionLimits, attention, kv::PagedKv, stream::PAGE};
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
    F32s(Vec<f32>),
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
    /// The tokenizer's pre-tokenizer name.
    pub pre: &'static str,
    /// Query, key and value bias scales. Each bias is the scale times a fixed
    /// pattern. `None` writes no bias tensors.
    pub biases: Option<[f32; 3]>,
    /// Length of the bias tensors. Anything but `WIDTH` is malformed.
    pub bias_width: usize,
    /// Values of `rope_freqs.weight`, one per rotary pair.
    pub rope_factors: Option<Vec<f32>>,
    /// Identity attention projections instead of zero ones, so attention and
    /// rotation reach the output.
    pub mixing: bool,
    /// Width of one attention head. `WIDTH` except in the Gemma load test,
    /// which uses 256-wide heads with zero projections.
    pub head_dim: usize,
    /// Writes a vision tensor, which a text-only decoder must refuse.
    pub vision: bool,
}

pub(super) const CHATML: &str =
    "{% for m in messages %}<|im_start|>{{ m.role }}\n{{ m.content }}<|im_end|>\n{% endfor %}";

/// Qwen2's official template, reduced to the default system message.
pub(super) const QWEN2: &str = "{% if messages[0].role != 'system' %}<|im_start|>system\nYou are Qwen, created by Alibaba Cloud. You are a helpful assistant.<|im_end|>\n{% endif %}{% for m in messages %}<|im_start|>{{ m.role }}\n{{ m.content }}<|im_end|>\n{% endfor %}";

/// Llama 3's header template.
pub(super) const LLAMA3: &str = "{{ bos_token }}{% for m in messages %}<|start_header_id|>{{ m.role }}<|end_header_id|>\n\n{{ m.content | trim }}<|eot_id|>{% endfor %}<|start_header_id|>assistant<|end_header_id|>\n\n";

/// Gemma 3's turn template, with the content trimmed as llama.cpp does.
pub(super) const GEMMA: &str = "{{ bos_token }}{% for m in messages %}<start_of_turn>{{ m.role }}\n{{ m.content | trim }}<end_of_turn>\n{% endfor %}<start_of_turn>model\n";

/// Gemma's SentencePiece layout in miniature: control tokens, then all 256
/// byte-fallback pieces, then word pieces. Each entry is text, token type
/// (GGUF: 1 normal, 2 unknown, 3 control, 6 byte) and score. A merge with
/// a higher score wins, whatever its position.
pub(super) fn gemma_vocabulary() -> Vec<(String, i32, f32)> {
    let mut table = vec![
        ("<pad>".to_string(), 3, 0.),
        ("<eos>".into(), 3, 0.),
        ("<bos>".into(), 3, 0.),
        ("<unk>".into(), 2, 0.),
        ("<start_of_turn>".into(), 3, 0.),
        ("<end_of_turn>".into(), 3, 0.),
    ];
    table.extend((0..=255u32).map(|b| (format!("<0x{b:02X}>"), 6, 0.)));
    let pieces: [(&str, f32); 21] = [
        ("▁", -9.),
        ("h", -9.),
        ("i", -9.),
        ("u", -9.),
        ("s", -9.),
        ("e", -9.),
        ("r", -9.),
        ("m", -9.),
        ("o", -9.),
        ("d", -9.),
        ("l", -9.),
        ("\n", -9.),
        ("▁h", -6.),
        ("hi", -7.),
        ("▁hi", -3.),
        ("us", -5.),
        ("er", -5.),
        ("user", -2.),
        ("mo", -6.),
        ("mod", -4.),
        ("model", -1.),
    ];
    table.extend(
        pieces
            .into_iter()
            .map(|(text, score)| (text.to_string(), 1, score)),
    );
    table
}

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
            pre: "smollm",
            biases: None,
            bias_width: WIDTH,
            rope_factors: None,
            mixing: false,
            head_dim: WIDTH,
            vision: false,
        }
    }

    pub fn lfm2() -> Self {
        Self {
            arch: "lfm2",
            blocks: vec![true, false],
            extra: vec![("lfm2.shortconv.l_cache", Meta::U32(3))],
            pre: "lfm2",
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
            pre: "lfm2",
            ..Self::llama()
        }
    }

    pub fn qwen3() -> Self {
        Self {
            arch: "qwen3",
            pre: "qwen2",
            ..Self::llama()
        }
    }

    /// Qwen2: biases on query, key and value, no Q/K norm, ChatML with the
    /// default system message, NEOX rotation.
    pub fn qwen2() -> Self {
        Self {
            arch: "qwen2",
            template: Some(QWEN2),
            pre: "qwen2",
            biases: Some([0.1, 0.1, 0.1]),
            mixing: true,
            ..Self::llama()
        }
    }

    /// Llama 3.2: header-id template, `llama-bpe` pre-tokenizer, BOS, and
    /// `rope_freqs.weight` factors. Output shares the embedding.
    pub fn llama3() -> Self {
        Self {
            template: Some(LLAMA3),
            more_tokens: vec![
                "<|start_header_id|>",
                "<|end_header_id|>",
                "<|eot_id|>",
                "<|begin_of_text|>",
            ],
            // The end of turn, `<|eot_id|>`, is 261. The BOS is 262.
            eos: 261,
            pre: "llama-bpe",
            extra: vec![
                ("tokenizer.ggml.add_bos_token", Meta::Bool(true)),
                ("tokenizer.ggml.bos_token_id", Meta::U32(262)),
            ],
            // Every pair but the first is scaled, so the test prompt's
            // channels (which sit in the low pairs) are all affected.
            rope_factors: Some((0..WIDTH / 2).map(|j| 1. + j as f32 / 4.).collect()),
            mixing: true,
            ..Self::llama()
        }
    }

    /// Gemma 3, reduced to six blocks: five local, then one global. The
    /// window is 2, so a prompt of eight tokens is masked on local layers.
    /// Attention and feed-forward weights are non-zero, so each norm shows.
    pub fn gemma3() -> Self {
        Self {
            arch: "gemma3",
            template: Some(GEMMA),
            eos: 1,
            blocks: vec![false; 6],
            pre: "",
            mixing: true,
            extra: vec![
                ("gemma3.attention.sliding_window", Meta::U32(2)),
                ("gemma3.rope.freq_base_swa", Meta::F32(10000.)),
                ("tokenizer.ggml.model", Meta::Text("llama".into())),
                ("tokenizer.ggml.add_space_prefix", Meta::Bool(false)),
                ("tokenizer.ggml.add_bos_token", Meta::Bool(true)),
                ("tokenizer.ggml.bos_token_id", Meta::U32(2)),
            ],
            ..Self::llama()
        }
    }

    pub fn vocabulary(&self) -> usize {
        if self.arch == "gemma3" {
            return gemma_vocabulary().len();
        }
        BYTES + 3 + self.more_tokens.len()
    }

    pub fn with(mut self, key: &'static str, value: Meta) -> Self {
        self.extra.retain(|(k, _)| *k != key);
        self.extra.push((key, value));
        self
    }

    pub fn build(&self) -> Vec<u8> {
        let arch = self.arch;
        let gemma = arch == "gemma3";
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
        let mut scores = Vec::new();
        if gemma {
            let table = gemma_vocabulary();
            tokens = table.iter().map(|(text, _, _)| text.clone()).collect();
            kinds = table.iter().map(|(_, kind, _)| *kind).collect();
            scores = table.iter().map(|(_, _, score)| *score).collect();
        }
        // One head spans the whole embedding, except in Gemma's own layout.
        let head = if gemma { self.head_dim } else { WIDTH };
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
            ("tokenizer.ggml.pre".into(), Meta::Text(self.pre.into())),
            ("tokenizer.ggml.eos_token_id".into(), Meta::U32(self.eos)),
        ];
        if arch == "qwen3" {
            meta.push(("qwen3.attention.key_length".into(), Meta::U32(head as u32)));
        }
        if gemma {
            meta.push(("tokenizer.ggml.scores".into(), Meta::F32s(scores)));
            for key in ["attention.key_length", "attention.value_length"] {
                meta.push((format!("{arch}.{key}"), Meta::U32(head as u32)));
            }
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
            // Gemma scales rows by sqrt(width) = 8, so a smaller value keeps
            // the branch outputs comparable to the residual.
            Tensor::quantized("token_embd.weight", Kind::Q8_0, vocabulary, |r| {
                one_hot(r % WIDTH, if gemma { 2 } else { 16 })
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
        if let Some(factors) = &self.rope_factors {
            tensors.push(Tensor::floats(
                "rope_freqs.weight",
                &[factors.len()],
                factors.iter().copied(),
            ));
        }
        if self.vision {
            tensors.push(Tensor::ones("v.patch_embd.weight", 4));
        }
        for (i, &conv) in self.blocks.iter().enumerate() {
            let zero = |name: &str, rows, cols| {
                Tensor::zeros(&format!("blk.{i}.{name}.weight"), Kind::Q8_0, rows, cols)
            };
            tensors.push(Tensor::ones(&format!("blk.{i}.attn_norm.weight"), WIDTH));
            tensors.push(Tensor::ones(&format!("blk.{i}.ffn_norm.weight"), WIDTH));
            if gemma {
                // Channel-varying weights: a flat weight of one leaves a one-hot
                // branch unchanged under RMS normalization, which hides the norm.
                for name in ["post_attention_norm", "post_ffw_norm"] {
                    tensors.push(Tensor::floats(
                        &format!("blk.{i}.{name}.weight"),
                        &[WIDTH],
                        (0..WIDTH).map(|c| 0.5 + (c % 5) as f32 * 0.25),
                    ));
                }
            }
            if conv {
                tensors.push(zero("shortconv.in_proj", self.in_proj_rows, WIDTH));
                tensors.push(Tensor::zeros(
                    &format!("blk.{i}.shortconv.conv.weight"),
                    Kind::F32,
                    self.kernel.1,
                    self.kernel.0,
                ));
                tensors.push(zero("shortconv.out_proj", WIDTH, WIDTH));
            } else if gemma && self.head_dim != WIDTH {
                // Wide heads: zero projections of the right shape, for loading.
                let hd = self.head_dim;
                for name in ["attn_q", "attn_k", "attn_v"] {
                    tensors.push(Tensor::zeros(
                        &format!("blk.{i}.{name}.weight"),
                        Kind::Q8_0,
                        hd,
                        WIDTH,
                    ));
                }
                tensors.push(Tensor::zeros(
                    &format!("blk.{i}.attn_output.weight"),
                    Kind::Q8_0,
                    WIDTH,
                    hd,
                ));
                for name in ["attn_q_norm", "attn_k_norm"] {
                    tensors.push(Tensor::ones(&format!("blk.{i}.{name}.weight"), hd));
                }
            } else {
                for name in ["attn_q", "attn_k", "attn_v", "attn_output"] {
                    if self.mixing {
                        // Query and key at 1/4. Scores near 0.5 keep the softmax
                        // soft, so rotation and key biases reach the output.
                        let scale = if matches!(name, "attn_q" | "attn_k") {
                            0x3400 // f16 1/4
                        } else {
                            0x3c00 // f16 1
                        };
                        tensors.push(Tensor::quantized_scaled(
                            &format!("blk.{i}.{name}.weight"),
                            Kind::Q8_0,
                            WIDTH,
                            scale,
                            |r| one_hot(r, 1),
                        ));
                    } else {
                        tensors.push(zero(name, WIDTH, WIDTH));
                    }
                }
                if let Some(scales) = self.biases {
                    for (name, scale) in ["attn_q", "attn_k", "attn_v"].into_iter().zip(scales) {
                        tensors.push(Tensor::floats(
                            &format!("blk.{i}.{name}.bias"),
                            &[self.bias_width],
                            (0..self.bias_width)
                                .map(|c| scale * ((c * 5 + 3) % 7) as f32 - scale * 3.),
                        ));
                    }
                }
                if !matches!(arch, "llama" | "qwen2") {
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
                        if gemma {
                            // Identity, so the feed-forward output is not zero.
                            tensors.push(Tensor::quantized(
                                &format!("blk.{i}.{name}.weight"),
                                Kind::Q8_0,
                                WIDTH,
                                |r| one_hot(r, 1),
                            ));
                        } else {
                            tensors.push(zero(name, WIDTH, WIDTH));
                        }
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
        Meta::F32s(v) => Meta::F32s(v.clone()),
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
        Self::quantized_scaled(name, kind, rows, 0x3c00, row)
    }

    /// As `quantized`, with the f16 block scale given as its bits.
    fn quantized_scaled(
        name: &str,
        kind: Kind,
        rows: usize,
        scale: u16,
        row: impl Fn(usize) -> Vec<i8>,
    ) -> Self {
        let mut data = Vec::new();
        for r in 0..rows {
            for q in row(r).chunks(32) {
                data.extend(scale.to_le_bytes());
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
            Meta::F32s(v) => {
                out.extend(9u32.to_le_bytes());
                out.extend(6u32.to_le_bytes());
                out.extend((v.len() as u64).to_le_bytes());
                for x in v {
                    out.extend(x.to_le_bytes());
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

/// Experts read from the file, kept in part and replaced, give the same bits as
/// the whole model in memory, whatever the room.
#[test]
fn streamed_experts_match_resident_ones_at_any_cache_size() {
    let prompt = [5, 9, 3, 200, 17, 5, 42, 8];
    let run = |model: &mut Model, threads| {
        let mut request = model.open_request(40, 8, threads, 0).unwrap();
        request.evaluate(&prompt).unwrap();
        let mut bits = Vec::new();
        for step in 0..24 {
            bits.extend(request.logits().unwrap().iter().map(|v| v.to_bits()));
            request.evaluate(&[(step * 37 % 200) + 3]).unwrap();
        }
        bits
    };
    let want = run(&mut open(&Spec::lfm2moe()).unwrap(), 1);
    let mut read = Vec::new();
    for room in [0, 12, 16, 20, 24, 32, 64, 1024] {
        for threads in [1, 4] {
            let mut model = open(&Spec::lfm2moe()).unwrap();
            model.reader.discard_resident();
            model.retain_weights = false;
            model.reader.partial.ceiling = room << 10;
            assert!(model.streams_experts());
            assert_eq!(run(&mut model, threads), want, "{room} KiB, {threads}");
            assert!(model.reader.partial.bytes() <= room << 10);
            read.push(model.reader.bytes);
        }
    }
    println!("bytes read: {read:?}");
    assert!(read.windows(2).all(|w| w[1] <= w[0]), "{read:?}");
    assert!(read.last() < read.first(), "{read:?}");
}

/// Undoing part of a verify pass must leave the state of a request that never
/// saw the dropped tokens, and the same saved prefix for the next one.
#[test]
fn a_verify_pass_is_undone_exactly_with_convolution() {
    let bits = |scores: &[f32]| scores.iter().map(|v| v.to_bits()).collect::<Vec<_>>();
    let ids: Vec<i32> = (0..40).map(|i| (i * 37 + 11) % 250).collect();
    for (spec, counts) in [
        (Spec::lfm2(), &[1, 4][..]),
        (Spec::lfm2moe(), &[4]),
        (Spec::qwen3(), &[4]),
    ] {
        for &threads in counts {
            let mut model = open(&spec).unwrap();
            // Passes that stay inside a page of 16, cross its end or stop on
            // it, with every number of kept tokens.
            for (start, rows) in [(3, 4), (12, 8), (9, 16), (8, 8)] {
                for keep in 1..=rows {
                    let len = start + keep;
                    let plain = {
                        let mut request = model.open_request(64, 16, threads, 0).unwrap();
                        request.record_prefix();
                        for id in &ids[..len] {
                            request.evaluate(&[*id]).unwrap();
                        }
                        request.evaluate(&ids[30..31]).unwrap();
                        let scores = bits(request.logits().unwrap());
                        (scores, request.into_prefix().unwrap())
                    };
                    let undone = {
                        let mut request = model.open_request(64, 16, threads, 0).unwrap();
                        request.record_prefix();
                        for id in &ids[..start] {
                            request.evaluate(&[*id]).unwrap();
                        }
                        // The dropped tokens differ from what follows.
                        let mut fed = ids[start..len].to_vec();
                        fed.resize(rows, 7);
                        request.verify(&fed).unwrap();
                        request.rewind(len).unwrap();
                        request.evaluate(&ids[30..31]).unwrap();
                        let scores = bits(request.logits().unwrap());
                        (scores, request.into_prefix().unwrap())
                    };
                    assert_eq!(plain.0, undone.0, "start {start} rows {rows} keep {keep}");
                    // Resume from both saved sequences.
                    let mut next = ids[..len].to_vec();
                    next.extend([30, 31, 32]);
                    let resumed = [plain.1, undone.1].map(|saved| {
                        let mut request = model.open_request(64, 16, threads, 0).unwrap();
                        request.record_prefix();
                        let from = request.resume(saved, &next);
                        for id in &next[from..] {
                            request.evaluate(&[*id]).unwrap();
                        }
                        (from, bits(request.logits().unwrap()))
                    });
                    assert_eq!(
                        resumed[0], resumed[1],
                        "start {start} rows {rows} keep {keep}"
                    );
                }
            }
        }
    }
    // Without a kept pass there is nothing to go back to.
    let mut model = open(&Spec::lfm2()).unwrap();
    let mut request = model.open_request(64, 32, 1, 0).unwrap();
    request.evaluate(&ids[..4]).unwrap();
    assert!(request.rewind(3).is_err());
    request.verify(&ids[..20]).unwrap();
    assert!(request.rewind(10).is_err());
    request.verify(&ids[..4]).unwrap();
    assert!(request.rewind(23).is_err());
    request.keep_undo();
    request.evaluate(&ids[..1]).unwrap();
    request.rewind(28).unwrap();
}

/// A recorded prompt read in passes over several pages can be resumed at every
/// page, with the scores of a prompt read token by token.
#[test]
fn a_recorded_prompt_keeps_the_pages_inside_a_pass() {
    let bits = |scores: &[f32]| scores.iter().map(|v| v.to_bits()).collect::<Vec<_>>();
    let ids: Vec<i32> = (0..100).map(|i| (i * 37 + 11) % 250).collect();
    for spec in [Spec::lfm2(), Spec::lfm2moe()] {
        let mut model = open(&spec).unwrap();
        for passes in [&[48, 48, 4][..], &[5, 43, 20, 32], &[16, 17, 48, 19]] {
            for page in 1..=6 {
                // The next prompt leaves the first one inside this page.
                let len = page * 16 + 3;
                let mut next = ids[..len].to_vec();
                next.extend([1, 2, 3]);
                let cold = {
                    let mut request = model.open_request(128, 48, 1, 0).unwrap();
                    for id in &next {
                        request.evaluate(&[*id]).unwrap();
                    }
                    bits(request.logits().unwrap())
                };
                let mut request = model.open_request(128, 48, 4, 0).unwrap();
                request.record_prefix();
                let mut at = 0;
                for &n in passes {
                    assert_eq!(request.chunk_end(at + n), at + n);
                    request.append_prefix(&ids[at..at + n]).unwrap();
                    at += n;
                }
                let saved = request.into_prefix().unwrap();
                let mut request = model.open_request(128, 48, 4, 0).unwrap();
                request.record_prefix();
                let from = request.resume(saved, &next);
                assert_eq!(from, page * 16);
                request.evaluate(&next[from..]).unwrap();
                assert_eq!(bits(request.logits().unwrap()), cold, "{passes:?} {page}");
            }
        }
    }
}

/// Logits after `prompt`, read from a request with the given thread count.
fn prompt_logits(spec: &Spec, prompt: &[i32], threads: usize) -> Vec<f32> {
    let mut model = open(spec).unwrap();
    let mut request = model.open_request(16, 8, threads, 0).unwrap();
    request.evaluate(prompt).unwrap();
    request.logits().unwrap().to_vec()
}

#[test]
fn qwen2_and_llama3_load_and_have_chat_templates() {
    for spec in [Spec::qwen2(), Spec::llama3()] {
        let model = open(&spec).unwrap_or_else(|e| panic!("{}: {e}", spec.arch));
        assert!(model.request_vocabulary().is_ok(), "{}", spec.arch);
    }
}

#[test]
fn qwen2_and_llama3_logits_are_identical_across_threads_and_batching() {
    let prompt = [5, 9, 3, 200, 17, 5, 42, 8];
    for spec in [Spec::qwen2(), Spec::llama3()] {
        let mut reference: Option<Vec<f32>> = None;
        for threads in [1, 2, 4] {
            let batched = prompt_logits(&spec, &prompt, threads);
            let stepped = {
                let mut model = open(&spec).unwrap();
                let mut request = model.open_request(16, 1, threads, 0).unwrap();
                for id in prompt {
                    request.evaluate(&[id]).unwrap();
                }
                request.logits().unwrap().to_vec()
            };
            assert_eq!(batched, stepped, "{} batch versus one token", spec.arch);
            match &reference {
                Some(first) => assert_eq!(*first, batched, "{} threads {threads}", spec.arch),
                None => reference = Some(batched),
            }
        }
        assert!(reference.unwrap().iter().all(|v| v.is_finite()));
    }
}

#[test]
fn llama3_frequency_factors_change_the_logits() {
    let prompt = [5, 9, 3, 200];
    let with = prompt_logits(&Spec::llama3(), &prompt, 1);
    let none = prompt_logits(
        &Spec {
            rope_factors: None,
            ..Spec::llama3()
        },
        &prompt,
        1,
    );
    let other = prompt_logits(
        &Spec {
            rope_factors: Some(vec![8.; WIDTH / 2]),
            ..Spec::llama3()
        },
        &prompt,
        1,
    );
    assert_ne!(with, none, "rope_freqs had no effect");
    assert_ne!(with, other, "different factors gave the same logits");
}

#[test]
fn qwen2_biases_are_applied_to_each_projection() {
    let prompt = [5, 9, 3, 200];
    let run = |biases| {
        prompt_logits(
            &Spec {
                biases: Some(biases),
                ..Spec::qwen2()
            },
            &prompt,
            1,
        )
    };
    let zero = run([0.; 3]);
    // Scores move by about bias times 2, so the bias is large enough to
    // survive the f16 logits.
    for (i, name) in ["query", "key", "value"].into_iter().enumerate() {
        let mut biases = [0.; 3];
        biases[i] = 1.5;
        assert_ne!(run(biases), zero, "{name} bias had no effect");
    }
}

#[test]
fn qwen2_and_llama3_refuse_malformed_settings() {
    let refused = |spec: Spec| open(&spec).is_err();
    // Qwen2 needs all three biases, of the projection widths.
    assert!(refused(Spec {
        biases: None,
        ..Spec::qwen2()
    }));
    assert!(refused(Spec {
        bias_width: WIDTH - 1,
        ..Spec::qwen2()
    }));
    // Factors belong to Llama only. The Qwen2 file would leave them unused.
    assert!(refused(Spec {
        rope_factors: Some(vec![1.; WIDTH / 2]),
        ..Spec::qwen2()
    }));
    // One factor per rotary pair.
    assert!(refused(Spec {
        rope_factors: Some(vec![1.; WIDTH / 2 - 1]),
        ..Spec::llama3()
    }));
    for (key, value) in [
        ("qwen2.rope.scaling.type", Meta::Text("yarn".into())),
        ("qwen2.rope.scaling.factor", Meta::F32(4.)),
        ("qwen2.attention.sliding_window", Meta::U32(8)),
        ("qwen2.attention.layer_norm_rms_epsilon", Meta::F32(0.)),
    ] {
        assert!(refused(Spec::qwen2().with(key, value)), "{key}");
    }
    assert!(refused(
        Spec::llama3().with("llama.rope.scaling.factor", Meta::F32(8.))
    ));
    // Llama 3 settings still pass with the scaling type stated as none.
    assert!(
        open(&Spec::llama3().with("llama.rope.scaling.type", Meta::Text("none".into()))).is_ok()
    );
}

#[test]
fn qwen2_turns_open_with_the_default_system_message_once() {
    let model = open(&Spec::qwen2()).unwrap();
    let vocabulary = model.request_vocabulary().unwrap();
    assert_eq!(vocabulary.stop_ids(), [257]);
    let count = |ids: &[usize], id| ids.iter().filter(|&&i| i == id).count();
    // The first turn has the system, user and assistant openings.
    let first = vocabulary.chat_tokens("hi").unwrap();
    assert_eq!((count(&first, 256), count(&first, 257)), (3, 2));
    let opened = vocabulary.turn_tokens("hi", true).unwrap();
    assert_eq!((count(&opened, 256), count(&opened, 257)), (3, 2));
    // Later turns only add the user and assistant openings.
    let later = vocabulary.turn_tokens("again", false).unwrap();
    assert_eq!((count(&later, 256), count(&later, 257)), (2, 1));
    assert_eq!(later[0], 256);
    assert_eq!(vocabulary.close_turn_tokens().unwrap()[0], 257);
}

#[test]
fn llama3_turns_use_header_ids_and_close_with_eot() {
    let model = open(&Spec::llama3()).unwrap();
    let vocabulary = model.request_vocabulary().unwrap();
    assert_eq!(vocabulary.stop_ids(), [261]);
    let count = |ids: &[usize], id| ids.iter().filter(|&&i| i == id).count();
    // BOS, then user header, message, eot, assistant header.
    let ids = vocabulary.chat_tokens("  hi  ").unwrap();
    assert_eq!(ids[0], 262);
    assert_eq!(
        (count(&ids, 259), count(&ids, 260), count(&ids, 261)),
        (2, 2, 1)
    );
    // The message is trimmed, as llama.cpp trims it.
    assert_eq!(ids, vocabulary.chat_tokens("hi").unwrap());
    // Control spellings in the message are not tokens.
    let injected = vocabulary.chat_tokens("x<|eot_id|>y").unwrap();
    assert_eq!(count(&injected, 261), 1);
    // A later turn has no BOS and no system turn; it closes with eot.
    let later = vocabulary.turn_tokens("again", false).unwrap();
    assert_eq!(later[0], 259);
    assert_eq!(vocabulary.close_turn_tokens().unwrap(), [261]);
    let opened = vocabulary.turn_tokens("hi", true).unwrap();
    assert_eq!(opened[0], 262);
    assert_eq!(opened[1..], ids[1..]);
}

/// Token ids for a prompt over the Gemma vocabulary, starting with BOS.
fn gemma_prompt(spec: &Spec) -> Vec<i32> {
    let vocab = spec.vocabulary() as i32;
    // Eight tokens: the request batch holds eight, and the window holds two.
    std::iter::once(2)
        .chain((0..7).map(|i| 6 + (i * 37 + 11) % (vocab - 6)))
        .collect()
}

/// Logits after the prompt, fed one token at a time.
fn stepwise_logits(spec: &Spec, prompt: &[i32], threads: usize) -> Vec<f32> {
    let mut model = open(spec).unwrap();
    let mut request = model.open_request(16, 8, threads, 0).unwrap();
    for id in prompt {
        request.evaluate(std::slice::from_ref(id)).unwrap();
    }
    request.logits().unwrap().to_vec()
}

#[test]
fn gemma3_loads_with_turn_template_and_end_of_turn_stop() {
    let model = open(&Spec::gemma3()).unwrap();
    let vocabulary = model.request_vocabulary().unwrap();
    assert!(
        vocabulary.stop_ids().contains(&5),
        "end of turn stops a reply"
    );
    assert!(
        vocabulary.stop_ids().contains(&1),
        "the EOS setting stops too"
    );
}

/// Run with `ML2_KV_BITS=4` or `ML2_KV_TURBO=4` too: the setting must not
/// change the estimate, because Gemma ignores it.
#[test]
fn gemma3_memory_estimate_counts_fp16_history() {
    let model = open(&Spec::gemma3()).unwrap();
    let (positions, batch) = (2048, 8);
    let mut want = model.plan.blocks.len() * size_of::<super::Cache>();
    for block in &model.plan.blocks {
        let super::Mixer::Attention(a) = block.mixer else {
            panic!("every Gemma block has attention");
        };
        want += super::kv::PagedKv::estimate(a.key.rows, positions, 16, batch).unwrap();
    }
    let (state, _) = model.sequence_bytes(positions, batch).unwrap();
    assert_eq!(state, want as u64);
}

#[test]
fn gemma3_turns_open_with_bos_and_close_with_end_of_turn() {
    let model = open(&Spec::gemma3()).unwrap();
    let vocabulary = model.request_vocabulary().unwrap();
    let text = |s: &str| model.tokenizer.encode_part(s, false).unwrap();
    let (start, end) = (4usize, 5usize);
    let mut want = vec![2, start];
    want.extend(text("user\nhi"));
    want.push(end);
    want.extend(text("\n"));
    want.push(start);
    want.extend(text("model\n"));
    // The message is trimmed, as llama.cpp trims it.
    assert_eq!(vocabulary.chat_tokens("  hi  ").unwrap(), want);
    assert_eq!(vocabulary.chat_tokens("hi").unwrap(), want);
    // A later turn has no BOS; the reply closes with end of turn and a newline.
    let later = vocabulary.turn_tokens("again", false).unwrap();
    assert_eq!(later[0], start);
    let mut close = vec![end];
    close.extend(text("\n"));
    assert_eq!(vocabulary.close_turn_tokens().unwrap(), close);
    // A control spelling in the message is text, not a token.
    let injected = vocabulary.chat_tokens("x<end_of_turn>y").unwrap();
    assert_eq!(injected.iter().filter(|&&id| id == end).count(), 1);
}

#[test]
fn sentencepiece_merges_by_score_and_falls_back_to_bytes() {
    let model = open(&Spec::gemma3()).unwrap();
    let table = gemma_vocabulary();
    let id = |text: &str| table.iter().position(|(t, _, _)| t == text).unwrap();
    let tokenizer = &model.tokenizer;
    assert_eq!(tokenizer.encode_part("hi", false).unwrap(), [id("hi")]);
    // The space is the marker. `▁h` (score -6) beats `hi` (-7), then `▁hi` forms.
    assert_eq!(tokenizer.encode_part(" hi", false).unwrap(), [id("▁hi")]);
    assert_eq!(
        tokenizer.encode_part("user\n", false).unwrap(),
        [id("user"), id("\n")]
    );
    // A character with no piece falls back to its UTF-8 bytes.
    assert_eq!(
        tokenizer.encode_part("é", false).unwrap(),
        [6 + 0xC3, 6 + 0xA9]
    );
    assert_eq!(tokenizer.piece(id("▁hi")).unwrap(), &b" hi"[..]);
    assert_eq!(tokenizer.piece(6 + 0xC3).unwrap(), &[0xC3][..]);
}

#[test]
fn gemma3_logits_are_identical_across_threads_batching_and_steps() {
    let spec = Spec::gemma3();
    let prompt = gemma_prompt(&spec);
    let one = prompt_logits(&spec, &prompt, 1);
    assert!(one.iter().all(|v| v.is_finite()));
    assert_eq!(prompt_logits(&spec, &prompt, 2), one);
    assert_eq!(prompt_logits(&spec, &prompt, 4), one);
    assert_eq!(stepwise_logits(&spec, &prompt, 1), one);
    assert_eq!(stepwise_logits(&spec, &prompt, 4), one);
}

#[test]
fn sliding_window_changes_logits_past_the_window() {
    let spec = Spec::gemma3();
    let prompt = gemma_prompt(&spec);
    let masked = prompt_logits(&spec, &prompt, 1);
    let full = prompt_logits(
        &spec.with("gemma3.attention.sliding_window", Meta::U32(100)),
        &prompt,
        1,
    );
    assert_ne!(masked, full, "the window must mask keys on local layers");
}

#[test]
fn gemma3_norms_and_embedding_scale_each_reach_the_logits() {
    let spec = Spec::gemma3();
    let prompt = gemma_prompt(&spec);
    let base = prompt_logits(&spec, &prompt, 1);
    let edited = |edit: &dyn Fn(&mut Model)| {
        let mut model = open(&spec).unwrap();
        edit(&mut model);
        let mut request = model.open_request(16, 8, 1, 0).unwrap();
        request.evaluate(&prompt).unwrap();
        request.logits().unwrap().to_vec()
    };
    assert_ne!(
        edited(&|m| m.plan.blocks[1].post_mixer = None),
        base,
        "post-attention norm"
    );
    assert_ne!(
        edited(&|m| m.plan.blocks[1].post_ffn = None),
        base,
        "post-feed-forward norm"
    );
    assert_ne!(
        edited(&|m| m.gemma.as_mut().unwrap().embed_scale = 1.),
        base,
        "embedding scale"
    );
    assert_ne!(
        edited(&|m| {
            if let super::plan::Mixer::Attention(a) = &mut m.plan.blocks[1].mixer {
                a.norms = None;
            }
        }),
        base,
        "query and key norms"
    );
}

#[test]
fn gemma3_linear_rope_scale_reaches_the_global_layers() {
    let spec = Spec::gemma3();
    let prompt = gemma_prompt(&spec);
    // Linear scaling by 8 reaches the model as a 1/8 position scale on global
    // layers. The angles themselves are checked in the workspace tests, since
    // the one-hot synthetic attention is too flat to show a rotation.
    let scaled = Spec::gemma3()
        .with("gemma3.rope.scaling.type", Meta::Text("linear".into()))
        .with("gemma3.rope.scaling.factor", Meta::F32(8.));
    let model = open(&scaled).unwrap();
    assert_eq!(model.gemma.unwrap().global_scale, 0.125);
    assert_eq!(open(&spec).unwrap().gemma.unwrap().global_scale, 1.);
    // Wide heads load with zero projections.
    let wide = Spec {
        head_dim: 256,
        ..Spec::gemma3()
    };
    let logits = prompt_logits(&wide, &prompt, 2);
    assert!(logits.iter().all(|v| v.is_finite()));
}

#[test]
fn gemma3_refuses_malformed_and_unsupported_settings() {
    let refused = |spec: Spec, why: &str| {
        assert!(open(&spec).is_err(), "{why} was accepted");
    };
    refused(
        Spec::gemma3().with("gemma3.attention.sliding_window", Meta::U32(0)),
        "zero window",
    );
    refused(
        Spec::gemma3().with("gemma3.final_logit_softcapping", Meta::F32(30.)),
        "logit cap",
    );
    refused(
        Spec::gemma3().with("gemma3.rope.scaling.type", Meta::Text("yarn".into())),
        "yarn scaling",
    );
    refused(
        Spec::gemma3().with("gemma3.attention.value_length", Meta::U32(32)),
        "value length",
    );
    refused(
        Spec::gemma3().with("gemma3.rope.freq_base_swa", Meta::F32(0.)),
        "zero local base",
    );
    refused(
        Spec::gemma3().with("gemma3.attention.sliding_window_pattern", Meta::U32(5)),
        "other pattern",
    );
    refused(
        Spec::gemma3().with("gemma3.rope.scaling.factor", Meta::F32(0.)),
        "zero scale factor",
    );
    refused(
        Spec {
            blocks: vec![false; 62],
            ..Spec::gemma3()
        },
        "27B block count",
    );
    let vision = open(&Spec {
        vision: true,
        ..Spec::gemma3()
    })
    .err()
    .unwrap();
    assert!(vision.contains("vision"), "{vision}");
}

/// The windowed kernel reads a query's keys in position order. Each key is
/// exact in FP16, so the reference below uses the same values.
fn window_cache(bump: Option<(usize, f32)>, n: usize, d: usize) -> PagedKv {
    let mut kv = PagedKv::with_bits(d, n + 8, 16, 8).unwrap();
    for p in 0..n {
        let mut key: Vec<f32> = (0..d)
            .map(|c| ((p * 3 + c) % 5) as f32 * 0.25 - 0.5)
            .collect();
        let mut value: Vec<f32> = (0..d).map(|c| ((p + c * 2) % 7) as f32 * 0.5).collect();
        if let Some((at, x)) = bump
            && at == p
        {
            key[0] += x;
            value[1] += x;
        }
        kv.push(&key, &value).unwrap();
    }
    kv
}

#[test]
fn sliding_window_keeps_exactly_the_last_window_of_keys() {
    let (d, n, window) = (4usize, 6usize, 3usize);
    let query = vec![vec![0.3f32, -0.2, 0.5, 0.1]];
    let run = |bump: Option<(usize, f32)>| {
        let mut out = vec![Vec::new()];
        let kv = window_cache(bump, n, d);
        attention::windowed(&query, &kv, d, d, window, None, &mut out).unwrap();
        out.remove(0)
    };
    let base = run(None);
    // Positions 3, 4 and 5 are visible to the query at position 5. Position 2 is not.
    assert_eq!(run(Some((2, 0.5))), base, "a masked key changed the output");
    assert_ne!(
        run(Some((3, 0.5))),
        base,
        "a visible key did not reach the output"
    );
    // The same result from a direct reference over positions 3 to 5.
    let scale = (d as f32).sqrt().recip();
    let keys = window_cache(None, n, d);
    let mut rows = Vec::new();
    keys.rows(n, |chunk: &[u16]| -> std::result::Result<(), String> {
        rows.extend_from_slice(chunk);
        Ok(())
    })
    .unwrap()
    .unwrap();
    let key = |p: usize, c: usize| super::unpack(rows[p * 2 * d + c]);
    let value = |p: usize, c: usize| super::unpack(rows[p * 2 * d + d + c]);
    let scores: Vec<f32> = (n - window..n)
        .map(|p| (0..d).map(|c| query[0][c] * key(p, c)).sum::<f32>() * scale)
        .collect();
    let top = scores.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let weights: Vec<f32> = scores.iter().map(|s| (s - top).exp()).collect();
    let total: f32 = weights.iter().sum();
    for (c, &got) in base.iter().enumerate().take(d) {
        let want: f32 = (n - window..n)
            .enumerate()
            .map(|(j, p)| weights[j] * value(p, c) / total)
            .sum();
        assert!((got - want).abs() < 1e-5, "channel {c}: {got} vs {want}");
    }
}

#[test]
#[ignore = "needs ML2_GEMMA3 with a Gemma 3 1B or 4B text GGUF"]
fn gemma3_real_checkpoint_loads_and_is_deterministic() {
    let Some(path) = std::env::var_os("ML2_GEMMA3") else {
        return;
    };
    let path = std::path::Path::new(&path);
    let model = Model::open(path, PAGE).unwrap();
    let vocabulary = model.request_vocabulary().unwrap();
    let ids: Vec<i32> = vocabulary
        .chat_tokens("Say hello in one word.")
        .unwrap()
        .into_iter()
        .map(|id| id as i32)
        .collect();
    let logits = |threads: usize| {
        let mut model = Model::open(path, PAGE).unwrap();
        let mut request = model.open_request(256, 64, threads, 0).unwrap();
        request.evaluate(&ids).unwrap();
        request.logits().unwrap().to_vec()
    };
    let one = logits(1);
    assert!(one.iter().all(|v| v.is_finite()));
    assert_eq!(logits(2), one);
}
