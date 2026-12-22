//! Resolve the verified checkpoint once. Only offsets survive, so changing
//! between resident and streamed weights requires no pointer invalidation.
use super::{Result, Span};
use std::collections::HashMap;

pub(super) struct Plan {
    pub embedding: Span,
    /// The output projection: `output.weight` of an untied unlisted file,
    /// otherwise the token embedding.
    pub head: Span,
    pub output_norm: Span,
    /// Llama 3 per-pair frequency factors, F32 `[head / 2]`, in `rope_freqs.weight`.
    pub rope_freqs: Option<Span>,
    pub blocks: Box<[Block]>,
    pub projection_rows: usize,
    pub kv_rows: usize,
}
#[derive(Clone, Copy)]
pub(super) struct Block {
    pub norm: Span,
    pub mixer: Mixer,
    /// Gemma 3: RMS norm of the attention output, before the residual add.
    pub post_mixer: Option<Span>,
    pub ffn_norm: Span,
    pub ffn: Ffn,
    /// Gemma 3: RMS norm of the feed-forward output, before the residual add.
    pub post_ffn: Option<Span>,
}

/// Gemma 3 puts one local (sliding-window) layer before every global one
/// in each group of six: layers 0 to 4 are local, layer 5 is global.
pub(super) const GEMMA_PATTERN: usize = 6;
#[derive(Clone, Copy)]
pub(super) enum Ffn {
    Dense { gate: Span, up: Span, down: Span },
    Experts(Experts),
}
impl Ffn {
    /// The dense projections of this block. An expert block has none that
    /// are listed for timing or repacking.
    pub fn dense_spans(&self) -> Vec<Span> {
        match *self {
            Ffn::Dense { gate, up, down } => vec![gate, up, down],
            Ffn::Experts(_) => Vec::new(),
        }
    }
}
/// A mixture-of-experts feed-forward block. The stacked tensors keep every
/// expert in file layout; see [`Experts::part`].
#[derive(Clone, Copy)]
pub(super) struct Experts {
    /// F32 `[width, count]`: one row of logits per expert.
    pub router: Span,
    /// F32 `[count]`, added to the probabilities for selection only.
    pub bias: Span,
    /// `[width, hidden * count]`, quantized.
    pub gate: Span,
    /// `[width, hidden * count]`, quantized.
    pub up: Span,
    /// `[hidden, width * count]`, quantized.
    pub down: Span,
    pub count: usize,
    pub used: usize,
    pub hidden: usize,
}
/// The expert settings of a file, read from its metadata and checked against
/// the tensors by the loader.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct Moe {
    /// Blocks below this index keep a dense feed-forward.
    pub leading: usize,
    pub count: usize,
    pub used: usize,
    pub hidden: usize,
}
// Boxing the attention variant would end `Copy`, which the plan relies on.
// A model has few blocks, so the extra bytes are harmless.
#[allow(clippy::large_enum_variant)]
#[derive(Clone, Copy)]
pub(super) enum Mixer {
    Convolution {
        input: Span,
        kernel: Span,
        output: Span,
    },
    Attention(Attention),
}
#[derive(Clone, Copy)]
pub(super) struct Attention {
    pub query: Span,
    pub key: Span,
    pub value: Span,
    pub norms: Option<(Span, Span)>,
    /// Query, key and value biases, F32 (Qwen2).
    pub bias: Option<[Span; 3]>,
    pub output: Span,
    /// Gemma 3 local layer: keys more than the window back are masked, and
    /// the layer uses the local RoPE base.
    pub local: bool,
}

impl Experts {
    /// Expert `e` of one stacked tensor: its own run of rows, in file layout.
    /// Every expert read goes through here, so a later cache can key on
    /// `(layer, e)` without changing the callers.
    pub fn part(&self, stack: Span, e: usize) -> Span {
        let rows = stack.rows / self.count;
        Span {
            start: stack.start + e * rows * stack.stride,
            rows,
            ..stack
        }
    }
}

impl Plan {
    /// Every dense per-layer projection a decode step reads. The embedding is
    /// not listed: it also serves rows for lookups and the output head.
    /// Expert stacks are never listed. Repacking rewrites listed matrices in
    /// place, and an expert read through a repacked copy would be wrong.
    pub fn projection_spans(&self) -> Vec<Span> {
        let mut out = Vec::with_capacity(self.blocks.len() * 7);
        for block in self.blocks.iter() {
            if let Ffn::Dense { gate, up, down } = block.ffn {
                out.extend([gate, up, down]);
            }
            match block.mixer {
                Mixer::Convolution { input, output, .. } => out.extend([input, output]),
                Mixer::Attention(a) => out.extend([a.query, a.key, a.value, a.output]),
            }
        }
        out
    }

    pub fn compile(
        spans: HashMap<String, Span>,
        arch: &str,
        count: usize,
        head: usize,
        moe: Option<Moe>,
    ) -> Result<Self> {
        let resolve = |name: &str| {
            spans
                .get(&format!("{name}.weight"))
                .copied()
                .ok_or_else(|| format!("missing {name}"))
        };
        if head == 0 || !head.is_multiple_of(2) {
            return Err("unsupported rotary head shape".into());
        }
        // Image tensors come from a separate projector. A text-only decoder
        // would ignore them, so refuse them by name.
        if arch == "gemma3"
            && spans
                .keys()
                .any(|k| k.starts_with("v.") || k.starts_with("mm."))
        {
            return Err("vision tensors are not supported; use the text-only file".into());
        }
        let mut blocks = Vec::with_capacity(count);
        let mut projection_rows = 0;
        let mut kv_rows = 0;
        for i in 0..count {
            let get = |name: &str| resolve(&format!("blk.{i}.{name}"));
            let mixer = if spans.contains_key(&format!("blk.{i}.shortconv.conv.weight")) {
                let input = get("shortconv.in_proj")?;
                projection_rows = projection_rows.max(input.rows);
                Mixer::Convolution {
                    input,
                    kernel: get("shortconv.conv")?,
                    output: get("shortconv.out_proj")?,
                }
            } else {
                let query = get("attn_q")?;
                let key = get("attn_k")?;
                let value = get("attn_v")?;
                if key.rows == 0
                    || key.rows != value.rows
                    || !key.rows.is_multiple_of(head)
                    || !query.rows.is_multiple_of(key.rows)
                {
                    return Err("unsupported KV head shape".into());
                }
                projection_rows = projection_rows.max(query.rows);
                kv_rows = kv_rows.max(key.rows);
                Mixer::Attention(Attention {
                    query,
                    key,
                    value,
                    norms: if matches!(arch, "llama" | "qwen2") {
                        None
                    } else {
                        Some((get("attn_q_norm")?, get("attn_k_norm")?))
                    },
                    bias: if arch == "qwen2" {
                        // Bias names have no `.weight` suffix.
                        let bias = |name: &str| {
                            spans
                                .get(&format!("blk.{i}.{name}.bias"))
                                .copied()
                                .ok_or_else(|| format!("missing blk.{i}.{name}.bias"))
                        };
                        Some([bias("attn_q")?, bias("attn_k")?, bias("attn_v")?])
                    } else {
                        None
                    },
                    output: get("attn_output")?,
                    local: arch == "gemma3" && i % GEMMA_PATTERN < GEMMA_PATTERN - 1,
                })
            };
            // A block is an expert block exactly when the file says so and the
            // metadata places it past the leading dense blocks.
            let experts = spans.contains_key(&format!("blk.{i}.ffn_gate_inp.weight"));
            let expert_block = moe.is_some_and(|m| i >= m.leading);
            if experts != expert_block {
                return Err(format!("block {i} disagrees with the expert settings"));
            }
            let ffn = match moe {
                Some(m) if experts => {
                    let stack = |name: &str| -> Result<Span> {
                        let s = get(name)?;
                        if m.count == 0 || m.used == 0 || m.used > m.count || s.rows % m.count != 0
                        {
                            return Err("expert tensor does not divide into experts".into());
                        }
                        Ok(s)
                    };
                    let experts = Experts {
                        router: get("ffn_gate_inp")?,
                        bias: spans
                            .get(&format!("blk.{i}.exp_probs_b.bias"))
                            .copied()
                            .ok_or_else(|| format!("missing blk.{i}.exp_probs_b.bias"))?,
                        gate: stack("ffn_gate_exps")?,
                        up: stack("ffn_up_exps")?,
                        down: stack("ffn_down_exps")?,
                        count: m.count,
                        used: m.used,
                        hidden: m.hidden,
                    };
                    projection_rows = projection_rows.max(m.hidden);
                    Ffn::Experts(experts)
                }
                _ => {
                    let gate = get("ffn_gate")?;
                    projection_rows = projection_rows.max(gate.rows);
                    Ffn::Dense {
                        gate,
                        up: get("ffn_up")?,
                        down: get("ffn_down")?,
                    }
                }
            };
            let gemma = arch == "gemma3";
            blocks.push(Block {
                norm: get("attn_norm")?,
                mixer,
                post_mixer: if gemma {
                    Some(get("post_attention_norm")?)
                } else {
                    None
                },
                ffn_norm: get("ffn_norm")?,
                ffn,
                post_ffn: if gemma {
                    Some(get("post_ffw_norm")?)
                } else {
                    None
                },
            });
        }
        let embedding = resolve("token_embd")?;
        Ok(Self {
            embedding,
            head: embedding,
            output_norm: resolve(if matches!(arch, "lfm2" | "lfm2moe") {
                "token_embd_norm"
            } else {
                "output_norm"
            })?,
            // Only Llama reads this table. Other architectures leave it unused,
            // and the tensor count check then refuses the file.
            rope_freqs: if arch == "llama" {
                spans.get("rope_freqs.weight").copied()
            } else {
                None
            },
            blocks: blocks.into_boxed_slice(),
            projection_rows,
            kv_rows,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use ml_tensor::gguf::Kind;

    fn span(rows: usize, cols: usize) -> Span {
        Span {
            start: 0,
            cols,
            rows,
            kind: Kind::F32,
            stride: cols * 4,
        }
    }

    #[test]
    fn plan_sizes_for_largest_mixer_and_rejects_bad_kv() {
        let mut spans = HashMap::new();
        let mut add = |name: &str, rows| {
            spans.insert(format!("{name}.weight"), span(rows, 16));
        };
        add("token_embd", 100);
        add("token_embd_norm", 1);
        for i in 0..2 {
            for name in ["attn_norm", "ffn_norm", "ffn_gate", "ffn_up", "ffn_down"] {
                add(&format!("blk.{i}.{name}"), 32);
            }
        }
        add("blk.0.shortconv.conv", 16);
        add("blk.0.shortconv.in_proj", 48);
        add("blk.0.shortconv.out_proj", 16);
        for name in ["attn_q", "attn_output", "attn_q_norm", "attn_k_norm"] {
            add(&format!("blk.1.{name}"), 16);
        }
        add("blk.1.attn_k", 8);
        add("blk.1.attn_v", 8);
        let plan = Plan::compile(spans.clone(), "lfm2", 2, 8, None).unwrap();
        assert_eq!((plan.projection_rows, plan.kv_rows), (48, 8));
        assert!(matches!(plan.blocks[0].mixer, Mixer::Convolution { .. }));
        assert!(matches!(plan.blocks[1].mixer, Mixer::Attention(_)));
        spans.get_mut("blk.1.attn_v.weight").unwrap().rows = 4;
        assert!(Plan::compile(spans, "lfm2", 2, 8, None).is_err());
    }

    /// Two blocks: a dense lead block with a convolution, then an expert
    /// block with attention. Four experts of hidden width 8, two used.
    fn moe_spans() -> HashMap<String, Span> {
        let mut spans = HashMap::new();
        let mut add = |name: &str, rows, cols| {
            // Distinct offsets, so a span can be recognized in the lists.
            let start = spans.len() * 4096;
            spans.insert(
                format!("{name}.weight"),
                Span {
                    start,
                    ..span(rows, cols)
                },
            );
        };
        add("token_embd", 100, 16);
        add("token_embd_norm", 1, 16);
        for i in 0..2 {
            add(&format!("blk.{i}.attn_norm"), 1, 16);
            add(&format!("blk.{i}.ffn_norm"), 1, 16);
        }
        add("blk.0.shortconv.conv", 16, 3);
        add("blk.0.shortconv.in_proj", 48, 16);
        add("blk.0.shortconv.out_proj", 16, 16);
        add("blk.0.ffn_gate", 8, 16);
        add("blk.0.ffn_up", 8, 16);
        add("blk.0.ffn_down", 16, 8);
        for name in ["attn_q", "attn_output", "attn_q_norm", "attn_k_norm"] {
            add(&format!("blk.1.{name}"), 16, 16);
        }
        add("blk.1.attn_k", 8, 16);
        add("blk.1.attn_v", 8, 16);
        add("blk.1.ffn_gate_inp", 4, 16);
        add("blk.1.ffn_gate_exps", 32, 16);
        add("blk.1.ffn_up_exps", 32, 16);
        add("blk.1.ffn_down_exps", 64, 8);
        spans.insert(
            "blk.1.exp_probs_b.bias".into(),
            Span {
                start: 1 << 20,
                ..span(4, 1)
            },
        );
        spans
    }

    fn moe() -> Option<Moe> {
        Some(Moe {
            leading: 1,
            count: 4,
            used: 2,
            hidden: 8,
        })
    }

    #[test]
    fn expert_blocks_follow_the_metadata_and_stay_out_of_projections() {
        let spans = moe_spans();
        let plan = Plan::compile(spans.clone(), "lfm2moe", 2, 8, moe()).unwrap();
        // The expert hidden width sizes the scratch, not the stacked rows.
        assert_eq!(plan.projection_rows, 48);
        let Ffn::Experts(e) = plan.blocks[1].ffn else {
            panic!("block 1 should be a mixture of experts");
        };
        assert_eq!((e.count, e.used, e.hidden), (4, 2, 8));
        let third = e.part(e.gate, 3);
        assert_eq!(
            (third.rows, third.start),
            (8, e.gate.start + 3 * 8 * e.gate.stride)
        );
        // Only the dense block is listed for repacking. Its mixer is too.
        let listed = plan.projection_spans();
        assert_eq!(listed.len(), 3 + 4 + 2);
        for s in [e.gate, e.up, e.down, e.router] {
            assert!(!listed.iter().any(|l| l.start == s.start), "{}", s.start);
        }
        // Metadata and tensors must agree on which blocks are experts.
        assert!(Plan::compile(spans.clone(), "lfm2moe", 2, 8, None).is_err());
        let late = Some(Moe {
            leading: 2,
            ..moe().unwrap()
        });
        assert!(Plan::compile(spans.clone(), "lfm2moe", 2, 8, late).is_err());
        let early = Some(Moe {
            leading: 0,
            ..moe().unwrap()
        });
        assert!(Plan::compile(spans.clone(), "lfm2moe", 2, 8, early).is_err());
        let mut no_bias = spans.clone();
        no_bias.remove("blk.1.exp_probs_b.bias");
        assert!(Plan::compile(no_bias, "lfm2moe", 2, 8, moe()).is_err());
        let uneven = Some(Moe {
            count: 3,
            ..moe().unwrap()
        });
        assert!(Plan::compile(spans, "lfm2moe", 2, 8, uneven).is_err());
    }
}
