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
    pub blocks: Box<[Block]>,
    pub projection_rows: usize,
    pub kv_rows: usize,
}
#[derive(Clone, Copy)]
pub(super) struct Block {
    pub norm: Span,
    pub mixer: Mixer,
    pub ffn_norm: Span,
    pub gate: Span,
    pub up: Span,
    pub down: Span,
}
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
    pub output: Span,
}

impl Plan {
    /// Every per-layer projection a decode step reads. The embedding is not
    /// listed: it also serves rows for lookups and the output head.
    pub fn projection_spans(&self) -> Vec<Span> {
        let mut out = Vec::with_capacity(self.blocks.len() * 7);
        for block in self.blocks.iter() {
            out.extend([block.gate, block.up, block.down]);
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
                    norms: if arch == "llama" {
                        None
                    } else {
                        Some((get("attn_q_norm")?, get("attn_k_norm")?))
                    },
                    output: get("attn_output")?,
                })
            };
            let gate = get("ffn_gate")?;
            projection_rows = projection_rows.max(gate.rows);
            blocks.push(Block {
                norm: get("attn_norm")?,
                mixer,
                ffn_norm: get("ffn_norm")?,
                gate,
                up: get("ffn_up")?,
                down: get("ffn_down")?,
            });
        }
        let embedding = resolve("token_embd")?;
        Ok(Self {
            embedding,
            head: embedding,
            output_norm: resolve(if arch == "lfm2" {
                "token_embd_norm"
            } else {
                "output_norm"
            })?,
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

    #[test]
    fn plan_sizes_for_largest_mixer_and_rejects_bad_kv() {
        let mut spans = HashMap::new();
        let mut add = |name: &str, rows| {
            spans.insert(
                format!("{name}.weight"),
                Span {
                    start: 0,
                    cols: 16,
                    rows,
                    kind: Kind::F32,
                    stride: 64,
                },
            );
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
        let plan = Plan::compile(spans.clone(), "lfm2", 2, 8).unwrap();
        assert_eq!((plan.projection_rows, plan.kv_rows), (48, 8));
        assert!(matches!(plan.blocks[0].mixer, Mixer::Convolution { .. }));
        assert!(matches!(plan.blocks[1].mixer, Mixer::Attention(_)));
        spans.get_mut("blk.1.attn_v.weight").unwrap().rows = 4;
        assert!(Plan::compile(spans, "lfm2", 2, 8).is_err());
    }
}
