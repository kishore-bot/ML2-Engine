//! Checks for GGUF files outside the digest list. A digest vouched for the
//! shapes and math of a listed file. Here the metadata and tensors must, so
//! anything the decoder would silently ignore is rejected.
use super::{Result, plan::Ffn, plan::Mixer, plan::Plan};
use crate::Tokenizer;
use ml_tensor::gguf::{Kind, Span, Value};
use std::collections::HashMap;

pub(super) fn arch(m: &HashMap<&str, Value<'_>>) -> Option<&'static str> {
    match m.get("general.architecture") {
        Some(Value::Text(name)) => ["qwen3", "qwen2", "gemma3", "lfm2", "lfm2moe", "llama"]
            .into_iter()
            .find(|known| known == name),
        _ => None,
    }
}

/// Array settings whose content the decoder does not need: the plan reads
/// head counts and feed-forward widths from the tensor shapes.
const SHAPE_ARRAYS: [&str; 3] = [
    "attention.head_count",
    "attention.head_count_kv",
    "feed_forward_length",
];

/// Reject metadata that asks for math the decoder does not implement.
/// `opaque` lists the keys whose values the parser could not read as scalars.
pub(super) fn metadata(
    m: &HashMap<&str, Value<'_>>,
    opaque: &[&str],
    arch: &str,
    (width, head): (usize, usize),
    blocks: usize,
    tensors: usize,
) -> Result<()> {
    // Every block owns several tensors. This also bounds the plan allocation.
    if blocks == 0 || blocks > tensors {
        return Err("block count disagrees with the tensor table".into());
    }
    // The 27B model (62 blocks) scales attention by its embedding width, not
    // by the head size. Refuse it rather than guess. The sliding window is
    // required: a file without one is not read as all-global by guess.
    if arch == "gemma3" {
        if blocks == 62 {
            return Err("Gemma 3 27B is not supported: its attention scale differs".into());
        }
        if !matches!(m.get("gemma3.attention.sliding_window"), Some(Value::Uint(n)) if *n > 0) {
            return Err("Gemma 3 file has no sliding window".into());
        }
    }
    // A setting stored as an array or an exotic integer type cannot be
    // compared with what the decoder implements, so it is not ignored.
    for key in opaque {
        if let Some(name) = key.strip_prefix(arch).and_then(|key| key.strip_prefix('.'))
            && !SHAPE_ARRAYS.contains(&name)
        {
            return Err(format!("unsupported model setting {key}"));
        }
    }
    for (key, value) in m {
        let Some(name) = key.strip_prefix(arch).and_then(|key| key.strip_prefix('.')) else {
            continue;
        };
        let supported = match name {
            // Gemma 3: the local base, the global linear scale, and the window.
            "rope.freq_base_swa" if arch == "gemma3" => {
                matches!(value, Value::Float(v) if v.is_finite() && *v > 0.)
            }
            "rope.scaling.factor" if arch == "gemma3" => {
                matches!(value, Value::Float(v) if v.is_finite() && *v > 0.)
            }
            "attention.sliding_window" if arch == "gemma3" => {
                matches!(value, Value::Uint(n) if *n > 0)
            }
            // The 5:1 local/global pattern is fixed by the code, not read.
            "attention.sliding_window_pattern" if arch == "gemma3" => {
                matches!(value, Value::Uint(6))
            }
            // Gemma 3 has no logit cap. A non-zero cap would change the logits.
            "final_logit_softcapping" if arch == "gemma3" => {
                matches!(value, Value::Float(v) if *v == 0.)
            }
            "rope.dimension_count" | "attention.key_length" | "attention.value_length" => {
                matches!(value, Value::Uint(n) if *n as usize == head)
            }
            "rope.scaling.type" => {
                matches!(value, Value::Text("none"))
                    || (arch == "gemma3" && matches!(value, Value::Text("linear")))
            }
            // Only the three-tap window is implemented.
            "shortconv.l_cache" => matches!(value, Value::Uint(3)),
            // Expert routing is implemented for sigmoid gating with the bias
            // added to the probabilities for selection only.
            "expert_gating_func" => matches!(value, Value::Uint(2)),
            "expert_count"
            | "expert_used_count"
            | "expert_feed_forward_length"
            | "leading_dense_block_count" => matches!(value, Value::Uint(n) if *n > 0),
            "rope.freq_base" => matches!(value, Value::Float(v) if v.is_finite() && *v > 0.),
            "attention.layer_norm_rms_epsilon" => {
                matches!(value, Value::Float(v) if v.is_finite() && *v > 0.)
            }
            // Qwen3 sizes heads by key_length. Elsewhere the heads must tile
            // the embedding exactly, or the head size would be a rounded one.
            // Gemma 3 sizes heads by key_length, which is not the embedding over heads.
            "attention.head_count" if arch != "qwen3" && arch != "gemma3" => {
                matches!(value, Value::Uint(n) if (*n as usize).checked_mul(head) == Some(width))
            }
            // Any other expert setting (weight norm or scale, group limits)
            // changes the routing math, which is not implemented.
            _ => {
                !name.starts_with("rope.scaling")
                    && !name.contains("sliding_window")
                    && !name.ends_with("_scale")
                    && !name.starts_with("expert")
                    && !name.contains("router")
            }
        };
        if !supported {
            return Err(format!("unsupported model setting {key}"));
        }
    }
    Ok(())
}

/// The turn layout an unlisted file uses. The file's template must say which.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Frame {
    /// `<|im_start|>role` ... `<|im_end|>`. `system` adds the Qwen2 default
    /// system message to the first turn.
    ChatMl { system: bool },
    /// `<|start_header_id|>role<|end_header_id|>` ... `<|eot_id|>` (Llama 3).
    Llama3,
    /// `<start_of_turn>role` ... `<end_of_turn>` (Gemma 3).
    Gemma,
}

/// The default system message of the official Qwen2 template.
pub(super) const QWEN2_SYSTEM: &str =
    "You are Qwen, created by Alibaba Cloud. You are a helpful assistant.";

/// How an unlisted file frames a chat turn. The file must name the layout.
pub(super) struct Chat {
    /// Every token that ends a reply, from the file's own metadata.
    pub stops: Vec<usize>,
    /// The `<think>` and `</think>` ids when the template has a thinking turn.
    pub thinking: Option<(usize, usize)>,
    pub frame: Frame,
}

pub(super) fn chat(m: &HashMap<&str, Value<'_>>, tokenizer: &Tokenizer) -> Result<Option<Chat>> {
    let Some(Value::Text(template)) = m.get("tokenizer.chat_template") else {
        return Ok(None);
    };
    let (frame, primary) = if template.contains("<|im_start|>") && template.contains("<|im_end|>") {
        let Ok(end) = tokenizer.control_id("<|im_end|>") else {
            return Ok(None);
        };
        if tokenizer.control_id("<|im_start|>").is_err() {
            return Ok(None);
        }
        let frame = Frame::ChatMl {
            system: template.contains(QWEN2_SYSTEM),
        };
        (frame, end)
    } else if template.contains("<|start_header_id|>")
        && template.contains("<|end_header_id|>")
        && template.contains("<|eot_id|>")
    {
        let (Ok(_), Ok(_), Ok(eot)) = (
            tokenizer.control_id("<|start_header_id|>"),
            tokenizer.control_id("<|end_header_id|>"),
            tokenizer.control_id("<|eot_id|>"),
        ) else {
            return Ok(None);
        };
        (Frame::Llama3, eot)
    } else if template.contains("<start_of_turn>") && template.contains("<end_of_turn>") {
        let (Ok(_), Ok(end)) = (
            tokenizer.control_id("<start_of_turn>"),
            tokenizer.control_id("<end_of_turn>"),
        ) else {
            return Ok(None);
        };
        (Frame::Gemma, end)
    } else {
        return Ok(None);
    };
    let mut stops = vec![primary];
    for key in [
        "tokenizer.ggml.eos_token_id",
        "tokenizer.ggml.eot_token_id",
        "tokenizer.ggml.eom_token_id",
    ] {
        match m.get(key) {
            Some(Value::Uint(id)) => stops.push(*id as usize),
            Some(_) => return Err(format!("invalid {key}")),
            None => {}
        }
    }
    if stops.iter().any(|&id| id >= tokenizer.size())
        || tokenizer.bos().is_some_and(|id| id >= tokenizer.size())
    {
        return Err("special token outside the vocabulary".into());
    }
    stops.sort_unstable();
    stops.dedup();
    let thinking = match (
        template.contains("<think>"),
        tokenizer.control_id("<think>"),
        tokenizer.control_id("</think>"),
    ) {
        (true, Ok(open), Ok(close)) => Some((open, close)),
        _ => None,
    };
    Ok(Some(Chat {
        stops,
        thinking,
        frame,
    }))
}

/// The dot kernels read quantized rows only.
fn projectable(s: Span) -> bool {
    !matches!(s.kind, Kind::F32 | Kind::F16)
}

/// Every tensor must be used, with shapes that agree with each other.
pub(super) fn shapes(
    plan: &Plan,
    tensors: usize,
    width: usize,
    head: usize,
    vocabulary: usize,
) -> Result<()> {
    let check = |ok: bool, what: &str| -> Result<()> {
        ok.then_some(())
            .ok_or_else(|| format!("tensor shape mismatch: {what}"))
    };
    let vector = |s: Span, n: usize| s.rows.checked_mul(s.cols) == Some(n);
    let matrix = |s: Span, rows: usize, cols: usize| s.rows == rows && s.cols == cols;
    check(matrix(plan.embedding, vocabulary, width), "token embedding")?;
    check(vector(plan.output_norm, width), "output norm")?;
    let mut used = 2;
    // An untied head has its own tensor, shape and quantization.
    if plan.head != plan.embedding {
        check(
            matrix(plan.head, vocabulary, width) && projectable(plan.head),
            "output head",
        )?;
        used += 1;
    }
    // Gemma 3 is the only family with post-norms. Its heads are 256 wide.
    let gemma = plan.blocks.first().is_some_and(|b| b.post_mixer.is_some());
    for b in &plan.blocks {
        check(vector(b.norm, width) && vector(b.ffn_norm, width), "norm")?;
        for post in [b.post_mixer, b.post_ffn].into_iter().flatten() {
            check(vector(post, width), "post norm")?;
            used += 1;
        }
        match b.ffn {
            Ffn::Dense { gate, up, down } => {
                let hidden = gate.rows;
                check(
                    matrix(gate, hidden, width)
                        && matrix(up, hidden, width)
                        && matrix(down, width, hidden),
                    "feed-forward",
                )?;
                check(
                    [gate, up, down].into_iter().all(projectable),
                    "feed-forward type",
                )?;
                used += 5;
            }
            Ffn::Experts(e) => {
                // The router is F32, one row of logits per expert. The bias
                // is F32 with one value per expert.
                check(
                    matrix(e.router, e.count, width) && e.router.kind == Kind::F32,
                    "router",
                )?;
                check(
                    vector(e.bias, e.count) && e.bias.kind == Kind::F32,
                    "expert bias",
                )?;
                check(
                    matrix(e.gate, e.hidden * e.count, width)
                        && matrix(e.up, e.hidden * e.count, width)
                        && e.gate.kind == e.up.kind
                        && matrix(e.down, width * e.count, e.hidden),
                    "expert stacks",
                )?;
                check(
                    [e.gate, e.up, e.down].into_iter().all(projectable),
                    "expert type",
                )?;
                check(
                    e.used >= 1 && e.used <= e.count && e.count >= 1,
                    "expert counts",
                )?;
                used += 7;
            }
        }
        match b.mixer {
            Mixer::Convolution {
                input,
                kernel,
                output,
            } => {
                // Three taps per channel, stored as [3, width], and a
                // projection that yields the gate, input and value rows.
                check(
                    width.checked_mul(3) == Some(input.rows)
                        && input.cols == width
                        && matrix(kernel, width, 3)
                        && matrix(output, width, width),
                    "convolution",
                )?;
                check(
                    projectable(input) && projectable(output),
                    "convolution type",
                )?;
                used += 3;
            }
            Mixer::Attention(a) => {
                // The attention kernels are written for these head sizes.
                // Gemma 3 runs every layer through the generic windowed kernel,
                // which takes any head size. The other kernels need 64 or 128.
                check(
                    matches!(head, 64 | 128) || (gemma && head == 256),
                    "attention head size",
                )?;
                check(
                    a.query.cols == width
                        && a.key.cols == width
                        && a.value.cols == width
                        && matrix(a.output, width, a.query.rows),
                    "attention",
                )?;
                check(
                    [a.query, a.key, a.value, a.output]
                        .into_iter()
                        .all(projectable),
                    "attention type",
                )?;
                used += 4;
                if let Some((q, k)) = a.norms {
                    check(vector(q, head) && vector(k, head), "attention norm")?;
                    used += 2;
                }
                if let Some(bias) = a.bias {
                    let [q, k, v] = bias;
                    check(
                        vector(q, a.query.rows)
                            && vector(k, a.key.rows)
                            && vector(v, a.value.rows)
                            && bias.iter().all(|s| s.kind == Kind::F32),
                        "attention bias",
                    )?;
                    used += 3;
                }
            }
        }
    }
    if let Some(factors) = plan.rope_freqs {
        check(
            vector(factors, head / 2) && factors.kind == Kind::F32,
            "rope factors",
        )?;
        used += 1;
    }
    if used != tensors {
        return Err(format!(
            "model has {tensors} tensors but the decoder uses {used}"
        ));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use ml_tensor::gguf::Kind;

    #[test]
    fn metadata_that_changes_the_math_is_rejected() {
        let check = |key: &str, value, blocks| {
            metadata(
                &HashMap::from([(key, value)]),
                &[],
                "llama",
                (16, 8),
                blocks,
                20,
            )
        };
        assert!(check("llama.rope.dimension_count", Value::Uint(8), 2).is_ok());
        assert!(check("llama.rope.dimension_count", Value::Uint(4), 2).is_err());
        assert!(check("llama.rope.scaling.factor", Value::Float(2.), 2).is_err());
        assert!(check("llama.attention.sliding_window", Value::Uint(8), 2).is_err());
        assert!(check("llama.logit_scale", Value::Float(2.), 2).is_err());
        assert!(check("general.name", Value::Text("x"), 21).is_err());
    }

    #[test]
    fn unreadable_settings_and_odd_values_are_rejected() {
        let check = |m: &[(&str, Value)], opaque: &[&str]| {
            let m: HashMap<_, _> = m.iter().copied().collect();
            metadata(&m, opaque, "lfm2", (32, 32), 2, 20)
        };
        assert!(check(&[("lfm2.shortconv.l_cache", Value::Uint(3))], &[]).is_ok());
        assert!(check(&[("lfm2.shortconv.l_cache", Value::Uint(4))], &[]).is_err());
        assert!(check(&[("lfm2.attention.head_count", Value::Uint(1))], &[]).is_ok());
        assert!(check(&[("lfm2.attention.head_count", Value::Uint(3))], &[]).is_err());
        assert!(check(&[("lfm2.rope.freq_base", Value::Float(f32::NAN))], &[]).is_err());
        assert!(check(&[("lfm2.rope.freq_base", Value::Float(1e6))], &[]).is_ok());
        assert!(
            check(
                &[("lfm2.attention.layer_norm_rms_epsilon", Value::Float(0.))],
                &[]
            )
            .is_err()
        );
        // Arrays and exotic integers are not comparable, so only shape arrays pass.
        assert!(
            check(
                &[],
                &["lfm2.attention.head_count_kv", "tokenizer.ggml.tokens"]
            )
            .is_ok()
        );
        assert!(check(&[], &["lfm2.rope.scaling.factor"]).is_err());
        assert!(check(&[], &["lfm2.attention.sliding_window"]).is_err());
        assert!(check(&[], &["lfm2.shortconv.l_cache"]).is_err());
    }

    #[test]
    fn separate_head_and_convolution_shapes_are_checked() {
        let span = |rows, cols, kind| Span {
            start: 0,
            cols,
            rows,
            kind,
            stride: cols,
        };
        let q = |rows, cols| span(rows, cols, Kind::Q8_0);
        let f = |rows, cols| span(rows, cols, Kind::F32);
        let spans = HashMap::from([
            ("token_embd.weight".to_string(), q(10, 32)),
            ("token_embd_norm.weight".to_string(), f(1, 32)),
            ("blk.0.attn_norm.weight".to_string(), f(1, 32)),
            ("blk.0.ffn_norm.weight".to_string(), f(1, 32)),
            ("blk.0.ffn_gate.weight".to_string(), q(32, 32)),
            ("blk.0.ffn_up.weight".to_string(), q(32, 32)),
            ("blk.0.ffn_down.weight".to_string(), q(32, 32)),
            ("blk.0.shortconv.in_proj.weight".to_string(), q(96, 32)),
            ("blk.0.shortconv.conv.weight".to_string(), f(32, 3)),
            ("blk.0.shortconv.out_proj.weight".to_string(), q(32, 32)),
        ]);
        let compile = |spans: &HashMap<String, Span>| {
            Plan::compile(spans.clone(), "lfm2", 1, 32, None).unwrap()
        };
        assert!(shapes(&compile(&spans), 10, 32, 32, 10).is_ok());
        for (name, bad) in [
            ("blk.0.shortconv.conv.weight", f(3, 32)),
            ("blk.0.shortconv.conv.weight", f(32, 4)),
            ("blk.0.shortconv.in_proj.weight", q(64, 32)),
            ("blk.0.shortconv.out_proj.weight", q(32, 64)),
            ("blk.0.shortconv.in_proj.weight", span(96, 32, Kind::F32)),
        ] {
            let mut changed = spans.clone();
            changed.insert(name.into(), bad);
            assert!(
                shapes(&compile(&changed), 10, 32, 32, 10).is_err(),
                "{name}"
            );
        }
        // An untied head adds one tensor of the vocabulary shape.
        let mut plan = compile(&spans);
        plan.head = span(10, 32, Kind::Q4_0);
        assert!(shapes(&plan, 11, 32, 32, 10).is_ok());
        assert!(shapes(&plan, 10, 32, 32, 10).is_err());
        plan.head = span(9, 32, Kind::Q4_0);
        assert!(shapes(&plan, 11, 32, 32, 10).is_err());
        plan.head = span(10, 32, Kind::F16);
        assert!(shapes(&plan, 11, 32, 32, 10).is_err());
    }

    #[test]
    fn unused_or_misshapen_tensors_are_rejected() {
        let span = |rows, cols| Span {
            start: 0,
            cols,
            rows,
            kind: Kind::F32,
            stride: cols * 4,
        };
        let spans = HashMap::from([
            ("token_embd.weight".to_string(), span(10, 16)),
            ("output_norm.weight".to_string(), span(1, 16)),
        ]);
        let plan = Plan::compile(spans, "llama", 0, 8, None).unwrap();
        assert!(shapes(&plan, 2, 16, 8, 10).is_ok());
        assert!(shapes(&plan, 3, 16, 8, 10).is_err());
        assert!(shapes(&plan, 2, 32, 8, 10).is_err());
        assert!(shapes(&plan, 2, 16, 8, 11).is_err());
    }
}
