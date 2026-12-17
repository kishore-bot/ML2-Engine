//! Checks for GGUF files outside the digest list. A digest vouched for the
//! shapes and math of a listed file. Here the metadata and tensors must, so
//! anything the decoder would silently ignore is rejected.
use super::{Result, plan::Mixer, plan::Plan};
use ml_tensor::gguf::{Span, Value};
use std::collections::HashMap;

pub(super) fn arch(m: &HashMap<&str, Value<'_>>) -> Option<&'static str> {
    match m.get("general.architecture") {
        Some(Value::Text(name)) => ["qwen3", "lfm2", "llama"]
            .into_iter()
            .find(|known| known == name),
        _ => None,
    }
}

/// Reject metadata that asks for math the decoder does not implement.
pub(super) fn metadata(
    m: &HashMap<&str, Value<'_>>,
    arch: &str,
    head: usize,
    blocks: usize,
    tensors: usize,
) -> Result<()> {
    // Every block owns several tensors. This also bounds the plan allocation.
    if blocks == 0 || blocks > tensors {
        return Err("block count disagrees with the tensor table".into());
    }
    for (key, value) in m {
        let Some(name) = key.strip_prefix(arch).and_then(|key| key.strip_prefix('.')) else {
            continue;
        };
        let supported = match name {
            "rope.dimension_count" | "attention.key_length" | "attention.value_length" => {
                matches!(value, Value::Uint(n) if *n as usize == head)
            }
            "rope.scaling.type" => matches!(value, Value::Text("none")),
            _ => {
                !name.starts_with("rope.scaling")
                    && !name.contains("sliding_window")
                    && !name.ends_with("_scale")
            }
        };
        if !supported {
            return Err(format!("unsupported model setting {key}"));
        }
    }
    Ok(())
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
    for b in &plan.blocks {
        check(vector(b.norm, width) && vector(b.ffn_norm, width), "norm")?;
        let hidden = b.gate.rows;
        check(
            matrix(b.gate, hidden, width)
                && matrix(b.up, hidden, width)
                && matrix(b.down, width, hidden),
            "feed-forward",
        )?;
        used += 5;
        match b.mixer {
            Mixer::Convolution { input, output, .. } => {
                check(input.cols == width && output.rows == width, "convolution")?;
                used += 3;
            }
            Mixer::Attention(a) => {
                check(
                    a.query.cols == width
                        && a.key.cols == width
                        && a.value.cols == width
                        && matrix(a.output, width, a.query.rows),
                    "attention",
                )?;
                used += 4;
                if let Some((q, k)) = a.norms {
                    check(vector(q, head) && vector(k, head), "attention norm")?;
                    used += 2;
                }
            }
        }
    }
    // An output head, bias or rope table would land here.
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
            metadata(&HashMap::from([(key, value)]), "llama", 8, blocks, 20)
        };
        assert!(check("llama.rope.dimension_count", Value::Uint(8), 2).is_ok());
        assert!(check("llama.rope.dimension_count", Value::Uint(4), 2).is_err());
        assert!(check("llama.rope.scaling.factor", Value::Float(2.), 2).is_err());
        assert!(check("llama.attention.sliding_window", Value::Uint(8), 2).is_err());
        assert!(check("llama.logit_scale", Value::Float(2.), 2).is_err());
        assert!(check("general.name", Value::Text("x"), 21).is_err());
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
        let plan = Plan::compile(spans, "llama", 0, 8).unwrap();
        assert!(shapes(&plan, 2, 16, 8, 10).is_ok());
        assert!(shapes(&plan, 3, 16, 8, 10).is_err());
        assert!(shapes(&plan, 2, 32, 8, 10).is_err());
        assert!(shapes(&plan, 2, 16, 8, 11).is_err());
    }
}
