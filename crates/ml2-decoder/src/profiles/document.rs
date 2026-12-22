use super::{Result, unlisted::Frame, unlisted::QWEN2_SYSTEM};
use crate::Tokenizer;

/// The system turn that opens a transcript, if the frame has a default.
fn system_ids(t: &Tokenizer, frame: Frame) -> Result<Vec<usize>> {
    let Frame::ChatMl { system: true } = frame else {
        return Ok(Vec::new());
    };
    let start = t.control_id("<|im_start|>")?;
    let end = t.control_id("<|im_end|>")?;
    let mut ids = vec![start];
    ids.extend(t.encode_part(&format!("system\n{QWEN2_SYSTEM}"), false)?);
    ids.push(end);
    ids.extend(t.encode_part("\n", false)?);
    Ok(ids)
}

/// One user message, then the marker that opens the reply.
fn user_ids(t: &Tokenizer, user: &str, frame: Frame, drop_missing: bool) -> Result<Vec<usize>> {
    match frame {
        Frame::ChatMl { .. } => {
            let escaped = t.neutralize(user);
            let start = t.control_id("<|im_start|>")?;
            let end = t.control_id("<|im_end|>")?;
            let mut ids = vec![start];
            let turn = format!("user\n{escaped}");
            ids.extend(if drop_missing {
                t.encode_special_with_fallback(&turn, true)?
            } else {
                t.encode_special(&turn)?
            });
            ids.push(end);
            ids.extend(t.encode_part("\n", false)?);
            ids.push(start);
            ids.extend(t.encode_part("assistant\n", false)?);
            Ok(ids)
        }
        Frame::Gemma => {
            // As llama.cpp's Gemma template: the content is trimmed, and the
            // reply starts after `model`. Gemma has no separate system turn.
            let escaped = t.neutralize(user.trim_ascii());
            let start = t.control_id("<start_of_turn>")?;
            let end = t.control_id("<end_of_turn>")?;
            let mut ids = vec![start];
            let turn = format!("user\n{escaped}");
            ids.extend(if drop_missing {
                t.encode_special_with_fallback(&turn, true)?
            } else {
                t.encode_special(&turn)?
            });
            ids.push(end);
            ids.extend(t.encode_part("\n", false)?);
            ids.push(start);
            ids.extend(t.encode_part("model\n", false)?);
            Ok(ids)
        }
        Frame::Llama3 => {
            // Llama 3 trims the message, as llama.cpp does.
            let escaped = t.neutralize(user.trim_ascii());
            let header = t.control_id("<|start_header_id|>")?;
            let mut ids = vec![header];
            let turn = format!("user<|end_header_id|>\n\n{escaped}");
            ids.extend(if drop_missing {
                t.encode_special_with_fallback(&turn, true)?
            } else {
                t.encode_special(&turn)?
            });
            ids.push(t.control_id("<|eot_id|>")?);
            ids.push(header);
            ids.extend(t.encode_special("assistant<|end_header_id|>\n\n")?);
            Ok(ids)
        }
    }
}

/// A single-turn chat: the default system turn (if any), then the user.
pub(super) fn chat_ids(
    t: &Tokenizer,
    user: &str,
    drop_missing: bool,
    frame: Frame,
) -> Result<Vec<usize>> {
    let mut ids: Vec<_> = t.bos().into_iter().collect();
    ids.extend(system_ids(t, frame)?);
    ids.extend(user_ids(t, user, frame, drop_missing)?);
    Ok(ids)
}

/// One user turn of a transcript, ending at the generation prompt. `first`
/// adds the beginning-of-sequence marker and the default system turn.
pub(super) fn turn_ids(t: &Tokenizer, user: &str, first: bool, frame: Frame) -> Result<Vec<usize>> {
    let mut ids: Vec<_> = Vec::new();
    if first {
        ids.extend(t.bos());
        ids.extend(system_ids(t, frame)?);
    }
    ids.extend(user_ids(t, user, frame, true)?);
    Ok(ids)
}

/// Closes an assistant reply that is already in the transcript as token IDs.
pub(super) fn close_turn_ids(t: &Tokenizer, frame: Frame) -> Result<Vec<usize>> {
    match frame {
        Frame::ChatMl { .. } => {
            let mut ids = vec![t.control_id("<|im_end|>")?];
            ids.extend(t.encode_part("\n", false)?);
            Ok(ids)
        }
        Frame::Llama3 => Ok(vec![t.control_id("<|eot_id|>")?]),
        Frame::Gemma => {
            let mut ids = vec![t.control_id("<end_of_turn>")?];
            ids.extend(t.encode_part("\n", false)?);
            Ok(ids)
        }
    }
}
