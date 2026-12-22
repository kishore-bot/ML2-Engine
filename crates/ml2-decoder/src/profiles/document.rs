use super::Result;
pub(super) fn chat_ids(t: &crate::Tokenizer, user: &str, drop_missing: bool) -> Result<Vec<usize>> {
    let escaped = t.neutralize(user);
    let start = t.control_id("<|im_start|>")?;
    let end = t.control_id("<|im_end|>")?;
    let mut ids: Vec<_> = t.bos().into_iter().collect();
    ids.push(start);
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

/// One user turn of a transcript, ending at the generation prompt. `first`
/// adds the beginning-of-sequence marker that opens the transcript.
pub(super) fn turn_ids(t: &crate::Tokenizer, user: &str, first: bool) -> Result<Vec<usize>> {
    let escaped = t.neutralize(user);
    let start = t.control_id("<|im_start|>")?;
    let end = t.control_id("<|im_end|>")?;
    let mut ids: Vec<_> = if first {
        t.bos().into_iter().collect()
    } else {
        Vec::new()
    };
    ids.push(start);
    ids.extend(t.encode_special_with_fallback(&format!("user\n{escaped}"), true)?);
    ids.push(end);
    ids.extend(t.encode_part("\n", false)?);
    ids.push(start);
    ids.extend(t.encode_part("assistant\n", false)?);
    Ok(ids)
}

/// Closes an assistant reply that is already in the transcript as token IDs.
pub(super) fn close_turn_ids(t: &crate::Tokenizer) -> Result<Vec<usize>> {
    let mut ids = vec![t.control_id("<|im_end|>")?];
    ids.extend(t.encode_part("\n", false)?);
    Ok(ids)
}
