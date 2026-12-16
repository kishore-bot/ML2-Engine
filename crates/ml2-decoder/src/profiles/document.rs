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
