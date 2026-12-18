//! Prompt-lookup speculative decoding. Greedy only, opt-in via `ML2_SPEC_NGRAM`.
//! Drafts are copied from earlier text and verified by one multi-token pass.
//! A draft token is kept only when the pass's own argmax equals it, so the
//! output is the same as one-token-at-a-time greedy decoding.

/// Most draft tokens per verify pass.
pub const MAX_DRAFT: usize = 16;
/// Longest match first, then shorter. The match never needs more than this.
const MAX_MATCH: usize = 3;
const MIN_MATCH: usize = 2;

/// Draft length from `ML2_SPEC_NGRAM`. Zero, unset or unparsable is off.
pub fn parse(value: Option<&str>) -> usize {
    value
        .and_then(|v| v.trim().parse::<usize>().ok())
        .map_or(0, |n| n.min(MAX_DRAFT))
}

/// Tokens that followed the latest earlier occurrence of the history's final
/// 3 tokens, else of its final 2. At most `max` are returned. Empty when
/// nothing matches. The suffix itself never counts as a match.
pub fn draft(history: &[i32], max: usize) -> Vec<i32> {
    for n in (MIN_MATCH..=MAX_MATCH).rev() {
        if max == 0 || history.len() <= n {
            continue;
        }
        let suffix = &history[history.len() - n..];
        // Candidate window starts, latest first, all strictly before the suffix.
        let found = (0..history.len() - n)
            .rev()
            .find(|&i| &history[i..i + n] == suffix);
        if let Some(i) = found {
            let from = i + n;
            return history[from..(from + max).min(history.len())].to_vec();
        }
    }
    Vec::new()
}

/// Number of leading drafts equal to the verify pass's argmax. `predictions`
/// holds one entry per fed position: after the pending token, then after each
/// draft. The first `accepted + 1` predictions are the tokens to emit.
pub fn accepted(drafts: &[i32], predictions: &[usize]) -> usize {
    drafts
        .iter()
        .zip(predictions)
        .take_while(|&(&d, &p)| usize::try_from(d).is_ok_and(|d| d == p))
        .count()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parse_switch() {
        assert_eq!(parse(None), 0);
        assert_eq!(parse(Some("0")), 0);
        assert_eq!(parse(Some("x")), 0);
        assert_eq!(parse(Some(" 4 ")), 4);
        assert_eq!(parse(Some("999")), MAX_DRAFT);
    }

    #[test]
    fn latest_longest_match_wins() {
        // suffix [1,2,3]: occurs at 0 (then 9,9) and 4 (then 7,8)
        let h = [1, 2, 3, 9, 1, 2, 3, 7, 8, 5, 1, 2, 3];
        assert_eq!(draft(&h, 2), vec![7, 8]);
        assert_eq!(draft(&h, 5), vec![7, 8, 5, 1, 2]);
        assert_eq!(draft(&h, 0), Vec::<i32>::new());
    }

    #[test]
    fn falls_back_to_bigram_and_handles_no_match() {
        // suffix [4,5]: trigram [3,4,5] has no earlier match, bigram does.
        let h = [4, 5, 6, 7, 3, 4, 5];
        assert_eq!(draft(&h, 3), vec![6, 7, 3]);
        assert!(draft(&[1, 2, 3, 4, 5], 4).is_empty());
        assert!(draft(&[1, 2], 4).is_empty());
        assert!(draft(&[], 4).is_empty());
    }

    #[test]
    fn draft_is_clipped_at_history_end() {
        let h = [1, 2, 1, 2];
        assert_eq!(draft(&h, 8), vec![1, 2]);
    }

    #[test]
    fn accept_prefix_only() {
        assert_eq!(accepted(&[5, 6, 7], &[5, 6, 7, 9]), 3);
        assert_eq!(accepted(&[5, 6, 7], &[5, 8, 7, 9]), 1);
        assert_eq!(accepted(&[5, 6, 7], &[4, 6, 7, 9]), 0);
        assert_eq!(accepted(&[], &[4]), 0);
        assert_eq!(accepted(&[-1], &[0]), 0);
    }

    /// Fake model: next token is a function of the last two tokens, so text
    /// repeats and drafts are sometimes right and sometimes wrong.
    fn next(h: &[i32]) -> usize {
        let a = h[h.len() - 1] as usize;
        let b = if h.len() > 1 {
            h[h.len() - 2] as usize
        } else {
            0
        };
        (a * 7 + b * 3 + (a ^ b)) % 11 % 5
    }

    fn plain(prompt: &[i32], limit: usize) -> Vec<i32> {
        let mut h = prompt.to_vec();
        for _ in 0..limit {
            h.push(next(&h) as i32);
        }
        h[prompt.len()..].to_vec()
    }

    /// Mirrors the decode loop: the first token comes from a normal pass, then
    /// each step verifies [pending, drafts...] and emits predictions[..=m].
    fn speculative(prompt: &[i32], limit: usize, k: usize) -> (Vec<i32>, usize) {
        let mut h = prompt.to_vec();
        let mut out = Vec::new();
        let mut passes = 0;
        h.push(next(&h) as i32);
        out.push(*h.last().unwrap());
        while out.len() < limit {
            let room = limit - out.len() - 1;
            let drafts = draft(&h, k.min(room));
            // One pass over [pending, drafts]: prediction i follows fed token i.
            let mut fed = h.clone();
            let mut preds = vec![next(&fed)];
            for &d in &drafts {
                fed.push(d);
                preds.push(next(&fed));
            }
            passes += 1;
            let m = accepted(&drafts, &preds);
            for &p in &preds[..=m] {
                h.push(p as i32);
                out.push(p as i32);
            }
        }
        (out, passes)
    }

    #[test]
    fn speculative_equals_plain_greedy() {
        for prompt in [
            vec![1, 2, 3],
            vec![4],
            vec![0, 0, 0, 0],
            vec![3, 1, 4, 1, 5, 9],
        ] {
            for limit in [1, 2, 7, 40, 200] {
                let want = plain(&prompt, limit);
                for k in 0..=8 {
                    let (got, _) = speculative(&prompt, limit, k);
                    assert_eq!(got, want, "prompt={prompt:?} limit={limit} k={k}");
                }
            }
        }
    }

    #[test]
    fn repetitive_text_needs_fewer_passes() {
        let (got, passes) = speculative(&[1, 2, 3], 200, 6);
        assert_eq!(got.len(), 200);
        assert!(passes < 199, "passes={passes}");
    }
}
