//! English document summaries. Keep model output private until a source check.
use std::collections::HashSet;
mod facts;
use facts::facts;

fn terms(s: &str) -> HashSet<String> {
    s.split(|c: char| !c.is_alphanumeric())
        .filter(|w| w.len() >= 5)
        .map(|w| w.to_ascii_lowercase())
        .collect()
}
fn superseded(s: &str) -> bool {
    let text = s.to_ascii_lowercase();
    [
        "originally scheduled",
        "initially planned",
        "previously scheduled",
        "original deadline",
    ]
    .iter()
    .any(|phrase| text.contains(phrase))
}
fn important(s: &str) -> bool {
    let text = s.to_ascii_lowercase();
    [
        "delay",
        "because",
        "due to",
        "caused",
        "forced",
        "reason",
        "approved",
        "decided",
        "postpon",
        "cancel",
        "reschedul",
        "agreed",
        "deadline",
    ]
    .iter()
    .any(|word| text.contains(word))
}
// Only remove an obsolete, standalone plan if the source gives a dated
// replacement. Preserve a sentence describing both the change and its cause.
fn dated(s: &str) -> bool {
    s.bytes().any(|b| b.is_ascii_digit())
}
fn retired(s: &str) -> bool {
    if !superseded(s) || !has_date(s) || facts(s).len() > 1 {
        return false;
    }
    let lower = s.to_ascii_lowercase();
    ![
        "but ",
        "now ",
        "instead",
        "because",
        "due to",
        "delay",
        "moved",
        "approved",
        "changed",
        "revised",
        "reschedul",
        "postpon",
    ]
    .iter()
    .any(|word| lower.contains(word))
}
fn has_date(sentence: &str) -> bool {
    let lower = sentence.to_ascii_lowercase();
    dated(sentence)
        && (lower
            .split(|c: char| !c.is_ascii_alphabetic())
            .any(facts::is_month)
            || lower.as_bytes().windows(3).any(|w| {
                w[0].is_ascii_digit() && matches!(w[1], b'-' | b'/') && w[2].is_ascii_digit()
            }))
}
fn has_replacement(document: &str) -> bool {
    superseded(document)
        && sentences(document).any(|s| {
            if !has_date(s) || superseded(s) {
                return false;
            }
            let lower = s.to_ascii_lowercase();
            [
                "approved",
                "rescheduled",
                "revised",
                "new date",
                "moved to",
                "postponed",
                "now scheduled",
            ]
            .iter()
            .any(|w| lower.contains(w))
        })
}
fn current(document: &str) -> std::borrow::Cow<'_, str> {
    if !has_replacement(document) {
        return document.into();
    }
    let mut out = String::new();
    for s in sentences(document).filter(|s| !retired(s)) {
        if !out.is_empty() {
            out.push(' ');
        }
        out.push_str(s);
    }
    out.into()
}
pub fn prompt(document: &str, hash: &str) -> String {
    // The SmolLM2 prompt needs the original subject to resolve later
    // pronouns. Filter obsolete dates when checking its answer instead.
    if ml2_runtime::Session::is_smollm2(hash) {
        return format!("Please write a summary of the following text.\n\n{document}");
    }
    let document = current(document);
    format!(
        "Summarize the following text in one concise sentence, including the key dates, quantities and reasons. Only output the summary.\n\n{document}"
    )
}
fn sentences(text: &str) -> impl Iterator<Item = &str> {
    let mut rest = text;
    std::iter::from_fn(move || {
        rest = rest.trim_start();
        if rest.is_empty() {
            return None;
        }
        let end = rest
            .match_indices(['.', '?', '!', '\n'])
            .find_map(|(i, c)| {
                let next = i + c.len();
                (c == "\n" || rest[next..].starts_with(char::is_whitespace)).then_some(next)
            })
            .unwrap_or(rest.len());
        let (sentence, tail) = rest.split_at(end);
        rest = tail;
        Some(sentence.trim())
    })
}
fn join<'a>(parts: impl Iterator<Item = &'a str>) -> String {
    let mut out = String::new();
    let mut iter = parts.peekable();
    while let Some(s) = iter.next() {
        let clause = s.trim_end_matches(['.', '!', '?']);
        if clause.is_empty() {
            continue;
        }
        if !out.is_empty() {
            out.push_str(if iter.peek().is_some() {
                ", "
            } else {
                ", and "
            });
            if let Some(tail) = clause.strip_prefix("It ") {
                out.push_str("it ");
                out.push_str(tail);
                continue;
            }
            if let Some(tail) = clause.strip_prefix("The ") {
                out.push_str("the ");
                out.push_str(tail);
                continue;
            }
        }
        out.push_str(clause);
    }
    if !out.is_empty() {
        out.push('.');
    }
    out
}
/// These are lexical checks, not proof of semantic entailment.
pub fn checked(document: &str, candidate: &[u8]) -> (String, &'static str) {
    let review = inspect(document, candidate);
    (review.answer().to_owned(), review.mode)
}

pub struct Review {
    pub proposed: String,
    pub extract: String,
    /// Half-open ranges in the original UTF-8 document, before date filtering.
    pub evidence: Vec<[usize; 2]>,
    pub mode: &'static str,
}

impl Review {
    pub fn answer(&self) -> &str {
        if self.mode == "source_extract" {
            &self.extract
        } else {
            &self.proposed
        }
    }
}

pub fn inspect(source: &str, candidate: &[u8]) -> Review {
    let text = std::str::from_utf8(candidate).unwrap_or_default().trim();
    let document = current(source);
    let filtered = matches!(document, std::borrow::Cow::Owned(_));
    let document = document.as_ref();
    // A bounded top-three selection avoids allocating and sorting all sentences.
    let mut selected = Vec::with_capacity(4);
    // Select directly from the unmodified document. Line breaks and duplicate
    // sentences must keep their own byte offsets, even after a retired date.
    for (i, s) in sentences(source)
        .enumerate()
        .filter(|(_, s)| !filtered || !retired(s))
    {
        let score = 1 + usize::from(dated(s)) + usize::from(important(s));
        let pos = selected.partition_point(|&(rank, _, _)| rank >= score);
        if pos < 3 {
            selected.insert(pos, (score, i, s));
            selected.truncate(3);
        }
    }
    selected.sort_unstable_by_key(|x| x.1);
    let mut paragraphs = text.split("\n\n").map(str::trim).filter(|s| !s.is_empty());
    let first = paragraphs.next().unwrap_or_default();
    let lead = if first.ends_with(':') && first.to_ascii_lowercase().contains("summary") {
        paragraphs.next().unwrap_or_default()
    } else {
        first
    };
    // Only edit complete clauses. An optional relative clause with new
    // commentary can be removed when it carries no source quantity.
    let mut seen = HashSet::new();
    let mut clauses = Vec::new();
    for line in sentences(lead) {
        let mut clause = line;
        if let Some((main, tail)) = line.split_once(", which ")
            && !dated(tail)
            && !important(tail)
            && !document.contains(tail.trim_end_matches('.'))
        {
            clause = main;
        }
        let values = facts(clause);
        if !values.is_empty() && values.is_subset(&seen) {
            continue;
        }
        seen.extend(values);
        clauses.push(clause);
    }
    if clauses.len() > 1 && clauses.iter().any(|s| !retired(s)) {
        clauses.retain(|s| !retired(s));
    }
    let combined;
    let normalized = if lead.ends_with(['.', '!', '?'])
        && (1..=3).contains(&clauses.len())
        && (clauses.len() > 1 || clauses[0] != lead)
    {
        combined = join(clauses.into_iter());
        &combined
    } else {
        lead
    };
    let mode = if normalized == text {
        "generated"
    } else {
        "edited_generation"
    };
    let text = normalized;
    let (generated, repeats) = facts::scan(text);
    let words = terms(text);
    let accepted = !text.is_empty()
        && text.ends_with(['.', '!', '?'])
        && sentences(text).count() == 1
        && text.split_whitespace().count() <= 64
        && !repeats
        && generated.is_subset(&facts(document))
        && words.intersection(&terms(document)).count() >= 2
        && selected.iter().all(|(_, _, s)| {
            facts(s).is_subset(&generated)
                && (!important(s) || dated(s) || !words.is_disjoint(&terms(s)))
        });
    // Keep source sentences intact. Joining them as subordinate clauses
    // can invent causal links or give a pronoun a different antecedent.
    let mut excerpt = String::new();
    let mut evidence = Vec::with_capacity(selected.len());
    for (_, _, sentence) in selected {
        let start = sentence.as_ptr() as usize - source.as_ptr() as usize;
        evidence.push([start, start + sentence.len()]);
        if !excerpt.is_empty() {
            excerpt.push(' ');
        }
        excerpt.push_str(sentence);
        if !sentence.ends_with(['.', '?', '!']) {
            excerpt.push('.');
        }
    }
    Review {
        proposed: text.to_owned(),
        extract: excerpt,
        evidence,
        mode: if accepted { mode } else { "source_extract" },
    }
}
#[cfg(test)]
mod tests {
    use super::*;
    const MEMO: &str = "The store was originally scheduled for 8 May. A storm delayed the move. The team approved 12 May. It has 20 desks.";
    #[test]
    fn evidence_keeps_original_offsets_after_a_revision() {
        let source = "Café opening was originally scheduled for 8 May.\nThe team approved 12 May.\nCafé seats 30.\nCafé seats 30.";
        let review = inspect(source, b"The team approved 8 May.");
        assert_eq!(review.mode, "source_extract");
        assert_eq!(review.proposed, "The team approved 8 May.");
        let parts: Vec<_> = review
            .evidence
            .iter()
            .map(|&[a, b]| &source[a..b])
            .collect();
        assert_eq!(
            parts,
            [
                "The team approved 12 May.",
                "Café seats 30.",
                "Café seats 30."
            ]
        );
        assert!(review.evidence[1][1] < review.evidence[2][0]);
        assert_eq!(parts.join(" "), review.answer());
    }
    #[test]
    fn decimal_points_survive_clause_segmentation() {
        assert_eq!(
            sentences("Cost 3.14 today. New date.").collect::<Vec<_>>(),
            ["Cost 3.14 today.", "New date."]
        );
    }
    #[test]
    fn reject_meta_and_hallucinated_facts() {
        for output in [
            "I summarized the notes.",
            "A storm delayed the move to 12 May with 21 desks.",
            "The store has 20 desks.",
        ] {
            let (s, kind) = checked(MEMO, output.as_bytes());
            assert_eq!(kind, "source_extract");
            assert!(
                s.contains("storm")
                    && s.contains("12 May")
                    && s.contains("20 desks")
                    && !s.contains("8 May")
            );
        }
    }
    #[test]
    fn obsolete_and_swapped_dates_cannot_pass() {
        let source = prompt(MEMO, "other");
        assert!(!source.contains("8 May") && source.contains("12 May"));
        for s in [
            "A storm moved the store from 8 May to 12 May with 20 desks.",
            "A storm moved the store to 20 May with 12 desks.",
            "A storm moved the store to 12 June with 20 desks.",
        ] {
            assert_eq!(checked(MEMO, s.as_bytes()).1, "source_extract");
        }
        let mixed = "Originally scheduled for 8 May, it moved to 12 May because of a storm.";
        assert_eq!(current(mixed), mixed);
        let old = "The original deadline was 8 May. There are 20 desks.";
        assert_eq!(current(old), old);
    }
    #[test]
    fn preserve_subject_from_superseded_schedule() {
        let hash = "2e8040ceae7815abe0dcb3540b9995eaa1fa0d2ca9e797d0a635ae4433c68c2d";
        assert!(prompt(MEMO, hash).contains("The store"));
        let raw = "Here's a summary of the text:\n\nThe store was originally scheduled for 8 May. A storm delayed the move, and the team approved 12 May. The store has 20 desks.";
        let (answer, mode) = checked(MEMO, raw.as_bytes());
        assert_eq!(mode, "edited_generation");
        assert!(answer.contains("store") && answer.contains("12 May") && !answer.contains("8 May"));
    }
    #[test]
    fn suppress_repetition_and_ungrounded_commentary() {
        let bad = "A storm delayed the move, which was approved by the team on May 12. The team approved 12 May, which is 20 desks.";
        let (fallback, kind) = checked(MEMO, bad.as_bytes());
        assert_eq!(kind, "source_extract");
        assert_eq!(
            fallback,
            "A storm delayed the move. The team approved 12 May. It has 20 desks."
        );
        let source =
            "A storm delayed the move. The team approved 12 May. The new site has 20 desks.";
        let generated = "A storm delayed the move, and the team approved 12 May. The new site has 20 desks, which is a significant improvement over the original site. The team's approval was confirmed on May 12, and the new site has 20 desks.";
        let (s, mode) = checked(source, generated.as_bytes());
        assert_eq!(mode, "edited_generation");
        assert!(!s.contains("improvement") && !s.contains("May 12") && s.contains("20 desks"));
        let old = "The original deadline was 8 May. The committee approved 20 desks.";
        assert_eq!(current(old), old);
    }
    #[test]
    fn accept_supported_generation() {
        assert_eq!(
            checked(
                MEMO,
                b"A storm delayed the move to 12 May for the store with 20 desks."
            )
            .1,
            "generated"
        );
    }
}
