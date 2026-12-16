//! Preserve signs, decimal points, currencies, units and date associations.
//! Source and answer pass through the same conservative canonicalizer.
use std::collections::HashSet;

fn month(s: &str) -> Option<&'static str> {
    const MONTHS: [&str; 12] = [
        "january",
        "february",
        "march",
        "april",
        "may",
        "june",
        "july",
        "august",
        "september",
        "october",
        "november",
        "december",
    ];
    MONTHS.into_iter().find(|m| *m == s || &m[..3] == s)
}
pub(super) fn is_month(word: &str) -> bool {
    month(word).is_some()
}
fn unit(s: &str) -> Option<&str> {
    match s.trim_end_matches('s') {
        "percent" => Some("%"),
        "million" | "billion" | "thousand" | "dollar" | "euro" | "rupee" | "hour" | "minute"
        | "day" | "week" | "year" | "month" | "kg" | "km" | "gb" | "mb" | "desk" | "laptop"
        | "student" | "employee" | "seat" | "unit" | "person" | "patient" | "item" | "book"
        | "job" => Some(s.trim_end_matches('s')),
        _ => None,
    }
}

pub(super) fn facts(text: &str) -> HashSet<String> {
    scan(text).0
}

pub(super) fn scan(text: &str) -> (HashSet<String>, bool) {
    let mut repeated = false;
    let mut result = HashSet::new();
    let normalized = text.to_ascii_lowercase().replace('\u{2212}', "-");
    let mut text = normalized.as_str();
    while let Some(start) = text.find(|c: char| c.is_ascii_digit()) {
        let before = text[..start].trim_end();
        let prev = before
            .split(|c: char| !c.is_ascii_alphabetic())
            .next_back()
            .unwrap_or_default();
        let mut number = String::new();
        for c in before.chars().rev().take(2) {
            if !matches!(c, '+' | '-' | '$' | '\u{20ac}' | '\u{20b9}' | '\u{a3}') {
                break;
            }
            number.insert(0, c);
        }
        let rest = &text[start..];
        let b = rest.as_bytes();
        let mut pos = 0;
        while pos < b.len() {
            match b[pos] {
                b'0'..=b'9' => number.push(char::from(b[pos])),
                b'.' | b'/' | b':' | b'-' if b.get(pos + 1).is_some_and(u8::is_ascii_digit) => {
                    number.push(char::from(b[pos]))
                }
                b',' if b
                    .get(pos + 1..pos + 4)
                    .is_some_and(|v| v.iter().all(u8::is_ascii_digit))
                    && !b.get(pos + 4).is_some_and(u8::is_ascii_digit) => {}
                _ => break,
            }
            pos += 1;
        }
        text = &rest[pos..];
        let tail = text.trim_start();
        let next = tail
            .split(|c: char| !c.is_ascii_alphabetic())
            .next()
            .unwrap_or_default();
        if let Some(m) = month(next).or_else(|| month(prev)) {
            number.push_str(m);
        } else if tail.starts_with('%') {
            number.push('%');
        } else if let Some(u) = unit(next) {
            number.push_str(u);
        }
        repeated |= !result.insert(number);
    }
    (result, repeated)
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn date_order_is_flexible_but_values_are_bound() {
        assert_eq!(facts("12 May, 20 desks."), facts("20 desks on May 12."));
        assert_ne!(facts("20 May, 12 desks."), facts("12 May, 20 desks."));
        assert_ne!(facts("12 May"), facts("12 June"));
        assert_eq!(facts("12.5%"), facts("12.5 percent"));
        assert_ne!(facts("-12.5%"), facts("12.5%"));
        assert_ne!(facts("$2 million"), facts("$2 billion"));
        assert_ne!(facts("$1,250"), facts("1,250"));
        assert_eq!(facts("$1,250"), facts("$1250"));
        assert_ne!(facts("3.14"), facts("3 and 14"));
    }
}
