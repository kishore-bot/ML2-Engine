//! Plain text byte-level BPE for verified checkpoint profiles.
mod pieces;
use pieces::{MISSING, Pieces};
use regex::Regex;
type Ranks = HashMap<(u32, u32), (u32, u32)>;
use std::{
    cmp::Reverse,
    collections::{BinaryHeap, HashMap},
};
pub struct Tokenizer {
    pieces: Pieces,
    hidden_pieces: Vec<bool>,
    ranks: Ranks,
    pattern: Regex,
    bos: Option<usize>,
    /// Token spellings cut out of text before splitting, longest first as in
    /// llama.cpp, with whether the token is user-defined rather than control.
    special: Vec<(String, usize, bool)>,
    /// Newline runs have their own alternative in the split pattern.
    newline_runs: bool,
}
// GPT-style byte tokens use Latin-1 plus replacement code points starting
// at 256. Avoid hashing every character of the vocabulary and merge table.
const fn byte_map() -> [Option<u8>; 512] {
    let mut map = [None; 512];
    let mut extra = 256;
    let mut i = 0;
    while i < 256 {
        let c = if matches!(i,33..=126|161..=172|174..=255) {
            i
        } else {
            extra += 1;
            extra - 1
        };
        map[c] = Some(i as u8);
        i += 1;
    }
    map
}

fn append_piece(out: &mut Vec<u8>, s: &str) {
    static MAP: [Option<u8>; 512] = byte_map();
    let start = out.len();
    for c in s.chars() {
        let Some(&Some(byte)) = MAP.get(c as usize) else {
            // An unknown code point makes this entire spelling literal.
            // A preceding merge operand, if any, must stay decoded.
            out.truncate(start);
            out.extend_from_slice(s.as_bytes());
            return;
        };
        out.push(byte);
    }
}
struct Vocabulary {
    pieces: Pieces,
    ranks: Ranks,
}

impl Vocabulary {
    fn build(table: &[&str], merges: &[&str]) -> Result<Self, String> {
        let pieces = Pieces::build(table)?;
        u32::try_from(merges.len()).map_err(|_| "merge count overflow")?;
        let mut ranks = HashMap::with_capacity(merges.len());
        let mut pair = Vec::new();
        for (i, s) in merges.iter().enumerate() {
            let (l, r) = s.split_once(' ').ok_or("invalid merge")?;
            pair.clear();
            append_piece(&mut pair, l);
            let split = pair.len();
            append_piece(&mut pair, r);
            if let (Some(x), Some(y), Some(z)) = (
                pieces.id(&pair[..split]),
                pieces.id(&pair[split..]),
                pieces.id(pair.as_slice()),
            ) {
                ranks.entry((x, y)).or_insert((i as u32, z));
            }
        }
        Ok(Self { pieces, ranks })
    }

    // Reproduce the original character hash lookup and per-merge allocations.
    // Keep the byte alphabet and index identical across the two paths.
    #[cfg(feature = "ablation")]
    fn baseline(table: &[&str], merges: &[&str]) -> Result<Self, String> {
        let map: HashMap<char, u8> = byte_map()
            .into_iter()
            .enumerate()
            .filter_map(|(c, b)| Some((char::from_u32(c as u32)?, b?)))
            .collect();
        let decode = |s: &str| {
            s.chars()
                .map(|c| map.get(&c).copied())
                .collect::<Option<Vec<_>>>()
                .unwrap_or_else(|| s.as_bytes().to_vec())
        };
        let pieces = Pieces::build_with(table, |out, s| out.extend_from_slice(&decode(s)))?;
        u32::try_from(merges.len()).map_err(|_| "merge count overflow")?;
        let mut ranks = HashMap::new();
        for (i, s) in merges.iter().enumerate() {
            let (l, r) = s.split_once(' ').ok_or("invalid merge")?;
            let (a, b) = (decode(l), decode(r));
            if let (Some(x), Some(y), Some(z)) =
                (pieces.id(&a), pieces.id(&b), pieces.id(&[a, b].concat()))
            {
                ranks.entry((x, y)).or_insert((i as u32, z));
            }
        }
        Ok(Self { pieces, ranks })
    }
}

impl Tokenizer {
    pub(crate) fn load(header: &ml_tensor::gguf::Header<'_>) -> Result<Self, String> {
        let table = header.strings("tokenizer.ggml.tokens")?;
        let merges = header.strings("tokenizer.ggml.merges")?;
        #[cfg(feature = "ablation")]
        let vocabulary = if crate::ablation::disabled("tokenizer") {
            Vocabulary::baseline(&table, &merges)?
        } else {
            Vocabulary::build(&table, &merges)?
        };
        #[cfg(not(feature = "ablation"))]
        let vocabulary = Vocabulary::build(&table, &merges)?;
        let Vocabulary { pieces, ranks } = vocabulary;
        use ml_tensor::gguf::Value;
        let meta = header.metadata();
        let bos = match meta.get("tokenizer.ggml.add_bos_token") {
            Some(Value::Bool(true)) => match meta.get("tokenizer.ggml.bos_token_id") {
                Some(Value::Uint(id)) => Some(*id as usize),
                _ => return Err("missing BOS".into()),
            },
            _ => None,
        };
        let pattern=match meta.get("tokenizer.ggml.pre"){
            Some(Value::Text("smollm"))=>Regex::new(r"'s|'t|'re|'ve|'m|'ll|'d| ?\p{L}+|\p{N}| ?[^\s\p{L}\p{N}]+|\s+"),
            Some(Value::Text("qwen2"))=>Regex::new(r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+"),
            // Digits in groups of up to three. `\s+(?!\S)` is applied in split_words.
            Some(Value::Text("llama-bpe"))=>Regex::new(r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}{1,3}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+"),
            Some(Value::Text("lfm2"))=>Regex::new(r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}{1,3}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+"), _=>return Err("unsupported tokenizer".into())}.map_err(|e|e.to_string())?;
        // GGUF token types: 2 unknown, 3 control, 4 user-defined.
        let types = header
            .int32s("tokenizer.ggml.token_type")
            .unwrap_or_default();
        let hidden_pieces = types.iter().map(|kind| matches!(kind, 2 | 3 | 5)).collect();
        let mut special: Vec<_> = table
            .iter()
            .zip(types)
            .enumerate()
            .filter(|(_, (s, kind))| matches!(kind, 2..=4) && !s.is_empty())
            .map(|(i, (s, kind))| (s.to_string(), i, kind == 4))
            .collect();
        special.sort_by_key(|(s, ..)| Reverse(s.len()));
        let newline_runs = !matches!(meta.get("tokenizer.ggml.pre"), Some(Value::Text("smollm")));
        Ok(Self {
            special,
            newline_runs,
            pieces,
            hidden_pieces,
            ranks,
            pattern,
            bos,
        })
    }
    pub(crate) fn control_id(&self, marker: &str) -> Result<usize, String> {
        self.pieces
            .id(marker.as_bytes())
            .map(|id| id as usize)
            .ok_or_else(|| "missing template marker".into())
    }
    pub(crate) fn bos(&self) -> Option<usize> {
        self.bos
    }
    /// Break every delimiter-shaped special token in user text, such as
    /// `<image>`, so that it reads as text. The same rule as the llama.cpp path.
    pub(crate) fn neutralize(&self, user: &str) -> String {
        let mut text = user
            .replace("<|", "< |")
            .replace("[INST]", "[ INST]")
            .replace("[/INST]", "[ /INST]")
            .replace("</s>", "< /s>");
        for (marker, ..) in &self.special {
            let delimiter = marker.len() > 2
                && (marker.starts_with('<') && marker.ends_with('>')
                    || marker.starts_with('[') && marker.ends_with(']'));
            if delimiter && text.contains(marker.as_str()) {
                // Each starts with a one-byte '<' or '['.
                text = text.replace(
                    marker.as_str(),
                    &format!("{} {}", &marker[..1], &marker[1..]),
                );
            }
        }
        text
    }
    /// Text in which special-token spellings become those tokens. No BOS.
    pub(crate) fn encode_special(&self, text: &str) -> Result<Vec<usize>, String> {
        self.encode_special_with_fallback(text, false)
    }
    pub(crate) fn encode_special_with_fallback(
        &self,
        text: &str,
        drop_missing: bool,
    ) -> Result<Vec<usize>, String> {
        let mut result = Vec::new();
        self.partition(text, 0, true, drop_missing, &mut result)?;
        Ok(result)
    }
    pub(crate) fn visible_piece(&self, id: usize) -> Option<&[u8]> {
        self.piece(id).map(|piece| {
            if self.hidden_pieces.get(id).copied().unwrap_or(false) {
                &[]
            } else {
                piece
            }
        })
    }
    pub(crate) fn size(&self) -> usize {
        self.pieces.len()
    }
    pub fn piece(&self, id: usize) -> Option<&[u8]> {
        self.pieces.get(id)
    }
    #[cfg(test)]
    pub fn encode(&self, text: &str) -> Result<Vec<usize>, String> {
        self.encode_part(text, true)
    }
    pub(crate) fn encode_part(&self, text: &str, initial: bool) -> Result<Vec<usize>, String> {
        self.encode_part_with_fallback(text, initial, false)
    }
    pub(crate) fn encode_part_with_fallback(
        &self,
        text: &str,
        initial: bool,
        drop_missing: bool,
    ) -> Result<Vec<usize>, String> {
        if text.is_empty() || text.len() > 1 << 20 {
            return Err("invalid prompt".into());
        }
        let mut result: Vec<_> = self.bos.filter(|_| initial).into_iter().collect();
        self.partition(text, 0, false, drop_missing, &mut result)?;
        Ok(result)
    }
    /// User-defined spellings are always tokens. Control spellings are tokens
    /// only in templated text.
    fn partition(
        &self,
        text: &str,
        from: usize,
        control: bool,
        drop_missing: bool,
        result: &mut Vec<usize>,
    ) -> Result<(), String> {
        for (i, (marker, id, user)) in self.special.iter().enumerate().skip(from) {
            if (*user || control) && text.contains(marker.as_str()) {
                for (n, part) in text.split(marker.as_str()).enumerate() {
                    if n > 0 {
                        result.push(*id);
                    }
                    self.partition(part, i + 1, control, drop_missing, result)?;
                }
                return Ok(());
            }
        }
        self.split_words(text, drop_missing, result)
    }
    fn split_words(
        &self,
        text: &str,
        drop_missing: bool,
        result: &mut Vec<usize>,
    ) -> Result<(), String> {
        // Keep unrepresentable bytes in place until merges finish so their
        // neighbors never form pairs that did not occur in the input.
        let mut rest = text;
        while !rest.is_empty() {
            let m = self.pattern.find(rest).ok_or("unrecognized token")?;
            let mut size = m.end();
            let part = m.as_str();
            if size < rest.len()
                && part.chars().all(char::is_whitespace)
                // llama.cpp splits smollm text at digits first, so a run
                // before one is at the end of its text and stays whole.
                && if self.newline_runs {
                    !part.ends_with(['\r', '\n'])
                } else {
                    !rest[size..].starts_with(char::is_numeric)
                }
                && let Some((i, _)) = part.char_indices().next_back().filter(|(i, _)| *i > 0)
            {
                size = i;
            }
            let word = &rest.as_bytes()[..size];
            rest = &rest[size..];
            if let Some(id) = self.pieces.id(word).filter(|id| *id >= 32) {
                result.push(id as usize);
                continue;
            }
            let n = word.len();
            let mut tokens = word
                .iter()
                .map(|x| match self.pieces.id(std::slice::from_ref(x)) {
                    Some(id) => Ok(id),
                    None if drop_missing => Ok(MISSING),
                    None => Err("missing byte"),
                })
                .collect::<Result<Vec<_>, _>>()?;
            let mut next: Vec<_> = (1..=n).collect();
            let mut prev: Vec<_> = (0..n).map(|i| i.wrapping_sub(1)).collect();
            let mut heap = BinaryHeap::new();
            let enqueue = |i: usize, t: &[u32], next: &[usize], heap: &mut BinaryHeap<_>| {
                if i < n
                    && next[i] < n
                    && let Some(&(rank, out)) = self.ranks.get(&(t[i], t[next[i]]))
                {
                    heap.push(Reverse((rank, i, next[i], out)));
                }
            };
            for i in 0..n {
                enqueue(i, &tokens, &next, &mut heap);
            }
            while let Some(Reverse((rank, i, j, out))) = heap.pop() {
                if next[i] != j || self.ranks.get(&(tokens[i], tokens[j])) != Some(&(rank, out)) {
                    continue;
                }
                tokens[i] = out;
                next[i] = next[j];
                next[j] = n;
                if next[i] < n {
                    prev[next[i]] = i;
                }
                enqueue(prev[i], &tokens, &next, &mut heap);
                enqueue(i, &tokens, &next, &mut heap);
            }
            let mut i = 0;
            while i < n {
                if tokens[i] != MISSING {
                    result.push(tokens[i] as usize);
                }
                i = next[i];
            }
        }
        Ok(())
    }
}
#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn decoding_a_merge_keeps_fallback_local_to_each_operand() {
        let mut buf = Vec::new();
        append_piece(&mut buf, "\u{120}x");
        assert_eq!(buf, b" x");
        let literal = "\u{120}\u{1f642}";
        append_piece(&mut buf, literal);
        assert_eq!(&buf[..2], b" x");
        assert_eq!(&buf[2..], literal.as_bytes());
        assert_eq!(byte_map().into_iter().flatten().count(), 256);
    }

    #[cfg(feature = "ablation")]
    #[test]
    fn vocabulary_baseline_matches_merges_duplicates_and_literal_fallback() {
        let table = [
            "a",
            "b",
            "ab",
            "a",
            "\u{120}",
            "\u{120}a",
            "\u{1f642}",
            "b\u{1f642}",
        ];
        let merges = ["a b", "a b", "\u{120} a", "b \u{1f642}", "absent b"];
        let fast = Vocabulary::build(&table, &merges).unwrap();
        let baseline = Vocabulary::baseline(&table, &merges).unwrap();
        for i in 0..table.len() {
            let word = fast.pieces.get(i).unwrap();
            assert_eq!(Some(word), baseline.pieces.get(i));
            assert_eq!(fast.pieces.id(word), baseline.pieces.id(word));
        }
        assert_eq!(fast.ranks, baseline.ranks);
        assert_eq!(fast.ranks.len(), 3);
        assert_eq!(fast.ranks[&(3, 1)], (0, 2));
        assert!(Vocabulary::build(&table, &["invalid"]).is_err());
        assert!(Vocabulary::baseline(&table, &["invalid"]).is_err());
    }

    /// Byte tokens, then specials, as a GGUF header without merges.
    fn tokenizer(pre: &str, special: &[(&str, i32)]) -> Tokenizer {
        fn text(out: &mut Vec<u8>, s: &str) {
            out.extend((s.len() as u64).to_le_bytes());
            out.extend(s.as_bytes());
        }
        let mut bytes: Vec<_> = byte_map()
            .into_iter()
            .enumerate()
            .filter_map(|(c, b)| Some((b?, char::from_u32(c as u32)?.to_string())))
            .collect();
        bytes.sort_unstable();
        let mut tokens: Vec<_> = bytes.into_iter().map(|(_, s)| (s, 1)).collect();
        tokens.extend(special.iter().map(|&(s, kind)| (s.to_string(), kind)));
        let mut out = b"GGUF".to_vec();
        out.extend(3u32.to_le_bytes());
        out.extend(0u64.to_le_bytes());
        out.extend(4u64.to_le_bytes());
        for (key, strings) in [
            (
                "tokenizer.ggml.tokens",
                tokens.iter().map(|t| &t.0[..]).collect(),
            ),
            ("tokenizer.ggml.merges", vec![]),
        ] {
            text(&mut out, key);
            out.extend(9u32.to_le_bytes());
            out.extend(8u32.to_le_bytes());
            out.extend((strings.len() as u64).to_le_bytes());
            for s in strings {
                text(&mut out, s);
            }
        }
        text(&mut out, "tokenizer.ggml.token_type");
        out.extend(9u32.to_le_bytes());
        out.extend(5u32.to_le_bytes());
        out.extend((tokens.len() as u64).to_le_bytes());
        for (_, kind) in &tokens {
            out.extend(i32::to_le_bytes(*kind));
        }
        text(&mut out, "tokenizer.ggml.pre");
        out.extend(8u32.to_le_bytes());
        text(&mut out, pre);
        Tokenizer::load(&ml_tensor::gguf::Header::parse(&out).unwrap()).unwrap()
    }
    fn bytes(s: &str) -> Vec<usize> {
        s.bytes().map(usize::from).collect()
    }

    #[test]
    fn user_defined_spellings_split_text_and_control_only_in_templates() {
        let t = tokenizer("lfm2", &[("py", 4), ("python", 4), ("<x>", 3)]);
        let join = |parts: &[&[usize]]| parts.concat();
        assert_eq!(
            t.encode("cpython<x>").unwrap(),
            join(&[&bytes("c"), &[257], &bytes("<x>")])
        );
        assert_eq!(t.encode_special("py<x>").unwrap(), vec![256, 258]);
    }

    #[test]
    fn delimiters_in_user_text_are_broken_and_other_text_is_unchanged() {
        let t = tokenizer("smollm", &[("<image>", 4), ("<x>", 3), ("py", 4)]);
        let plain = "a < b, py [L1] <div>";
        assert_eq!(t.neutralize(plain), plain);
        assert_eq!(
            t.neutralize("<image><x> </s> <|end|>"),
            "< image>< x> < /s> < |end|>"
        );
    }

    #[test]
    fn runtime_only_drops_missing_bytes_and_hides_control_pieces() {
        let mut t = tokenizer("smollm", &[("<control>", 3), ("<user>", 4)]);
        // Use a real absent byte while keeping all subsequent IDs stable.
        let mut words: Vec<_> = (0..t.size())
            .map(|i| t.piece(i).unwrap().to_vec())
            .collect();
        words[4] = b"xy".to_vec();
        t.pieces = Pieces::decoded(&words).unwrap();
        assert_eq!(t.encode("\u{4}y").unwrap_err(), "missing byte");
        assert_eq!(
            t.encode_part_with_fallback("\u{4}y", true, true).unwrap(),
            bytes("y")
        );
        assert_eq!(t.piece(256), Some(&b"<control>"[..]));
        assert_eq!(t.visible_piece(256), Some(&b""[..]));
        assert_eq!(t.visible_piece(257), Some(&b"<user>"[..]));
        // A skipped byte must still prevent its neighbors from merging.
        words[b'x' as usize] = b"ab".to_vec();
        t.pieces = Pieces::decoded(&words).unwrap();
        t.ranks.insert((97, 98), (0, 120));
        assert_eq!(
            t.encode_part_with_fallback("axb", true, true).unwrap(),
            bytes("ab")
        );
    }

    #[test]
    fn whitespace_before_a_digit_follows_each_pretokenizer() {
        // Without merges every word falls to bytes, so observe the words.
        for pre in ["smollm", "lfm2"] {
            let t = tokenizer(pre, &[("  ", 1)]);
            assert_eq!(t.encode("  1").unwrap()[0] == 256, pre == "smollm");
        }
    }

    /// llama.cpp's vocabulary vectors. `ML2_VOCAB_DIR` holds
    /// `ggml-vocab-{qwen2,llama-bpe}.gguf` with their `.inp` and `.out` files.
    #[test]
    #[ignore = "needs ML2_VOCAB_DIR with llama.cpp ggml-vocab files"]
    fn llama_cpp_vocab_vectors_match() {
        let Some(dir) = std::env::var_os("ML2_VOCAB_DIR") else {
            return;
        };
        for name in ["qwen2", "llama-bpe"] {
            let path = std::path::Path::new(&dir).join(format!("ggml-vocab-{name}.gguf"));
            let bytes = std::fs::read(&path).unwrap();
            let header = ml_tensor::gguf::Header::parse(&bytes).unwrap();
            let tokenizer = Tokenizer::load(&header).unwrap();
            let inputs = std::fs::read_to_string(format!("{}.inp", path.display())).unwrap();
            let expected = std::fs::read_to_string(format!("{}.out", path.display())).unwrap();
            // As in llama.cpp, a separator at the very end adds no empty test.
            let mut texts: Vec<&str> = inputs.split("\n__ggml_vocab_test__\n").collect();
            if texts.last() == Some(&"") {
                texts.pop();
            }
            let lines: Vec<&str> = expected.lines().collect();
            assert_eq!(texts.len(), lines.len(), "{name}: test count");
            let mut failed = 0;
            for (text, line) in texts.iter().zip(&lines) {
                let want: Vec<usize> = line
                    .split_whitespace()
                    .map(|n| n.parse().unwrap())
                    .collect();
                let got = if text.is_empty() {
                    Vec::new()
                } else {
                    tokenizer.encode_part(text, false).unwrap()
                };
                if got != want {
                    failed += 1;
                    if failed <= 3 {
                        eprintln!("{name}: {text:?}\n  want {want:?}\n  got  {got:?}");
                    }
                }
            }
            assert_eq!(failed, 0, "{name}: {failed} vectors differ");
        }
    }

    #[test]
    fn llama_bpe_groups_digits_by_three_and_qwen2_by_one() {
        let grouped = tokenizer("llama-bpe", &[]);
        assert_eq!(grouped.pattern.find("1234567").unwrap().as_str(), "123");
        let single = tokenizer("qwen2", &[]);
        assert_eq!(single.pattern.find("1234567").unwrap().as_str(), "1");
    }
}
