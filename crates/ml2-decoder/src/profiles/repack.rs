//! Optional resident repacked matrices: decode-only Q5_0 panels and, with
//! `ML2_ARM_REPACK=1`, Q4_K rows for four-token prefill. Both share one budget.
//! With `ML2_REPACK_ONCE=1` the Q4_K copies replace their original bytes (see
//! `Reader::release_q4k`). The source is the verified resident buffer. Never
//! promote streamed pages or evict and repack on every token.
use super::repack_cache::RepackCache;
use ml_tensor::{
    gguf::{Kind, Span},
    quant::{Q4kMatrix, Q6kMatrix, repacked::Matrix},
};
use std::collections::HashMap;

/// Threshold `ML2_REPACK_MIN_TOKENS=auto` stands for. A first guess to tune on
/// the phone: the break-even where the 0.5-0.9 s build is repaid by prefill.
pub(super) const AUTO_MIN_TOKENS: usize = 48;

/// Unset, empty, `0` or garbage mean 0 (repack for every request).
pub(super) fn parse_min_tokens(value: Option<&str>) -> usize {
    match value.map(str::trim) {
        Some("auto") => AUTO_MIN_TOKENS,
        Some(v) => v.parse().unwrap_or(0),
        None => 0,
    }
}

pub(super) fn min_tokens_from_env() -> usize {
    parse_min_tokens(std::env::var("ML2_REPACK_MIN_TOKENS").ok().as_deref())
}

enum Entry {
    Q5(Matrix),
    Q4k(Q4kMatrix),
    Q6k(Q6kMatrix),
}

#[derive(Default)]
pub(super) struct Panels {
    /// Keyed by the matrix's file offset, which stays valid after release.
    entries: HashMap<usize, Entry>,
    budget: usize,
    limit: usize,
    bytes: usize,
    floor: u64,
    /// `ML2_REPACK_CACHE`: stored Q4_K copies, loaded instead of repacking.
    cache: Option<RepackCache>,
    dirty: bool,
}

impl Panels {
    pub fn enabled(&self) -> bool {
        self.budget != 0
    }
    pub fn bytes(&self) -> usize {
        self.bytes
    }

    /// Whether a repacked copy of the matrix at this file offset is held.
    pub fn contains(&self, start: usize) -> bool {
        self.entries.contains_key(&start)
    }

    pub fn configure(&mut self, bytes: usize) {
        if bytes != self.budget {
            self.clear();
            self.budget = bytes;
        }
    }

    pub fn clear(&mut self) {
        self.entries = HashMap::new();
        self.bytes = 0;
        self.limit = 0;
    }

    pub fn begin(&mut self, available: Option<u64>, needed: u64) {
        self.floor = needed.max(crate::resources::WEIGHT_HEADROOM);
        if self.budget == 0 {
            return;
        }
        if available.is_none_or(|n| n < self.floor) {
            self.clear();
            return;
        }
        let spare = available.unwrap_or_default().saturating_sub(self.floor);
        self.limit = self.budget.min(
            self.bytes
                .saturating_add(usize::try_from(spare).unwrap_or(usize::MAX)),
        );
    }

    pub fn pressure(&mut self, free: Option<usize>) {
        if self.limit != 0 && free.is_none_or(|n| (n as u64) < self.floor) {
            self.clear();
        }
    }

    /// `data` holds exactly the bytes of `s`, or nothing when they were released.
    pub fn get(&mut self, s: Span, data: &[u8]) -> Option<&Matrix> {
        if s.kind != Kind::Q5_0 {
            return None;
        }
        let bytes = Matrix::required(s.rows, s.stride);
        match self.entry(s, data, bytes, |rows| {
            Matrix::new(rows, s.stride).ok().map(Entry::Q5)
        })? {
            Entry::Q5(matrix) => Some(matrix),
            Entry::Q4k(_) | Entry::Q6k(_) => None,
        }
    }

    /// `data` holds exactly the bytes of `s`, or nothing when they were released.
    /// With a cache, a stored copy replaces the repack when it validates.
    pub fn get_q4k(&mut self, s: Span, data: &[u8]) -> Option<&Q4kMatrix> {
        if s.kind != Kind::Q4K {
            return None;
        }
        let bytes = Q4kMatrix::required(s.rows, s.stride);
        let mut cache = self.cache.take();
        let mut built = false;
        let found = self
            .entry(s, data, bytes, |rows| {
                if let Some(m) = cache
                    .as_mut()
                    .and_then(|c| c.load_q4k(s.start, s.rows, s.stride))
                {
                    return Some(Entry::Q4k(m));
                }
                built = true;
                Q4kMatrix::new(rows, s.stride).ok().map(Entry::Q4k)
            })
            .is_some();
        self.cache = cache;
        self.dirty |= built && self.cache.is_some();
        if !found {
            return None;
        }
        match self.entries.get(&s.start)? {
            Entry::Q4k(matrix) => Some(matrix),
            Entry::Q5(_) | Entry::Q6k(_) => None,
        }
    }

    /// `data` holds exactly the bytes of `s`, or nothing when they were released.
    pub fn get_q6k(&mut self, s: Span, data: &[u8]) -> Option<&Q6kMatrix> {
        if s.kind != Kind::Q6K {
            return None;
        }
        let bytes = Q6kMatrix::required(s.rows, s.stride);
        match self.entry(s, data, bytes, |rows| {
            Q6kMatrix::new(rows, s.stride).ok().map(Entry::Q6k)
        })? {
            Entry::Q6k(matrix) => Some(matrix),
            Entry::Q5(_) | Entry::Q4k(_) => None,
        }
    }

    pub fn set_cache(&mut self, cache: Option<RepackCache>) {
        self.cache = cache;
        self.dirty = false;
    }

    /// Store the Q4_K copies built since the last call. Never fails the caller.
    pub fn persist(&mut self) {
        if !std::mem::take(&mut self.dirty) {
            return;
        }
        let Some(cache) = &mut self.cache else {
            return;
        };
        let items: Vec<_> = self
            .entries
            .iter()
            .filter_map(|(&start, e)| match e {
                Entry::Q4k(m) => Some((start, m)),
                Entry::Q5(_) | Entry::Q6k(_) => None,
            })
            .collect();
        cache.persist(&items);
    }

    // An existing entry is returned without its source. A new one needs the
    // source and `bytes`, checked against the limit before anything is built.
    fn entry(
        &mut self,
        s: Span,
        data: &[u8],
        bytes: Option<usize>,
        build: impl FnOnce(&[u8]) -> Option<Entry>,
    ) -> Option<&Entry> {
        if self.limit == 0 {
            return None;
        }
        if !self.entries.contains_key(&s.start) {
            if data.is_empty() {
                return None;
            }
            let bytes = bytes?;
            let total = self.bytes.checked_add(bytes)?;
            if total > self.limit {
                return None;
            }
            let entry = build(data)?;
            self.entries.insert(s.start, entry);
            self.bytes = total;
        }
        self.entries.get(&s.start)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn min_tokens_parse_unset_zero_number_auto_and_garbage() {
        assert_eq!(parse_min_tokens(None), 0);
        assert_eq!(parse_min_tokens(Some("0")), 0);
        assert_eq!(parse_min_tokens(Some("32")), 32);
        assert_eq!(parse_min_tokens(Some(" 7 ")), 7);
        assert_eq!(parse_min_tokens(Some("auto")), AUTO_MIN_TOKENS);
        assert_eq!(AUTO_MIN_TOKENS, 48);
        for bad in ["", "-3", "many", "1.5", "AUTO"] {
            assert_eq!(parse_min_tokens(Some(bad)), 0, "{bad}");
        }
    }

    #[test]
    fn second_panels_loads_the_stored_q4k_copy_instead_of_repacking() {
        let dir = std::env::temp_dir().join(format!("ml2-panels-cache-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        let digest = "ab".repeat(32);
        let (rows, stride) = (11, 2 * 144);
        let mut data: Vec<u8> = (0..rows * stride).map(|i| (i * 7 + i / 5) as u8).collect();
        for b in data.as_chunks_mut::<144>().0 {
            b[..4].copy_from_slice(&[0x53, 0x17, 0x10, 0x03]);
        }
        let s = Span {
            start: 4096,
            cols: stride / 144 * 256,
            rows,
            kind: Kind::Q4K,
            stride,
        };
        let run = |source: &[u8]| {
            let mut p = Panels::default();
            p.set_cache(RepackCache::new(&dir, &digest, 99));
            p.configure(1 << 20);
            p.begin(Some(u64::MAX), 0);
            let mut out = Vec::new();
            p.get_q4k(s, source)
                .unwrap()
                .write_repacked(&mut out)
                .unwrap();
            let dirty = p.dirty;
            p.persist();
            (out, dirty)
        };
        let (first, dirty) = run(&data);
        assert!(dirty);
        let (second, dirty) = run(&data);
        assert!(!dirty, "second run must not repack");
        assert_eq!(first, second);
        // A hit never reads the source, so a different one proves the copy
        // came from disk.
        let (third, dirty) = run(&vec![0u8; data.len()]);
        assert!(!dirty);
        assert_eq!(first, third);
        let _ = std::fs::remove_dir_all(&dir);
    }
}
