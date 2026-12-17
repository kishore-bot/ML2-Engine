//! Optional resident repacked matrices: decode-only Q5_0 panels and, with
//! `ML2_ARM_REPACK=1`, Q4_K rows for four-token prefill. Both share one budget.
//! The source is the verified resident buffer. Never promote streamed pages or
//! evict and repack on every token.
use ml_tensor::{
    gguf::{Kind, Span},
    quant::{Q4kMatrix, repacked::Matrix},
};
use std::collections::HashMap;

enum Entry {
    Q5(Matrix),
    Q4k(Q4kMatrix),
}

#[derive(Default)]
pub(super) struct Panels {
    entries: HashMap<usize, Entry>,
    budget: usize,
    limit: usize,
    bytes: usize,
    floor: u64,
}

impl Panels {
    pub fn enabled(&self) -> bool {
        self.budget != 0
    }
    pub fn bytes(&self) -> usize {
        self.bytes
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

    pub fn get(&mut self, s: Span, data: &[u8]) -> Option<&Matrix> {
        if s.kind != Kind::Q5_0 {
            return None;
        }
        let bytes = Matrix::required(s.rows, s.stride);
        match self.entry(s, data, bytes, |rows| {
            Matrix::new(rows, s.stride).ok().map(Entry::Q5)
        })? {
            Entry::Q5(matrix) => Some(matrix),
            Entry::Q4k(_) => None,
        }
    }

    pub fn get_q4k(&mut self, s: Span, data: &[u8]) -> Option<&Q4kMatrix> {
        if s.kind != Kind::Q4K {
            return None;
        }
        let bytes = Q4kMatrix::required(s.rows, s.stride);
        match self.entry(s, data, bytes, |rows| {
            Q4kMatrix::new(rows, s.stride).ok().map(Entry::Q4k)
        })? {
            Entry::Q4k(matrix) => Some(matrix),
            Entry::Q5(_) => None,
        }
    }

    // `bytes` is checked against the limit before anything is built.
    fn entry(
        &mut self,
        s: Span,
        data: &[u8],
        bytes: Option<usize>,
        build: impl FnOnce(&[u8]) -> Option<Entry>,
    ) -> Option<&Entry> {
        if self.limit == 0 || data.is_empty() {
            return None;
        }
        if let std::collections::hash_map::Entry::Vacant(slot) = self.entries.entry(s.start) {
            let bytes = bytes?;
            let total = self.bytes.checked_add(bytes)?;
            if total > self.limit {
                return None;
            }
            let end = s.start.checked_add(s.rows.checked_mul(s.stride)?)?;
            slot.insert(build(data.get(s.start..end)?)?);
            self.bytes = total;
        }
        self.entries.get(&s.start)
    }
}
