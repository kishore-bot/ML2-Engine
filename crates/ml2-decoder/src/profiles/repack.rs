//! Optional decode-only Q5_0 panels. The source is the verified resident
//! buffer. Never promote streamed pages or evict and repack on every token.
use ml_tensor::{
    gguf::{Kind, Span},
    quant::repacked::Matrix,
};
use std::collections::HashMap;

#[derive(Default)]
pub(super) struct Panels {
    entries: HashMap<usize, Matrix>,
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
        if self.limit == 0 || data.is_empty() || s.kind != Kind::Q5_0 {
            return None;
        }
        if let std::collections::hash_map::Entry::Vacant(slot) = self.entries.entry(s.start) {
            let bytes = Matrix::required(s.rows, s.stride)?;
            let total = self.bytes.checked_add(bytes)?;
            if total > self.limit {
                return None;
            }
            let end = s.start.checked_add(s.rows.checked_mul(s.stride)?)?;
            let matrix = Matrix::new(data.get(s.start..end)?, s.stride).ok()?;
            slot.insert(matrix);
            self.bytes = total;
        }
        self.entries.get(&s.start)
    }
}
