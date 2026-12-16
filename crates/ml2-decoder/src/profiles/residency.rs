//! Bounded, request-admitted residency for recurring projections.
//! Dense decode revisits matrices in the same order. An ordinary LRU smaller
//! than this traversal evicts every matrix before reuse. Keep the first full
//! matrices which fit stable across scans and evict on pressure instead.
use super::{Result, Span};
use ml_tensor::gguf::Kind;

struct Entry {
    offset: usize,
    data: Vec<u8>,
}

#[derive(Default)]
pub(super) struct Residency {
    pub(super) ceiling: usize,
    limit: usize,
    floor: u64,
    entries: Vec<Entry>,
    payload: usize,
}
impl Residency {
    pub(super) fn configure(&mut self, mib: Option<&str>) -> Result<()> {
        let size = mib
            .unwrap_or("0")
            .parse::<usize>()
            .ok()
            .filter(|&n| n <= 4096)
            .and_then(|n| n.checked_mul(1 << 20))
            .ok_or("ML2_RESIDENT_MIB must be 0..4096")?;
        self.ceiling = size;
        Ok(())
    }
    pub(super) fn bytes(&self) -> usize {
        self.payload + self.entries.capacity() * size_of::<Entry>()
    }
    pub(super) fn clear(&mut self) {
        self.entries = Vec::new();
        self.payload = 0;
        self.limit = 0;
    }
    pub(super) fn admit(&mut self, available: u64, needed: u64, reserve: u64) {
        // Available already excludes our existing allocations. An upcoming
        // request must still have space for its own workspace and reserve.
        self.floor = reserve.saturating_add(128 << 20);
        let room = available.saturating_sub(needed.max(crate::resources::WEIGHT_HEADROOM));
        self.limit = self.ceiling.min(
            self.bytes()
                .saturating_add(usize::try_from(room).unwrap_or(usize::MAX)),
        );
        if self.limit < self.bytes() {
            self.clear();
        }
    }
    pub(super) fn pressure(&mut self, available: Option<usize>) {
        if self.limit != 0 && available.is_none_or(|free| (free as u64) < self.floor) {
            // Stay cold until the next request's admission. Do not thrash.
            self.clear();
        }
    }
    pub(super) fn lookup(&self, span: Span) -> Option<&[u8]> {
        let idx = self
            .entries
            .binary_search_by_key(&span.start, |e| e.offset)
            .ok()?;
        let data = &self.entries[idx].data;
        (data.len() == span.rows.checked_mul(span.stride)?).then_some(data)
    }
    pub(super) fn start(&mut self, span: Span) -> Option<Vec<u8>> {
        // Sparse embedding reads are never admitted. Small decoded tensors
        // already have their own cache. Only whole quantized projections enter.
        if self.limit == 0 || span.rows < 2 || matches!(span.kind, Kind::F16 | Kind::F32) {
            return None;
        }
        let size = span.rows.checked_mul(span.stride)?;
        if size > self.limit.saturating_sub(self.bytes()) {
            return None;
        }
        if self.entries.is_empty() {
            // Bound the sorted directory, including its reserved capacity.
            let slots = (self.limit / size_of::<Entry>() / 64).clamp(1, 1024);
            self.entries.try_reserve_exact(slots).ok()?;
            if self.bytes() > self.limit {
                self.clear();
                return None;
            }
        }
        if self.entries.len() == self.entries.capacity() || size > self.limit - self.bytes() {
            return None;
        }
        let mut data = Vec::new();
        data.try_reserve_exact(size).ok()?;
        (data.capacity() <= self.limit - self.bytes()).then_some(data)
    }
    pub(super) fn commit(&mut self, span: Span, data: Vec<u8>) {
        if span.rows.checked_mul(span.stride) != Some(data.len())
            || self.entries.len() == self.entries.capacity()
            || data.capacity() > self.limit.saturating_sub(self.bytes())
        {
            return;
        }
        if let Err(i) = self.entries.binary_search_by_key(&span.start, |e| e.offset) {
            self.payload += data.capacity();
            self.entries.insert(
                i,
                Entry {
                    offset: span.start,
                    data,
                },
            );
        }
    }
}
