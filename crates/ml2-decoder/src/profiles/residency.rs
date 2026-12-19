//! Bounded, request-admitted residency for recurring projections.
//! Dense decode revisits matrices in the same order. An ordinary LRU smaller
//! than this traversal evicts every matrix before reuse. Keep the first full
//! matrices which fit stable across scans and evict on pressure instead.
use super::{Result, Span};
use ml_tensor::gguf::Kind;
use std::time::{Duration, Instant};

/// A memory sample can be 250 ms old. Growth waits until every copy made so
/// far is visible in it.
const SETTLE: Duration = Duration::from_millis(300);
/// Another app took memory: do not compete for it right away.
const BACK_OFF: Duration = Duration::from_secs(5);

struct Entry {
    offset: usize,
    data: Vec<u8>,
}

#[derive(Default)]
pub(super) struct Residency {
    pub(super) ceiling: usize,
    limit: usize,
    floor: u64,
    /// Memory the running request may still allocate for KV and scratch.
    work: u64,
    entries: Vec<Entry>,
    payload: usize,
    /// Earliest time at which the running request may raise the limit.
    wait: Option<Instant>,
}
impl Residency {
    /// `auto` is the ceiling without an explicit setting. Admission still
    /// bounds it by the memory which is actually free.
    pub(super) fn configure(&mut self, mib: Option<&str>, auto: &str) -> Result<()> {
        let size = mib
            .unwrap_or(auto)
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
    /// Set the pressure floor and the workspace of the next request.
    pub(super) fn arm(&mut self, reserve: u64, work: u64) {
        self.floor = reserve.saturating_add(128 << 20);
        self.work = work;
        self.wait = None;
    }
    pub(super) fn admit(&mut self, available: u64, needed: u64, reserve: u64) {
        // Available already excludes our existing allocations. An upcoming
        // request must still have space for its own workspace and reserve.
        self.arm(reserve, self.work);
        let needed = needed.max(crate::resources::WEIGHT_HEADROOM);
        self.release(needed.saturating_sub(available));
        let room = available.saturating_sub(needed);
        self.limit = self.ceiling.min(
            self.bytes()
                .saturating_add(usize::try_from(room).unwrap_or(usize::MAX)),
        );
        self.shed(self.limit);
    }
    /// Free at least `bytes`, or everything. The remaining matrices stay useful: dropping them all
    /// would make every following token read the whole file.
    pub(super) fn release(&mut self, bytes: u64) {
        if bytes != 0 {
            let bytes = usize::try_from(bytes).unwrap_or(usize::MAX);
            self.shed(self.bytes().saturating_sub(bytes));
            self.limit = self.limit.min(self.bytes());
        }
    }
    fn shed(&mut self, goal: usize) {
        while self.bytes() > goal {
            let Some(entry) = self.entries.pop() else {
                return self.clear();
            };
            self.payload -= entry.data.capacity();
        }
        if self.payload == 0 {
            self.entries = Vec::new();
        }
    }
    /// Follow the free memory while a request runs. `grow` allows filling
    /// memory which became free, for a request without the full copy.
    pub(super) fn pressure(&mut self, available: Option<usize>, grow: bool) {
        if self.ceiling == 0 || self.floor == 0 {
            return;
        }
        let Some(free) = available.map(|n| n as u64) else {
            return self.clear();
        };
        if free < self.floor {
            if self.payload != 0 {
                // Return to where the governor lifts its memory limit.
                self.release(self.floor - free + (128 << 20));
                self.wait = Some(Instant::now() + BACK_OFF);
            }
            return;
        }
        // KV pages appear as the context fills, so keep all of it spare.
        let keep = self
            .floor
            .saturating_add(self.work)
            .saturating_add(192 << 20);
        let spare = free.saturating_sub(keep);
        if grow && spare != 0 && self.wait.is_none_or(|t| Instant::now() >= t) {
            let spare = usize::try_from(spare).unwrap_or(usize::MAX);
            self.limit = self.ceiling.min(self.bytes().saturating_add(spare));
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
            self.wait = Some(Instant::now() + SETTLE);
            self.entries.insert(
                i,
                Entry {
                    offset: span.start,
                    data,
                },
            );
        }
    }
    #[cfg(test)]
    pub(super) fn skip_wait(&mut self) {
        self.wait = None;
    }
}
