//! Bounded, request-admitted residency for recurring projections.
//! Dense decode revisits matrices in the same order. An ordinary LRU smaller
//! than this traversal evicts every matrix before reuse. Keep the first full
//! matrices which fit stable across scans and evict on pressure instead.
//!
//! Experts are different: each token reads only a few of them. Those the text
//! uses most stay, and replace the ones it stopped using. Counts fade, so the
//! choice follows the text. Dense matrices, which every token reads, replace
//! any expert.
use super::{Result, Span};
use ml_tensor::gguf::Kind;
use std::time::{Duration, Instant};

/// A memory sample can be 250 ms old. Growth waits until every copy made so
/// far is visible in it.
const SETTLE: Duration = Duration::from_millis(300);
/// Another app took memory: do not compete for it right away.
const BACK_OFF: Duration = Duration::from_secs(5);
/// Passes after which the use of an expert counts half.
const FADE: u32 = 32;

struct Entry {
    offset: usize,
    /// Empty for an expert that was used but is not held.
    data: Vec<u8>,
    /// None for a dense matrix.
    heat: Option<Heat>,
}

/// Tokens that used an expert, fading, and the layer visit that last did.
#[derive(Clone, Copy, PartialEq, PartialOrd)]
struct Heat {
    uses: f32,
    last: u64,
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
    /// Highest payload since memory was last given back. A replacement stays
    /// below it, so the free memory does not change.
    peak: usize,
    passes: u32,
    visit: u64,
    /// Earliest time at which the running request may raise the limit.
    wait: Option<Instant>,
}
impl Residency {
    /// `auto` is the ceiling without an explicit setting. Admission still
    /// bounds it by the memory which is actually free.
    pub(super) fn configure(&mut self, mib: Option<&str>, stream: bool) -> Result<()> {
        const MIB: usize = 1 << 20;
        let max = (super::loading::MAX_SIZE >> 20) as usize;
        let max = max.min(isize::MAX as usize / MIB);
        let size = match mib {
            None => {
                if stream {
                    0
                } else {
                    max * MIB
                }
            }
            Some(mib) => mib
                .parse::<usize>()
                .ok()
                .filter(|&n| n <= max)
                .map(|n| n * MIB)
                .ok_or_else(|| format!("ML2_RESIDENT_MIB must be 0..{max}"))?,
        };
        self.ceiling = size;
        Ok(())
    }
    pub(super) fn bytes(&self) -> usize {
        self.payload + self.entries.capacity() * size_of::<Entry>()
    }
    pub(super) fn clear(&mut self) {
        self.entries = Vec::new();
        self.payload = 0;
        self.peak = 0;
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
    /// The held expert used least, if it is colder than `than`.
    fn coldest(&self, than: Option<Heat>) -> Option<usize> {
        let mut found: Option<(usize, Heat)> = None;
        for (i, entry) in self.entries.iter().enumerate() {
            if let Some(heat) = entry.heat
                && !entry.data.is_empty()
                && than.is_none_or(|than| heat < than)
                && found.is_none_or(|(_, least)| heat < least)
            {
                found = Some((i, heat));
            }
        }
        found.map(|(i, _)| i)
    }
    fn take(&mut self, i: usize) -> Vec<u8> {
        let data = if self.entries[i].heat.is_some() {
            std::mem::take(&mut self.entries[i].data)
        } else {
            self.entries.remove(i).data
        };
        self.payload -= data.capacity();
        data
    }
    fn shed(&mut self, goal: usize) {
        while self.bytes() > goal {
            let last = || self.entries.iter().rposition(|e| !e.data.is_empty());
            let Some(i) = self.coldest(None).or_else(last) else {
                return self.clear();
            };
            drop(self.take(i));
            self.peak = self.payload;
        }
        if self.payload == 0 {
            self.entries = Vec::new();
        }
    }
    /// A pass over one batch begins.
    pub(super) fn pass(&mut self) {
        self.passes = self.passes.wrapping_add(1);
        if self.passes.is_multiple_of(FADE) {
            for heat in self.entries.iter_mut().filter_map(|e| e.heat.as_mut()) {
                heat.uses *= 0.5;
            }
        }
    }
    /// An expert layer begins. Experts of one visit never replace each other
    /// on a tie.
    pub(super) fn visit(&mut self) {
        self.visit += 1;
    }
    /// `tokens` tokens are about to use this matrix of an expert.
    pub(super) fn used(&mut self, span: Span, tokens: usize) {
        if self.limit == 0 {
            return;
        }
        let last = self.visit;
        match self.entries.binary_search_by_key(&span.start, |e| e.offset) {
            Ok(i) => {
                if let Some(heat) = &mut self.entries[i].heat {
                    heat.uses += tokens as f32;
                    heat.last = last;
                }
            }
            Err(i) => {
                if self.slot() {
                    let heat = Some(Heat {
                        uses: tokens as f32,
                        last,
                    });
                    self.entries.insert(
                        i,
                        Entry {
                            offset: span.start,
                            data: Vec::new(),
                            heat,
                        },
                    );
                }
            }
        }
    }
    /// Make sure the directory has a free slot.
    fn slot(&mut self) -> bool {
        self.entries.len() < self.entries.capacity() || self.entries.try_reserve_exact(64).is_ok()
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
        (!data.is_empty() && data.len() == span.rows.checked_mul(span.stride)?).then_some(data)
    }
    pub(super) fn start(&mut self, span: Span) -> Option<Vec<u8>> {
        // Sparse embedding reads are never admitted. Small decoded tensors
        // already have their own cache. Only whole quantized projections enter.
        if self.limit == 0 || span.rows < 2 || matches!(span.kind, Kind::F16 | Kind::F32) {
            return None;
        }
        let size = span.rows.checked_mul(span.stride)?;
        let found = self.entries.binary_search_by_key(&span.start, |e| e.offset);
        let heat = match found {
            Ok(i) => self.entries[i].heat,
            Err(_) if self.slot() => None,
            Err(_) => return None,
        };
        let missing = (self.bytes().checked_add(size)?).saturating_sub(self.limit);
        let mut data = Vec::new();
        if missing != 0 {
            // Only give up matrices when that makes enough room.
            let colder = |e: &&Entry| e.heat.is_some_and(|h| heat.is_none_or(|new| h < new));
            let colder = self.entries.iter().filter(colder);
            if colder.map(|e| e.data.capacity()).sum::<usize>() < missing {
                return None;
            }
            while self.bytes() + size > self.limit {
                data = self.take(self.coldest(heat)?);
            }
            data.clear();
        }
        // Experts mostly have one size, so the memory of the one that leaves
        // serves the next.
        if data.capacity() != size {
            data = Vec::new();
            data.try_reserve_exact(size).ok()?;
        }
        (data.capacity() <= self.limit.saturating_sub(self.bytes())).then_some(data)
    }
    pub(super) fn commit(&mut self, span: Span, data: Vec<u8>) {
        if span.rows.checked_mul(span.stride) != Some(data.len())
            || data.capacity() > self.limit.saturating_sub(self.bytes())
        {
            return;
        }
        let size = data.capacity();
        match self.entries.binary_search_by_key(&span.start, |e| e.offset) {
            Ok(i) if self.entries[i].data.is_empty() => self.entries[i].data = data,
            Err(i) if self.entries.len() < self.entries.capacity() => self.entries.insert(
                i,
                Entry {
                    offset: span.start,
                    data,
                    heat: None,
                },
            ),
            _ => return,
        }
        self.payload += size;
        if self.payload > self.peak {
            self.peak = self.payload;
            self.wait = Some(Instant::now() + SETTLE);
        }
    }
    #[cfg(test)]
    pub(super) fn skip_wait(&mut self) {
        self.wait = None;
    }
}

#[cfg(all(test, target_pointer_width = "64"))]
mod tests {
    use super::*;

    const SIZE: usize = 1 << 16;
    fn span(i: usize) -> Span {
        Span {
            start: i * SIZE,
            rows: 2,
            cols: 1024,
            stride: SIZE / 2,
            kind: Kind::Q8_0,
        }
    }
    /// Room for `n` matrices and the directory.
    fn room_for(n: usize) -> Residency {
        Residency {
            limit: n * SIZE + SIZE / 2,
            ..Default::default()
        }
    }
    /// Read a matrix as the reader does. True when it was held.
    fn read(r: &mut Residency, i: usize) -> bool {
        if r.lookup(span(i)).is_some() {
            return true;
        }
        if let Some(mut data) = r.start(span(i)) {
            data.resize(SIZE, i as u8);
            r.commit(span(i), data);
        }
        assert!(r.bytes() <= r.limit);
        false
    }
    fn expert(r: &mut Residency, i: usize, tokens: usize) -> bool {
        r.visit();
        r.used(span(i), tokens);
        read(r, i)
    }
    fn held(r: &Residency) -> Vec<usize> {
        (0..16).filter(|&i| r.lookup(span(i)).is_some()).collect()
    }

    #[test]
    fn used_experts_replace_cold_ones_and_keep_their_own_bytes() {
        let mut r = room_for(2);
        assert!(!expert(&mut r, 1, 4));
        assert!(!expert(&mut r, 2, 1));
        // Used as often as the coldest, and later.
        assert!(!expert(&mut r, 3, 1));
        assert_eq!(held(&r), [1, 3]);
        // Colder than everything held: read, not kept.
        expert(&mut r, 3, 3);
        assert!(!expert(&mut r, 4, 1));
        assert_eq!(held(&r), [1, 3]);
        // Its count is remembered, so it gets in once it is used enough.
        assert!(!expert(&mut r, 4, 5));
        assert_eq!(held(&r), [3, 4]);
        assert!(r.lookup(span(4)).unwrap().iter().all(|&b| b == 4));
        // The text moves on: old counts fade.
        for _ in 0..FADE * 4 {
            r.pass();
        }
        assert!(!expert(&mut r, 5, 1));
        assert!(expert(&mut r, 5, 1));
    }

    #[test]
    fn experts_of_one_visit_do_not_replace_each_other_on_a_tie() {
        let mut r = room_for(1);
        r.visit();
        r.used(span(1), 1);
        read(&mut r, 1);
        r.used(span(2), 1);
        read(&mut r, 2);
        assert_eq!(held(&r), [1]);
    }

    #[test]
    fn dense_matrices_replace_experts_and_stay() {
        let mut r = room_for(2);
        expert(&mut r, 1, 9);
        expert(&mut r, 2, 5);
        assert!(!read(&mut r, 8));
        assert_eq!(held(&r), [1, 8]);
        read(&mut r, 9);
        assert_eq!(held(&r), [8, 9]);
        // Nothing replaces a dense matrix.
        read(&mut r, 10);
        expert(&mut r, 3, 100);
        assert_eq!(held(&r), [8, 9]);
    }

    #[test]
    fn short_memory_takes_the_coldest_experts_first() {
        let mut r = room_for(4);
        read(&mut r, 9);
        for (i, tokens) in [(1, 3), (2, 1), (3, 2)] {
            expert(&mut r, i, tokens);
        }
        r.release(1);
        assert_eq!(held(&r), [1, 3, 9]);
        r.release(SIZE as u64 + 1);
        assert_eq!(held(&r), [9]);
        r.release(u64::MAX);
        assert_eq!((held(&r).len(), r.bytes()), (0, 0));
    }

    #[test]
    fn more_matrices_than_a_fixed_directory_would_hold() {
        let mut r = Residency {
            limit: usize::MAX / 2,
            ..Default::default()
        };
        for i in 0..2112 {
            let small = Span {
                start: i * 64,
                stride: 32,
                ..span(0)
            };
            let mut data = r.start(small).unwrap();
            data.resize(64, 0);
            r.commit(small, data);
        }
        assert_eq!(r.payload, 2112 * 64);
    }

    #[test]
    fn admits_a_ceiling_over_four_gib_without_allocating_it() {
        const GIB: usize = 1 << 30;
        let mut residency = Residency::default();
        residency.configure(Some("6144"), false).unwrap();
        residency.admit((7 * GIB) as u64, GIB as u64, GIB as u64);
        assert_eq!(residency.limit, 6 * GIB);
        residency.admit((5 * GIB) as u64, GIB as u64, GIB as u64);
        assert_eq!(residency.limit, 4 * GIB);
        assert_eq!(residency.bytes(), 0);
    }

    #[test]
    fn q8_rows_above_four_gib_keep_their_offsets_through_pressure_release() {
        let mut residency = Residency::default();
        let gib = 1 << 30;
        residency.configure(Some("6144"), false).unwrap();
        residency.admit(7 * gib, gib, gib);
        let span = Span {
            start: (4usize << 30) + 4096,
            cols: 32,
            rows: 8,
            kind: Kind::Q8_0,
            stride: 34,
        };
        let mut bytes = residency.start(span).unwrap();
        bytes.resize(span.rows * span.stride, 123);
        residency.commit(span, bytes.clone());
        assert_eq!(residency.lookup(span), Some(bytes.as_slice()));
        assert!(
            residency
                .lookup(Span {
                    start: 4096,
                    ..span
                })
                .is_none()
        );
        residency.pressure(Some(0), true);
        assert!(residency.lookup(span).is_none());
        assert_eq!(residency.bytes(), 0);
    }
}
