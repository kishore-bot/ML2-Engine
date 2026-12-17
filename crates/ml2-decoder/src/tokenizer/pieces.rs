//! Immutable byte vocabulary. IDs index adjacent offsets into one byte arena.
//! The reverse index stores IDs alone and always compares the actual bytes.
use super::append_piece;
use std::hash::{BuildHasher, RandomState};

pub(super) const MISSING: u32 = u32::MAX;

pub(super) struct Pieces {
    bytes: Vec<u8>,
    offsets: Vec<u32>,
    slots: Vec<u32>,
    singles: Box<[u32; 256]>,
    hash: RandomState,
}

impl Pieces {
    pub(super) fn build(table: &[&str]) -> Result<Self, String> {
        Self::build_with(table, append_piece)
    }

    pub(super) fn build_with(
        table: &[&str],
        append: impl Fn(&mut Vec<u8>, &str),
    ) -> Result<Self, String> {
        let bytes = table
            .iter()
            .try_fold(0usize, |n, s| n.checked_add(s.len()))
            .filter(|n| u32::try_from(*n).is_ok())
            .ok_or("vocabulary byte overflow")?;
        let mut index = Self::empty(table.len(), bytes)?;
        for word in table {
            append(&mut index.bytes, word);
            index.insert();
        }
        Ok(index)
    }

    #[cfg(test)]
    pub(super) fn decoded(table: &[Vec<u8>]) -> Result<Self, String> {
        let mut index = Self::empty(table.len(), 0)?;
        for bytes in table {
            index.bytes.extend_from_slice(bytes);
            u32::try_from(index.bytes.len()).map_err(|_| "vocabulary byte overflow")?;
            index.insert();
        }
        Ok(index)
    }

    fn empty(count: usize, bytes: usize) -> Result<Self, String> {
        // The GGUF header bounds both sizes. Keep load <= 2/3 and leave
        // an empty slot even for an empty table.
        let capacity = count
            .checked_add(count.div_ceil(2))
            .and_then(usize::checked_next_power_of_two)
            .filter(|_| count < MISSING as usize)
            .ok_or("vocabulary size overflow")?;
        let mut offsets = Vec::with_capacity(count + 1);
        offsets.push(0);
        Ok(Self {
            bytes: Vec::with_capacity(bytes),
            offsets,
            slots: vec![MISSING; capacity],
            singles: Box::new([MISSING; 256]),
            hash: RandomState::new(),
        })
    }

    pub(super) fn len(&self) -> usize {
        self.offsets.len() - 1
    }

    pub(super) fn get(&self, id: usize) -> Option<&[u8]> {
        if id >= self.len() {
            return None;
        }
        Some(&self.bytes[self.offsets[id] as usize..self.offsets[id + 1] as usize])
    }

    fn slot(&self, word: &[u8]) -> usize {
        let mask = self.slots.len() - 1;
        let mut at = self.hash.hash_one(word) as usize & mask;
        for _ in 0..self.slots.len() {
            let id = self.slots[at];
            if id == MISSING || self.get(id as usize) == Some(word) {
                return at;
            }
            at = (at + 1) & mask;
        }
        unreachable!("reserved empty vocabulary slot")
    }

    fn insert(&mut self) {
        let id = self.len() as u32;
        // Byte decoding never expands a spelling. Both construction paths
        // bound the arena and reserve MISSING outside the valid ID range.
        self.offsets.push(self.bytes.len() as u32);
        let word = self.get(id as usize).unwrap();
        if let [b] = word {
            let byte = *b as usize;
            self.singles[byte] = id;
        } else {
            let slot = self.slot(word);
            self.slots[slot] = id;
        }
    }

    pub(super) fn id(&self, word: &[u8]) -> Option<u32> {
        let id = match word {
            [b] => self.singles[*b as usize],
            _ => self.slots[self.slot(word)],
        };
        (id != MISSING).then_some(id)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn compact_index_matches_owned_keys() {
        let words: Vec<_> = (0u32..4096)
            .map(|i| (i % 3071).to_le_bytes()[..(i as usize % 5)].to_vec())
            .collect();
        let ids: std::collections::HashMap<_, _> = words.iter().cloned().zip(0u32..).collect();
        let index = Pieces::decoded(&words).unwrap();
        for (id, word) in words.iter().enumerate() {
            assert_eq!(index.get(id), Some(word.as_slice()));
            assert_eq!(index.id(word), ids.get(word).copied());
        }
    }

    #[test]
    fn duplicate_bytes_resolve_to_last_id_without_losing_old_pieces() {
        let p = Pieces::build(&["", " ", "ab", "\u{120}", "ab", "", "🙂"]).unwrap();
        assert_eq!(p.get(1), Some(&b" "[..]));
        assert_eq!(p.id(b" "), Some(3));
        assert_eq!(p.id(b"ab"), Some(4));
        assert_eq!(p.id(b""), Some(5));
        assert_eq!(p.id("🙂".as_bytes()), Some(6));
        assert_eq!(p.get(usize::MAX), None);
        assert_eq!(p.get(p.len()), None);
        assert_eq!(Pieces::build(&[]).unwrap().id(b""), None);
    }

    #[test]
    fn colliding_spellings_wrap_and_misses_stop_at_an_empty_slot() {
        let mut p = Pieces::empty(4, 32).unwrap();
        let last = p.slots.len() - 1;
        let words: Vec<_> = (0u32..)
            .map(|i| i.to_le_bytes())
            .filter(|w| p.slot(w) == last)
            .take(5)
            .collect();
        for w in &words[..4] {
            p.bytes.extend_from_slice(w);
            p.insert();
        }
        for (i, w) in words.iter().enumerate() {
            assert_eq!(p.id(w), (i < 4).then_some(i as u32));
        }
        assert_eq!(p.slots[0], 1);
    }
}
