//! Small decoded tensors only. Storage tiles and KV have separate bounds.
use super::{Reader, Result};
use ml_tensor::gguf::Span;
use std::{collections::HashMap, sync::Arc};
// Link by file offset so rehashing cannot invalidate the recency list.
struct Entry {
    data: Arc<[f32]>,
    older: Option<usize>,
    newer: Option<usize>,
}

#[derive(Default)]
pub(super) struct Cache {
    entries: HashMap<usize, Entry>,
    ceiling: usize,
    limit: usize,
    oldest: Option<usize>,
    newest: Option<usize>,
    pub bytes: usize,
    pub hits: usize,
    pub evictions: usize,
}
impl Cache {
    pub fn new(limit: usize) -> Self {
        Self {
            ceiling: limit,
            limit,
            ..Self::default()
        }
    }
    pub fn set_budget(&mut self, bytes: usize) {
        self.ceiling = bytes;
        self.limit = self.limit.min(bytes);
        self.trim(self.limit);
        // Raising the ceiling takes effect after the next pressure sample.
    }
    pub fn begin_request(&mut self) {
        self.hits = 0;
        self.evictions = 0;
    }
    fn unlink(&mut self, older: Option<usize>, newer: Option<usize>) {
        if let Some(k) = older {
            self.entries.get_mut(&k).unwrap().newer = newer;
        } else {
            self.oldest = newer;
        }
        if let Some(k) = newer {
            self.entries.get_mut(&k).unwrap().older = older;
        } else {
            self.newest = older;
        }
    }

    fn append(&mut self, key: usize) {
        if let Some(last) = self.newest.replace(key) {
            self.entries.get_mut(&last).unwrap().newer = Some(key);
        } else {
            self.oldest = Some(key);
        }
    }

    fn lookup(&mut self, key: usize) -> Option<Arc<[f32]>> {
        let entry = self.entries.get_mut(&key)?;
        let data = entry.data.clone();
        if entry.newer.is_some() {
            let (older, newer) = (entry.older, entry.newer);
            entry.older = self.newest;
            entry.newer = None;
            self.unlink(older, newer);
            self.append(key);
        }
        self.hits += 1;
        Some(data)
    }

    fn retain_miss(&mut self, key: usize, data: &Arc<[f32]>) {
        let bytes = size_of_val(data.as_ref());
        if bytes == 0 || bytes > self.limit {
            return;
        }
        debug_assert!(!self.entries.contains_key(&key));
        self.trim(self.limit - bytes);
        self.entries.insert(
            key,
            Entry {
                data: data.clone(),
                older: self.newest,
                newer: None,
            },
        );
        self.append(key);
        self.bytes += bytes;
    }

    fn trim(&mut self, goal: usize) {
        while self.bytes > goal {
            let key = self.oldest.expect("nonempty cache has a head");
            let entry = self.entries.remove(&key).unwrap();
            self.unlink(entry.older, entry.newer);
            self.bytes -= size_of_val(entry.data.as_ref());
            self.evictions += 1;
        }
    }
    pub fn pressure(&mut self, available: Option<usize>) {
        // Preserve at least 512 MiB for the app and OS. Unknown budget disables
        // retention. The inference loop can still read directly from the file.
        self.limit = available
            .unwrap_or(0)
            .saturating_sub(512 << 20)
            .min(self.ceiling);
        self.trim(self.limit);
    }
    pub fn load(&mut self, reader: &mut Reader, s: Span) -> Result<Arc<[f32]>> {
        if let Some(data) = self.lookup(s.start) {
            return Ok(data);
        }
        let mut w = Vec::with_capacity(s.rows * s.cols);
        reader.rows(s, 0, s.rows, |_, row| w.extend_from_slice(row))?;
        let data: Arc<[f32]> = w.into();
        self.retain_miss(s.start, &data);
        Ok(data)
    }
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn promotions_and_variable_sized_evictions_preserve_lru() {
        let mut c = Cache::new(16);
        for key in 0..4 {
            c.retain_miss(key, &vec![key as f32].into());
        }
        for key in [1, 0, 0] {
            assert_eq!(c.lookup(key).unwrap()[0], key as f32);
        }
        c.retain_miss(7, &vec![7.; 2].into());
        assert_eq!((c.oldest, c.newest, c.evictions), (Some(1), Some(7), 2));
        assert!(c.lookup(2).is_none() && c.lookup(3).is_none());
        c.trim(0);
        assert_eq!((c.oldest, c.newest, c.bytes), (None, None, 0));
        c.retain_miss(9, &vec![9.; 5].into());
        assert!(c.entries.is_empty());
        c.retain_miss(0, &vec![1.].into());
        assert_eq!(c.lookup(0).unwrap()[0], 1.);
    }

    #[test]
    fn pressure_releases_oldest_and_preserves_live_handles() {
        let mut c = Cache::new(8);
        let live: Arc<[f32]> = vec![1.].into();
        c.retain_miss(1, &live);
        c.retain_miss(2, &vec![2.].into());
        c.pressure(Some((512 << 20) + 4));
        assert!(c.entries.contains_key(&2));
        assert_eq!(c.bytes, 4);
        assert_eq!(live[0], 1.);
        c.hits = 4;
        c.begin_request();
        assert_eq!((c.hits, c.evictions, c.bytes), (0, 0, 4));
        c.set_budget(0);
        c.pressure(Some(1 << 30));
        assert_eq!((c.limit, c.bytes, c.evictions), (0, 0, 1));
        c.set_budget(16);
        c.pressure(Some(1 << 30));
        assert_eq!(c.limit, 16);
        c.pressure(None);
        assert_eq!(c.limit, 0);
    }
}
