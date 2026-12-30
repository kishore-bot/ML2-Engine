//! Persistent content-addressed radix prefix cache (Patricia trie).
//!
//! Design overview:
//! - **Compressed radix tree (Patricia trie)** over `u32` token-ID slices stored
//!   in an index-addressed arena (`Vec<Node>` + free-list `Vec<usize>`). No
//!   `unsafe`, no `Rc`/`RefCell`, and zero pointer-chasing cycles.
//! - **Arbitrary token-boundary splitting and automatic coalescing**: each full
//!   KV page is owned by the edge containing its final token position
//!   `(page_idx + 1) * page_tokens`, so splitting an edge at any token index or
//!   coalescing a non-terminal single-child parent never loses, duplicates, or
//!   splits a page record.
//! - **Content-addressed page deduplication**: KV page payloads are stored once
//!   in a `BTreeMap<[u8; 32], PageEntry>` keyed by FIPS 180-4 SHA-256 digest
//!   with explicit `ref_count` tracking.
//! - **O(1) intrusive arena LRU**: unpinned leaf nodes form a doubly-linked
//!   list via `(lru_prev, lru_next)` arena indices. Cache hits move a leaf to
//!   the MRU tail in O(1); eviction pops the LRU head in O(1), releases its
//!   page references, frees zero-ref pages, and coalesces ancestors until
//!   `unique_bytes <= max_bytes`.
//! - **Crash-safe persistence**: versioned binary index (`ML2RADX1`) with
//!   bound `model_sha256`, serialized refcounts verified on load, full-payload
//!   SHA-256 trailer, and separate content-addressed `pages/<hex>.bin` files
//!   written atomically via temp file + `sync_all()` + `rename()`. Existing
//!   page files are skipped on incremental saves.

use std::collections::{BTreeMap, BTreeSet};
use std::fs::{self, File};
use std::io::{self, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

/// Binary index magic header.
pub const RADIX_MAGIC: [u8; 8] = *b"ML2RADX1";
/// Binary index format version.
pub const RADIX_FORMAT_VERSION: u32 = 1;

const INDEX_FILE_NAME: &str = "index.ml2radx";
const PAGES_DIR_NAME: &str = "pages";
const ROOT_ID: usize = 0;

const FLAG_TERMINAL: u8 = 1 << 0;
const FLAG_PINNED: u8 = 1 << 1;

static TMP_SEQ: AtomicU64 = AtomicU64::new(0);

// ---------------------------------------------------------------------------
// Self-contained FIPS 180-4 SHA-256 (zero external crate dependencies)
// ---------------------------------------------------------------------------

const SHA256_K: [u32; 64] = [
    0x428a_2f98,
    0x7137_4491,
    0xb5c0_fbcf,
    0xe9b5_dba5,
    0x3956_c25b,
    0x59f1_11f1,
    0x923f_82a4,
    0xab1c_5ed5,
    0xd807_aa98,
    0x1283_5b01,
    0x2431_85be,
    0x550c_7dc3,
    0x72be_5d74,
    0x80de_b1fe,
    0x9bdc_06a7,
    0xc19b_f174,
    0xe49b_69c1,
    0xefbe_4786,
    0x0fc1_9dc6,
    0x240c_a1cc,
    0x2de9_2c6f,
    0x4a74_84aa,
    0x5cb0_a9dc,
    0x76f9_88da,
    0x983e_5152,
    0xa831_c66d,
    0xb003_27c8,
    0xbf59_7fc7,
    0xc6e0_0bf3,
    0xd5a7_9147,
    0x06ca_6351,
    0x1429_2967,
    0x27b7_0a85,
    0x2e1b_2138,
    0x4d2c_6dfc,
    0x5338_0d13,
    0x650a_7354,
    0x766a_0abb,
    0x81c2_c92e,
    0x9272_2c85,
    0xa2bf_e8a1,
    0xa81a_664b,
    0xc24b_8b70,
    0xc76c_51a3,
    0xd192_e819,
    0xd699_0624,
    0xf40e_3585,
    0x106a_a070,
    0x19a4_c116,
    0x1e37_6c08,
    0x2748_774c,
    0x34b0_bcb5,
    0x391c_0cb3,
    0x4ed8_aa4a,
    0x5b9c_ca4f,
    0x682e_6ff3,
    0x748f_82ee,
    0x78a5_636f,
    0x84c8_7814,
    0x8cc7_0208,
    0x90be_fffa,
    0xa450_6ceb,
    0xbef9_a3f7,
    0xc671_78f2,
];

struct Sha256 {
    state: [u32; 8],
    buf: [u8; 64],
    buf_len: usize,
    total_len: u64,
}

impl Sha256 {
    fn new() -> Self {
        Self {
            state: [
                0x6a09_e667,
                0xbb67_ae85,
                0x3c6e_f372,
                0xa54f_f53a,
                0x510e_527f,
                0x9b05_688c,
                0x1f83_d9ab,
                0x5be0_cd19,
            ],
            buf: [0u8; 64],
            buf_len: 0,
            total_len: 0,
        }
    }

    fn update(&mut self, mut data: &[u8]) {
        self.total_len = self.total_len.wrapping_add(data.len() as u64);
        if self.buf_len > 0 {
            let take = (64 - self.buf_len).min(data.len());
            self.buf[self.buf_len..self.buf_len + take].copy_from_slice(&data[..take]);
            self.buf_len += take;
            data = &data[take..];
            if self.buf_len == 64 {
                let block = self.buf;
                Self::compress(&mut self.state, &block);
                self.buf_len = 0;
            }
        }
        while data.len() >= 64 {
            let block: &[u8; 64] = data[..64].try_into().expect("slice length is 64");
            Self::compress(&mut self.state, block);
            data = &data[64..];
        }
        if !data.is_empty() {
            self.buf[..data.len()].copy_from_slice(data);
            self.buf_len = data.len();
        }
    }

    fn finalize(mut self) -> [u8; 32] {
        let bit_len = self.total_len.wrapping_mul(8);
        self.buf[self.buf_len] = 0x80;
        self.buf_len += 1;
        if self.buf_len > 56 {
            self.buf[self.buf_len..].fill(0);
            let block = self.buf;
            Self::compress(&mut self.state, &block);
            self.buf.fill(0);
        } else {
            self.buf[self.buf_len..56].fill(0);
        }
        self.buf[56..64].copy_from_slice(&bit_len.to_be_bytes());
        let block = self.buf;
        Self::compress(&mut self.state, &block);

        let mut out = [0u8; 32];
        for (i, word) in self.state.iter().enumerate() {
            out[i * 4..i * 4 + 4].copy_from_slice(&word.to_be_bytes());
        }
        out
    }

    fn compress(state: &mut [u32; 8], block: &[u8; 64]) {
        let mut w = [0u32; 64];
        for (i, slot) in w.iter_mut().take(16).enumerate() {
            let bytes: [u8; 4] = block[i * 4..i * 4 + 4]
                .try_into()
                .expect("slice length is 4");
            *slot = u32::from_be_bytes(bytes);
        }
        for i in 16..64 {
            let s0 = w[i - 15].rotate_right(7) ^ w[i - 15].rotate_right(18) ^ (w[i - 15] >> 3);
            let s1 = w[i - 2].rotate_right(17) ^ w[i - 2].rotate_right(19) ^ (w[i - 2] >> 10);
            w[i] = w[i - 16]
                .wrapping_add(s0)
                .wrapping_add(w[i - 7])
                .wrapping_add(s1);
        }

        let [mut a, mut b, mut c, mut d, mut e, mut f, mut g, mut h] = *state;
        for i in 0..64 {
            let s1 = e.rotate_right(6) ^ e.rotate_right(11) ^ e.rotate_right(25);
            let ch = (e & f) ^ ((!e) & g);
            let temp1 = h
                .wrapping_add(s1)
                .wrapping_add(ch)
                .wrapping_add(SHA256_K[i])
                .wrapping_add(w[i]);
            let s0 = a.rotate_right(2) ^ a.rotate_right(13) ^ a.rotate_right(22);
            let maj = (a & b) ^ (a & c) ^ (b & c);
            let temp2 = s0.wrapping_add(maj);

            h = g;
            g = f;
            f = e;
            e = d.wrapping_add(temp1);
            d = c;
            c = b;
            b = a;
            a = temp1.wrapping_add(temp2);
        }

        state[0] = state[0].wrapping_add(a);
        state[1] = state[1].wrapping_add(b);
        state[2] = state[2].wrapping_add(c);
        state[3] = state[3].wrapping_add(d);
        state[4] = state[4].wrapping_add(e);
        state[5] = state[5].wrapping_add(f);
        state[6] = state[6].wrapping_add(g);
        state[7] = state[7].wrapping_add(h);
    }
}

/// Compute the SHA-256 digest of `data`.
pub fn sha256(data: &[u8]) -> [u8; 32] {
    let mut h = Sha256::new();
    h.update(data);
    h.finalize()
}

/// Encode a 32-byte digest as lowercase hexadecimal.
pub fn hex_encode(hash: &[u8; 32]) -> String {
    const LUT: &[u8; 16] = b"0123456789abcdef";
    let mut out = String::with_capacity(64);
    for &byte in hash {
        out.push(LUT[(byte >> 4) as usize] as char);
        out.push(LUT[(byte & 0x0f) as usize] as char);
    }
    out
}

// ---------------------------------------------------------------------------
// Public API Types
// ---------------------------------------------------------------------------

/// Result of a `longest_prefix` lookup.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PrefixMatch {
    /// Exact number of leading query tokens matched in the radix tree.
    pub matched_tokens: usize,
    /// Ordered SHA-256 hashes of all complete pages covered by the match.
    pub page_hashes: Vec<[u8; 32]>,
    /// Optional partial trailing page when the match ends exactly on a
    /// terminal node whose token length is not a multiple of `page_tokens`.
    pub partial_page: Option<[u8; 32]>,
    /// Arena index of the deepest node reached.
    pub node_id: usize,
    /// Whether `matched_tokens == query.len()` and the match landed exactly on
    /// a node boundary.
    pub exact: bool,
    /// Whether the matched node is a stored terminal prefix entry.
    pub is_terminal: bool,
    /// Whether the matched node is currently pinned against eviction.
    pub pinned: bool,
    /// Cumulative hit counter of the matched node (after this lookup).
    pub hit_count: u64,
    /// Logical LRU generation timestamp of the matched node (after this lookup).
    pub last_access: u64,
}

/// Summary returned by `insert`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct InsertStats {
    /// Arena node ID representing the inserted prefix.
    pub node_id: usize,
    /// Number of newly stored unique KV pages.
    pub inserted_pages: usize,
    /// Number of incoming pages deduplicated against existing store entries.
    pub deduplicated_pages: usize,
    /// Number of edge splits performed during insertion.
    pub splits: usize,
    /// Number of unpinned leaf nodes evicted to stay within `max_bytes`.
    pub evicted_leaves: usize,
    /// Unique byte usage after insertion.
    pub unique_bytes: usize,
    /// Logical (un-deduplicated) byte usage after insertion.
    pub logical_bytes: usize,
}

/// Summary returned by `save_to_dir`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SaveStats {
    /// Number of page files newly written to disk.
    pub pages_written: usize,
    /// Number of existing page files reused without rewriting.
    pub pages_skipped: usize,
    /// Total bytes of the serialized index file (including trailer).
    pub index_bytes: usize,
}

/// Snapshot of cache occupancy and deduplication metrics.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CacheStats {
    pub live_nodes: usize,
    pub free_slots: usize,
    pub terminal_entries: usize,
    pub unique_pages: usize,
    pub logical_pages: usize,
    pub unique_bytes: usize,
    pub logical_bytes: usize,
    pub max_bytes: usize,
}

// ---------------------------------------------------------------------------
// Internal Arena & Content-Addressed Store Structures
// ---------------------------------------------------------------------------

#[derive(Clone, Debug)]
struct PageEntry {
    data: Vec<u8>,
    ref_count: usize,
}

#[derive(Clone, Debug)]
struct Node {
    alive: bool,
    parent: Option<usize>,
    edge: Vec<u32>,
    children: BTreeMap<u32, usize>,
    /// Full pages whose ending position `(page_idx + 1) * page_tokens` falls
    /// in `(parent_depth, node_depth]`, sorted strictly ascending by `page_idx`.
    full_pages: Vec<(usize, [u8; 32])>,
    /// Optional trailing partial page if `is_terminal && node_depth % page_tokens != 0`.
    partial_page: Option<(usize, [u8; 32])>,
    is_terminal: bool,
    pinned: bool,
    hit_count: u64,
    last_access: u64,
    // Intrusive doubly-linked LRU indices (only linked when non-root, unpinned leaf).
    lru_prev: Option<usize>,
    lru_next: Option<usize>,
    in_lru: bool,
}

impl Node {
    fn new_root() -> Self {
        Self {
            alive: true,
            parent: None,
            edge: Vec::new(),
            children: BTreeMap::new(),
            full_pages: Vec::new(),
            partial_page: None,
            is_terminal: false,
            pinned: true,
            hit_count: 0,
            last_access: 0,
            lru_prev: None,
            lru_next: None,
            in_lru: false,
        }
    }

    fn new_child(parent: usize, edge: Vec<u32>, is_terminal: bool, last_access: u64) -> Self {
        Self {
            alive: true,
            parent: Some(parent),
            edge,
            children: BTreeMap::new(),
            full_pages: Vec::new(),
            partial_page: None,
            is_terminal,
            pinned: false,
            hit_count: 0,
            last_access,
            lru_prev: None,
            lru_next: None,
            in_lru: false,
        }
    }

    fn is_leaf(&self) -> bool {
        self.children.is_empty()
    }
}

/// Persistent, content-addressed compressed radix prefix cache.
#[derive(Debug)]
pub struct RadixCache {
    model_sha256: [u8; 32],
    page_tokens: usize,
    max_bytes: usize,
    nodes: Vec<Node>,
    free_list: Vec<usize>,
    pages: BTreeMap<[u8; 32], PageEntry>,
    unique_bytes: usize,
    logical_bytes: usize,
    logical_pages: usize,
    terminal_entries: usize,
    clock: u64,
    /// Least recently used unpinned leaf (next eviction candidate).
    lru_head: Option<usize>,
    /// Most recently used unpinned leaf.
    lru_tail: Option<usize>,
}

impl RadixCache {
    /// Create an empty radix prefix cache bound to `model_sha256`.
    pub fn new(
        model_sha256: [u8; 32],
        page_tokens: usize,
        max_bytes: usize,
    ) -> Result<Self, String> {
        if page_tokens == 0 {
            return Err("page_tokens must be greater than zero".to_string());
        }
        Ok(Self {
            model_sha256,
            page_tokens,
            max_bytes,
            nodes: vec![Node::new_root()],
            free_list: Vec::new(),
            pages: BTreeMap::new(),
            unique_bytes: 0,
            logical_bytes: 0,
            logical_pages: 0,
            terminal_entries: 0,
            clock: 0,
            lru_head: None,
            lru_tail: None,
        })
    }

    pub fn model_sha256(&self) -> &[u8; 32] {
        &self.model_sha256
    }

    pub fn page_tokens(&self) -> usize {
        self.page_tokens
    }

    pub fn max_bytes(&self) -> usize {
        self.max_bytes
    }

    /// Update the byte cap and evict unpinned leaves if necessary.
    pub fn set_max_bytes(&mut self, max_bytes: usize) -> usize {
        self.max_bytes = max_bytes;
        self.evict_lru(max_bytes)
    }

    pub fn unique_bytes(&self) -> usize {
        self.unique_bytes
    }

    pub fn logical_bytes(&self) -> usize {
        self.logical_bytes
    }

    pub fn unique_pages(&self) -> usize {
        self.pages.len()
    }

    pub fn logical_pages(&self) -> usize {
        self.logical_pages
    }

    pub fn page_ref_count(&self, hash: &[u8; 32]) -> usize {
        self.pages.get(hash).map_or(0, |e| e.ref_count)
    }

    pub fn get_page(&self, hash: &[u8; 32]) -> Option<&[u8]> {
        self.pages.get(hash).map(|e| e.data.as_slice())
    }

    pub fn live_nodes(&self) -> usize {
        self.nodes.len() - self.free_list.len()
    }

    pub fn terminal_entries(&self) -> usize {
        self.terminal_entries
    }

    pub fn stats(&self) -> CacheStats {
        CacheStats {
            live_nodes: self.live_nodes(),
            free_slots: self.free_list.len(),
            terminal_entries: self.terminal_entries,
            unique_pages: self.pages.len(),
            logical_pages: self.logical_pages,
            unique_bytes: self.unique_bytes,
            logical_bytes: self.logical_bytes,
            max_bytes: self.max_bytes,
        }
    }

    // -----------------------------------------------------------------------
    // Arena Allocation & Intrusive O(1) LRU Doubly-Linked List
    // -----------------------------------------------------------------------

    fn alloc_node(&mut self, node: Node) -> usize {
        if let Some(id) = self.free_list.pop() {
            self.nodes[id] = node;
            id
        } else {
            let id = self.nodes.len();
            self.nodes.push(node);
            id
        }
    }

    fn free_node(&mut self, id: usize) {
        debug_assert_ne!(id, ROOT_ID);
        debug_assert!(self.nodes[id].alive);
        debug_assert!(!self.nodes[id].in_lru);
        let node = &mut self.nodes[id];
        node.alive = false;
        node.parent = None;
        node.edge.clear();
        node.children.clear();
        node.full_pages.clear();
        node.partial_page = None;
        node.is_terminal = false;
        node.pinned = false;
        node.hit_count = 0;
        node.last_access = 0;
        node.lru_prev = None;
        node.lru_next = None;
        self.free_list.push(id);
    }

    fn should_be_in_lru(&self, id: usize) -> bool {
        if id == ROOT_ID {
            return false;
        }
        let n = &self.nodes[id];
        n.alive && n.is_leaf() && !n.pinned
    }

    fn lru_remove(&mut self, id: usize) {
        if !self.nodes[id].in_lru {
            return;
        }
        let prev = self.nodes[id].lru_prev;
        let next = self.nodes[id].lru_next;
        match prev {
            Some(p) => self.nodes[p].lru_next = next,
            None => self.lru_head = next,
        }
        match next {
            Some(n) => self.nodes[n].lru_prev = prev,
            None => self.lru_tail = prev,
        }
        self.nodes[id].lru_prev = None;
        self.nodes[id].lru_next = None;
        self.nodes[id].in_lru = false;
    }

    fn lru_push_back(&mut self, id: usize) {
        debug_assert!(self.should_be_in_lru(id));
        if self.nodes[id].in_lru {
            self.lru_remove(id);
        }
        let tail = self.lru_tail;
        self.nodes[id].lru_prev = tail;
        self.nodes[id].lru_next = None;
        self.nodes[id].in_lru = true;
        match tail {
            Some(t) => self.nodes[t].lru_next = Some(id),
            None => self.lru_head = Some(id),
        }
        self.lru_tail = Some(id);
    }

    fn lru_push_front(&mut self, id: usize) {
        debug_assert!(self.should_be_in_lru(id));
        if self.nodes[id].in_lru {
            self.lru_remove(id);
        }
        let head = self.lru_head;
        self.nodes[id].lru_prev = None;
        self.nodes[id].lru_next = head;
        self.nodes[id].in_lru = true;
        match head {
            Some(h) => self.nodes[h].lru_prev = Some(id),
            None => self.lru_tail = Some(id),
        }
        self.lru_head = Some(id);
    }

    fn lru_move_to_back(&mut self, id: usize) {
        if !self.nodes[id].in_lru || self.lru_tail == Some(id) {
            return;
        }
        self.lru_remove(id);
        self.lru_push_back(id);
    }

    fn lru_insert_by_recency(&mut self, id: usize) {
        if !self.should_be_in_lru(id) {
            return;
        }
        let ts = self.nodes[id].last_access;
        if let Some(head) = self.lru_head
            && ts <= self.nodes[head].last_access
        {
            self.lru_push_front(id);
        } else {
            self.lru_push_back(id);
        }
    }

    fn next_clock(&mut self) -> u64 {
        self.clock = self.clock.wrapping_add(1);
        self.clock
    }

    // -----------------------------------------------------------------------
    // Page Reference Management
    // -----------------------------------------------------------------------

    fn acquire_page(&mut self, hash: [u8; 32], data: &[u8]) -> bool {
        self.logical_pages += 1;
        self.logical_bytes += data.len();
        if let Some(entry) = self.pages.get_mut(&hash) {
            entry.ref_count += 1;
            false
        } else {
            let len = data.len();
            self.pages.insert(
                hash,
                PageEntry {
                    data: data.to_vec(),
                    ref_count: 1,
                },
            );
            self.unique_bytes += len;
            true
        }
    }

    fn release_page(&mut self, hash: &[u8; 32]) {
        let (len, drop_entry) = {
            let entry = self
                .pages
                .get_mut(hash)
                .expect("released hash must exist in page store");
            debug_assert!(entry.ref_count > 0);
            entry.ref_count -= 1;
            (entry.data.len(), entry.ref_count == 0)
        };
        self.logical_pages -= 1;
        self.logical_bytes -= len;
        if drop_entry {
            self.pages.remove(hash);
            self.unique_bytes -= len;
        }
    }

    fn release_node_pages(&mut self, id: usize) {
        let full = std::mem::take(&mut self.nodes[id].full_pages);
        for (_, hash) in full {
            self.release_page(&hash);
        }
        if let Some((_, hash)) = self.nodes[id].partial_page.take() {
            self.release_page(&hash);
        }
    }

    // -----------------------------------------------------------------------
    // Lookup
    // -----------------------------------------------------------------------

    /// Find the longest matching prefix of `tokens`, returning exact matched
    /// token count, ordered complete page hashes, and node metadata.
    ///
    /// Touches the LRU generation on hit (O(1) move-to-back for unpinned leaves).
    pub fn longest_prefix(&mut self, tokens: &[u32]) -> PrefixMatch {
        let ts = self.next_clock();
        let mut curr = ROOT_ID;
        let mut pos = 0usize;
        let mut page_hashes = Vec::new();
        let mut partial_page = None;
        let mut exact = true;

        self.nodes[ROOT_ID].hit_count += 1;
        self.nodes[ROOT_ID].last_access = ts;

        while pos < tokens.len() {
            let next = match self.nodes[curr].children.get(&tokens[pos]).copied() {
                Some(child) => child,
                None => {
                    exact = false;
                    break;
                }
            };
            let lcp = common_prefix_len(&self.nodes[next].edge, &tokens[pos..]);
            debug_assert!(lcp > 0);
            if lcp < self.nodes[next].edge.len() {
                // Partial match inside `next`'s edge: collect any full pages
                // whose ending position is at or before `pos + lcp`.
                let matched_end = pos + lcp;
                for &(page_idx, hash) in &self.nodes[next].full_pages {
                    if (page_idx + 1) * self.page_tokens <= matched_end {
                        page_hashes.push(hash);
                    } else {
                        break;
                    }
                }
                curr = next;
                pos = matched_end;
                exact = false;
                break;
            }

            // Full edge matched.
            curr = next;
            pos += lcp;
            self.nodes[curr].hit_count += 1;
            self.nodes[curr].last_access = ts;
            for &(_, hash) in &self.nodes[curr].full_pages {
                page_hashes.push(hash);
            }
        }

        if exact && curr != ROOT_ID {
            partial_page = self.nodes[curr].partial_page.map(|(_, h)| h);
        }

        if curr != ROOT_ID {
            // Ensure the reached node reflects this hit (including partial-edge hit).
            if !exact && self.nodes[curr].last_access != ts {
                self.nodes[curr].hit_count += 1;
                self.nodes[curr].last_access = ts;
            }
            if self.nodes[curr].in_lru {
                self.lru_move_to_back(curr);
            }
        }

        let node = &self.nodes[curr];
        PrefixMatch {
            matched_tokens: pos,
            page_hashes,
            partial_page,
            node_id: curr,
            exact,
            is_terminal: node.is_terminal,
            pinned: node.pinned,
            hit_count: node.hit_count,
            last_access: node.last_access,
        }
    }

    // -----------------------------------------------------------------------
    // Insert with Content-Addressed Deduplication & Capacity Enforcement
    // -----------------------------------------------------------------------

    /// Compute the bytes of pages owned by pinned nodes (and their ancestors).
    /// Used only on the capacity-pressure slow path.
    fn pinned_unique_hashes(&self) -> BTreeSet<[u8; 32]> {
        let mut required_nodes = BTreeSet::new();
        for (id, node) in self.nodes.iter().enumerate() {
            if !node.alive || id == ROOT_ID {
                continue;
            }
            if node.pinned {
                let mut walk = Some(id);
                while let Some(cur) = walk {
                    if cur == ROOT_ID || !required_nodes.insert(cur) {
                        break;
                    }
                    walk = self.nodes[cur].parent;
                }
            }
        }
        let mut hashes = BTreeSet::new();
        for id in required_nodes {
            for &(_, h) in &self.nodes[id].full_pages {
                hashes.insert(h);
            }
            if let Some((_, h)) = self.nodes[id].partial_page {
                hashes.insert(h);
            }
        }
        hashes
    }

    /// Insert `tokens` together with its ordered KV `pages`.
    ///
    /// Expected page count is `tokens.len().div_ceil(self.page_tokens)`.
    /// Identical page payloads are deduplicated by SHA-256 hash. If necessary,
    /// unpinned LRU leaves are evicted until `unique_bytes <= max_bytes`.
    pub fn insert(&mut self, tokens: &[u32], pages: Vec<Vec<u8>>) -> Result<InsertStats, String> {
        if tokens.is_empty() {
            if !pages.is_empty() {
                return Err("empty token sequence must have zero pages".to_string());
            }
            return Ok(InsertStats {
                node_id: ROOT_ID,
                inserted_pages: 0,
                deduplicated_pages: 0,
                splits: 0,
                evicted_leaves: 0,
                unique_bytes: self.unique_bytes,
                logical_bytes: self.logical_bytes,
            });
        }

        let expected_pages = tokens.len().div_ceil(self.page_tokens);
        if pages.len() != expected_pages {
            return Err(format!(
                "expected {expected_pages} pages for {} tokens (page_tokens={}), got {}",
                tokens.len(),
                self.page_tokens,
                pages.len()
            ));
        }

        // Hash incoming pages and compute deduplicated unique size of this entry.
        let mut hashes = Vec::with_capacity(pages.len());
        let mut entry_unique_bytes = 0usize;
        let mut entry_seen = BTreeMap::<[u8; 32], usize>::new();
        let mut new_unique_bytes = 0usize;
        for page in &pages {
            let h = sha256(page);
            hashes.push(h);
            if let std::collections::btree_map::Entry::Vacant(e) = entry_seen.entry(h) {
                e.insert(page.len());
                entry_unique_bytes = entry_unique_bytes
                    .checked_add(page.len())
                    .ok_or_else(|| "byte size overflow".to_string())?;
                if !self.pages.contains_key(&h) {
                    new_unique_bytes = new_unique_bytes
                        .checked_add(page.len())
                        .ok_or_else(|| "byte size overflow".to_string())?;
                }
            }
        }

        if entry_unique_bytes > self.max_bytes {
            return Err(format!(
                "entry requires {entry_unique_bytes} unique bytes, exceeding max_bytes={}",
                self.max_bytes
            ));
        }

        // Check if eviction is needed and whether pinned nodes leave enough room.
        let mut evicted_leaves = 0usize;
        if self.unique_bytes.saturating_add(new_unique_bytes) > self.max_bytes {
            let pinned_hashes = self.pinned_unique_hashes();
            let mut required_bytes = 0usize;
            for h in &pinned_hashes {
                if let Some(entry) = self.pages.get(h) {
                    required_bytes += entry.data.len();
                }
            }
            for (h, &len) in &entry_seen {
                if !pinned_hashes.contains(h) {
                    required_bytes += len;
                }
            }
            if required_bytes > self.max_bytes {
                return Err(format!(
                    "insufficient unpinned capacity: pinned + entry require {required_bytes} bytes > max_bytes={}",
                    self.max_bytes
                ));
            }

            // Evict unpinned leaves until there is room for all new pages of this entry.
            let target = self.max_bytes.saturating_sub(new_unique_bytes);
            evicted_leaves += self.evict_lru(target);
            // If an evicted page was shared with our incoming entry, recompute
            // the exact new bytes and finish evicting until we fit strictly.
            while {
                let needed: usize = entry_seen
                    .iter()
                    .filter(|(h, _)| !self.pages.contains_key(*h))
                    .map(|(_, &len)| len)
                    .sum();
                self.unique_bytes.saturating_add(needed) > self.max_bytes
            } {
                if self.evict_one_lru().is_none() {
                    break;
                }
                evicted_leaves += 1;
            }
        }

        let ts = self.next_clock();
        let full_page_count = tokens.len() / self.page_tokens;
        let has_partial = !tokens.len().is_multiple_of(self.page_tokens);

        let mut inserted_pages = 0usize;
        let mut deduplicated_pages = 0usize;
        let mut splits = 0usize;

        let mut curr = ROOT_ID;
        let mut pos = 0usize;
        let mut next_full_page_to_place = 0usize;

        while pos < tokens.len() {
            let first = tokens[pos];
            let child_opt = self.nodes[curr].children.get(&first).copied();
            match child_opt {
                None => {
                    // Create a new terminal leaf extending from `curr`.
                    let new_id =
                        self.alloc_node(Node::new_child(curr, tokens[pos..].to_vec(), true, ts));
                    // If `curr` was a leaf in the LRU list, it now becomes internal.
                    if curr != ROOT_ID && self.nodes[curr].in_lru {
                        self.lru_remove(curr);
                    }
                    self.nodes[curr].children.insert(first, new_id);
                    self.terminal_entries += 1;

                    // Attach remaining full pages to the new leaf.
                    while next_full_page_to_place < full_page_count {
                        let h = hashes[next_full_page_to_place];
                        let is_new = self.acquire_page(h, &pages[next_full_page_to_place]);
                        if is_new {
                            inserted_pages += 1;
                        } else {
                            deduplicated_pages += 1;
                        }
                        self.nodes[new_id]
                            .full_pages
                            .push((next_full_page_to_place, h));
                        next_full_page_to_place += 1;
                    }
                    if has_partial {
                        let idx = full_page_count;
                        let h = hashes[idx];
                        let is_new = self.acquire_page(h, &pages[idx]);
                        if is_new {
                            inserted_pages += 1;
                        } else {
                            deduplicated_pages += 1;
                        }
                        self.nodes[new_id].partial_page = Some((idx, h));
                    }
                    self.lru_push_back(new_id);
                    curr = new_id;
                    pos = tokens.len();
                }
                Some(child) => {
                    let lcp = common_prefix_len(&self.nodes[child].edge, &tokens[pos..]);
                    debug_assert!(lcp > 0);
                    let child_edge_len = self.nodes[child].edge.len();
                    if lcp < child_edge_len {
                        // Split `child` at `pos + lcp`.
                        let split_depth = pos + lcp;
                        let mid = self.split_edge(child, lcp, split_depth, ts);
                        splits += 1;
                        curr = mid;
                        pos = split_depth;
                    } else {
                        // Traverse the entire `child` edge.
                        curr = child;
                        pos += lcp;
                        self.nodes[curr].last_access = ts;
                    }

                    // Reconcile any full pages that end inside `(edge_start, pos]`.
                    // Because `full_pages` on `curr` is sorted strictly ascending,
                    // any existing page entry is kept (or updated if hash differs).
                    while next_full_page_to_place < full_page_count
                        && (next_full_page_to_place + 1) * self.page_tokens <= pos
                    {
                        let page_idx = next_full_page_to_place;
                        let new_hash = hashes[page_idx];
                        if let Some(slot_pos) = self.nodes[curr]
                            .full_pages
                            .iter()
                            .position(|&(idx, _)| idx == page_idx)
                        {
                            let old_hash = self.nodes[curr].full_pages[slot_pos].1;
                            if old_hash != new_hash {
                                let is_new = self.acquire_page(new_hash, &pages[page_idx]);
                                if is_new {
                                    inserted_pages += 1;
                                } else {
                                    deduplicated_pages += 1;
                                }
                                self.nodes[curr].full_pages[slot_pos].1 = new_hash;
                                self.release_page(&old_hash);
                            } else {
                                deduplicated_pages += 1;
                            }
                        } else {
                            let is_new = self.acquire_page(new_hash, &pages[page_idx]);
                            if is_new {
                                inserted_pages += 1;
                            } else {
                                deduplicated_pages += 1;
                            }
                            let insert_at = self.nodes[curr]
                                .full_pages
                                .partition_point(|&(idx, _)| idx < page_idx);
                            self.nodes[curr]
                                .full_pages
                                .insert(insert_at, (page_idx, new_hash));
                        }
                        next_full_page_to_place += 1;
                    }
                }
            }
        }

        // If insertion terminated on an existing (or split-created) node `curr`:
        if curr != ROOT_ID && !self.nodes[curr].is_terminal {
            self.nodes[curr].is_terminal = true;
            self.terminal_entries += 1;
        }
        if has_partial && curr != ROOT_ID {
            let idx = full_page_count;
            let new_hash = hashes[idx];
            match self.nodes[curr].partial_page {
                Some((old_idx, old_hash)) if old_idx == idx && old_hash == new_hash => {
                    deduplicated_pages += 1;
                }
                Some((_, old_hash)) => {
                    let is_new = self.acquire_page(new_hash, &pages[idx]);
                    if is_new {
                        inserted_pages += 1;
                    } else {
                        deduplicated_pages += 1;
                    }
                    self.nodes[curr].partial_page = Some((idx, new_hash));
                    self.release_page(&old_hash);
                }
                None => {
                    let is_new = self.acquire_page(new_hash, &pages[idx]);
                    if is_new {
                        inserted_pages += 1;
                    } else {
                        deduplicated_pages += 1;
                    }
                    self.nodes[curr].partial_page = Some((idx, new_hash));
                }
            }
        }
        if curr != ROOT_ID && self.nodes[curr].in_lru {
            self.lru_move_to_back(curr);
        }

        // Safety net in case replacing a hash left us momentarily over cap.
        if self.unique_bytes > self.max_bytes {
            let was_in_lru = self.nodes[curr].in_lru;
            if was_in_lru {
                self.lru_remove(curr);
            }
            evicted_leaves += self.evict_lru(self.max_bytes);
            if was_in_lru && self.should_be_in_lru(curr) {
                self.lru_push_back(curr);
            }
        }

        Ok(InsertStats {
            node_id: curr,
            inserted_pages,
            deduplicated_pages,
            splits,
            evicted_leaves,
            unique_bytes: self.unique_bytes,
            logical_bytes: self.logical_bytes,
        })
    }

    /// Split `child`'s incoming edge after `lcp` tokens (global depth `split_depth`).
    /// Moves any full pages ending at or before `split_depth` into the new parent `mid`.
    /// Ownership moves directly without changing any page refcounts or `child`'s LRU links.
    fn split_edge(&mut self, child: usize, lcp: usize, split_depth: usize, ts: u64) -> usize {
        let parent = self.nodes[child].parent.expect("cannot split root edge");
        let suffix = self.nodes[child].edge.split_off(lcp);
        let prefix = std::mem::take(&mut self.nodes[child].edge);
        let first_prefix = prefix[0];
        let first_suffix = suffix[0];

        // Partition `child.full_pages` at `split_depth`.
        let mut upper_pages = Vec::new();
        let mut lower_pages = Vec::new();
        for item in self.nodes[child].full_pages.drain(..) {
            if (item.0 + 1) * self.page_tokens <= split_depth {
                upper_pages.push(item);
            } else {
                lower_pages.push(item);
            }
        }
        self.nodes[child].full_pages = lower_pages;
        self.nodes[child].edge = suffix;

        let mut mid_node = Node::new_child(parent, prefix, false, ts);
        mid_node.full_pages = upper_pages;
        mid_node.children.insert(first_suffix, child);

        let mid = self.alloc_node(mid_node);
        self.nodes[child].parent = Some(mid);
        self.nodes[parent].children.insert(first_prefix, mid);
        mid
    }

    // -----------------------------------------------------------------------
    // Pinning & O(1) Intrusive LRU Eviction + Coalescing
    // -----------------------------------------------------------------------

    /// Pin a live node so it (and its ancestor path) cannot be evicted.
    pub fn pin(&mut self, node_id: usize) -> Result<(), String> {
        let node = self
            .nodes
            .get_mut(node_id)
            .filter(|n| n.alive)
            .ok_or_else(|| format!("invalid node_id {node_id}"))?;
        node.pinned = true;
        if node_id != ROOT_ID && node.in_lru {
            self.lru_remove(node_id);
        }
        Ok(())
    }

    /// Unpin a live non-root node, returning it to the LRU list if it is a leaf.
    pub fn unpin(&mut self, node_id: usize) -> Result<(), String> {
        if node_id == ROOT_ID {
            return Err("cannot unpin root node".to_string());
        }
        let node = self
            .nodes
            .get_mut(node_id)
            .filter(|n| n.alive)
            .ok_or_else(|| format!("invalid node_id {node_id}"))?;
        node.pinned = false;
        if self.should_be_in_lru(node_id) {
            self.lru_insert_by_recency(node_id);
        }
        Ok(())
    }

    /// Evict unpinned leaf nodes in LRU order until `unique_bytes <= target_bytes`
    /// or no evictable leaves remain. Returns the number of evicted leaves.
    pub fn evict_lru(&mut self, target_bytes: usize) -> usize {
        let mut evicted = 0usize;
        while self.unique_bytes > target_bytes {
            if self.evict_one_lru().is_none() {
                break;
            }
            evicted += 1;
        }
        evicted
    }

    /// Pop and evict the single least recently used unpinned leaf, then prune or
    /// coalesce its ancestors to keep the radix tree minimal.
    fn evict_one_lru(&mut self) -> Option<usize> {
        let victim = self.lru_head?;
        self.lru_remove(victim);
        debug_assert!(self.nodes[victim].alive);
        debug_assert!(self.nodes[victim].is_leaf());
        debug_assert!(!self.nodes[victim].pinned);

        let parent = self.nodes[victim].parent.expect("non-root node has parent");
        let first_tok = self.nodes[victim].edge[0];

        if self.nodes[victim].is_terminal {
            self.terminal_entries -= 1;
        }
        self.release_node_pages(victim);
        self.nodes[parent].children.remove(&first_tok);
        self.free_node(victim);

        self.cleanup_ancestor(parent);
        Some(victim)
    }

    /// After removing a child from `node_id`:
    /// - If `node_id` became an empty non-terminal node, delete it and continue upward.
    /// - If `node_id` became an empty terminal node, re-insert it into the LRU list (if unpinned).
    /// - If `node_id` is a non-terminal node with exactly one child, coalesce it into that child.
    fn cleanup_ancestor(&mut self, mut curr: usize) {
        while curr != ROOT_ID && self.nodes[curr].alive {
            let child_count = self.nodes[curr].children.len();
            if child_count == 0 {
                if self.nodes[curr].is_terminal {
                    if self.should_be_in_lru(curr) && !self.nodes[curr].in_lru {
                        self.lru_insert_by_recency(curr);
                    }
                    break;
                }
                // Empty non-terminal internal node: remove it and continue upward.
                let parent = self.nodes[curr].parent.expect("non-root node has parent");
                let first_tok = self.nodes[curr].edge[0];
                self.release_node_pages(curr);
                self.nodes[parent].children.remove(&first_tok);
                self.free_node(curr);
                curr = parent;
            } else if child_count == 1 && !self.nodes[curr].is_terminal {
                self.coalesce_with_sole_child(curr);
                break;
            } else {
                break;
            }
        }
    }

    /// Merge non-terminal single-child node `mid` into its sole `child`.
    /// Preserves `child`'s arena ID, metadata, and intrusive LRU links in O(1).
    fn coalesce_with_sole_child(&mut self, mid: usize) {
        debug_assert_ne!(mid, ROOT_ID);
        debug_assert!(!self.nodes[mid].is_terminal);
        debug_assert_eq!(self.nodes[mid].children.len(), 1);
        debug_assert!(!self.nodes[mid].in_lru);

        let grandparent = self.nodes[mid].parent.expect("non-root node has parent");
        let child = *self.nodes[mid]
            .children
            .values()
            .next()
            .expect("mid has exactly one child");

        let mut new_edge = std::mem::take(&mut self.nodes[mid].edge);
        let first_tok = new_edge[0];
        let child_edge = std::mem::take(&mut self.nodes[child].edge);
        new_edge.extend_from_slice(&child_edge);
        self.nodes[child].edge = new_edge;

        // Prepend mid's full_pages to child's full_pages (strict ascending order preserved).
        let mut new_pages = std::mem::take(&mut self.nodes[mid].full_pages);
        let child_pages = std::mem::take(&mut self.nodes[child].full_pages);
        new_pages.extend(child_pages);
        self.nodes[child].full_pages = new_pages;

        // Carry pinned state forward if the coalesced parent had been pinned.
        if self.nodes[mid].pinned && !self.nodes[child].pinned {
            self.nodes[child].pinned = true;
            if self.nodes[child].in_lru {
                self.lru_remove(child);
            }
        }

        self.nodes[child].parent = Some(grandparent);
        self.nodes[grandparent].children.insert(first_tok, child);
        self.free_node(mid);
    }

    // -----------------------------------------------------------------------
    // Crash-Safe Persistent Disk Storage
    // -----------------------------------------------------------------------

    /// Atomically save the radix index and any missing content-addressed page
    /// files under `dir`.
    ///
    /// Existing page files with matching byte length are skipped so
    /// incremental saves do not rewrite unchanged pages.
    pub fn save_to_dir(&self, dir: &Path) -> Result<SaveStats, String> {
        ensure_private_dir(dir)?;
        let pages_dir = dir.join(PAGES_DIR_NAME);
        ensure_private_dir(&pages_dir)?;

        let mut pages_written = 0usize;
        let mut pages_skipped = 0usize;

        for (hash, entry) in &self.pages {
            let file_name = format!("{}.bin", hex_encode(hash));
            let page_path = pages_dir.join(file_name);
            let skip = fs::metadata(&page_path)
                .map(|m| m.is_file() && m.len() == entry.data.len() as u64)
                .unwrap_or(false);
            if skip {
                pages_skipped += 1;
                continue;
            }
            atomic_write_private_file(&page_path, &entry.data)?;
            pages_written += 1;
        }

        let index_bytes_buf = self.serialize_index()?;
        let index_path = dir.join(INDEX_FILE_NAME);
        atomic_write_private_file(&index_path, &index_bytes_buf)?;
        sync_dir(&pages_dir);
        sync_dir(dir);

        Ok(SaveStats {
            pages_written,
            pages_skipped,
            index_bytes: index_bytes_buf.len(),
        })
    }

    /// Return whether an index file (or conflicting directory entry) exists in `dir`.
    ///
    /// Distinguishes `ErrorKind::NotFound` (first boot on an empty directory) from
    /// other metadata errors so callers let `load_from_dir` surface real errors.
    pub fn has_index(dir: &Path) -> bool {
        match fs::symlink_metadata(dir.join(INDEX_FILE_NAME)) {
            Ok(_) => true,
            Err(e) => e.kind() != io::ErrorKind::NotFound,
        }
    }

    /// Load and strictly verify a persisted radix cache from `dir`.
    ///
    /// Rejects wrong `model_sha256`, bad magic/version, truncated or trailing
    /// bytes, tampered index or page payloads, and inconsistent refcounts or
    /// tree invariants.
    pub fn load_from_dir(dir: &Path, expected_model_sha256: [u8; 32]) -> Result<Self, String> {
        let index_path = dir.join(INDEX_FILE_NAME);
        let raw = fs::read(&index_path)
            .map_err(|e| format!("failed to read index {}: {e}", index_path.display()))?;
        let (mut cache, page_lens) = Self::deserialize_index(&raw, expected_model_sha256)?;

        let pages_dir = dir.join(PAGES_DIR_NAME);
        let expected_pages: Vec<([u8; 32], usize, usize)> = cache
            .pages
            .iter()
            .map(|(h, e)| (*h, page_lens[h], e.ref_count))
            .collect();
        for (hash, expected_len, ref_count) in expected_pages {
            let page_path = pages_dir.join(format!("{}.bin", hex_encode(&hash)));
            let bytes = fs::read(&page_path)
                .map_err(|e| format!("failed to read page {}: {e}", page_path.display()))?;
            if bytes.len() != expected_len {
                return Err(format!(
                    "page length mismatch for {}: expected {expected_len}, got {}",
                    hex_encode(&hash),
                    bytes.len()
                ));
            }
            let actual_hash = sha256(&bytes);
            if actual_hash != hash {
                return Err(format!("page checksum mismatch for {}", hex_encode(&hash)));
            }
            cache.pages.insert(
                hash,
                PageEntry {
                    data: bytes,
                    ref_count,
                },
            );
        }

        // Rebuild intrusive LRU list in ascending (last_access, node_id) order.
        let mut lru_candidates: Vec<(u64, usize)> = cache
            .nodes
            .iter()
            .enumerate()
            .filter(|&(id, n)| id != ROOT_ID && n.alive && n.is_leaf() && !n.pinned)
            .map(|(id, n)| (n.last_access, id))
            .collect();
        lru_candidates.sort_unstable();
        for (_, id) in lru_candidates {
            cache.lru_push_back(id);
        }

        Ok(cache)
    }

    fn serialize_index(&self) -> Result<Vec<u8>, String> {
        // Assign dense IDs in deterministic DFS pre-order so parent always precedes child.
        let mut order = Vec::with_capacity(self.live_nodes());
        let mut id_map = vec![u32::MAX; self.nodes.len()];
        let mut stack = vec![ROOT_ID];
        while let Some(orig_id) = stack.pop() {
            let dense_id = u32::try_from(order.len())
                .map_err(|_| "node count exceeds u32::MAX".to_string())?;
            id_map[orig_id] = dense_id;
            order.push(orig_id);
            for &child in self.nodes[orig_id].children.values().rev() {
                stack.push(child);
            }
        }

        let node_count =
            u32::try_from(order.len()).map_err(|_| "node count exceeds u32::MAX".to_string())?;
        let page_count = u32::try_from(self.pages.len())
            .map_err(|_| "page count exceeds u32::MAX".to_string())?;
        let page_tokens = u32::try_from(self.page_tokens)
            .map_err(|_| "page_tokens exceeds u32::MAX".to_string())?;

        let mut buf = Vec::with_capacity(128 + order.len() * 48 + self.pages.len() * 48);
        // Header (48 bytes)
        buf.extend_from_slice(&RADIX_MAGIC);
        buf.extend_from_slice(&RADIX_FORMAT_VERSION.to_le_bytes());
        buf.extend_from_slice(&page_tokens.to_le_bytes());
        buf.extend_from_slice(&self.model_sha256);

        // Metadata (24 bytes)
        buf.extend_from_slice(&(self.max_bytes as u64).to_le_bytes());
        buf.extend_from_slice(&self.clock.to_le_bytes());
        buf.extend_from_slice(&node_count.to_le_bytes());
        buf.extend_from_slice(&page_count.to_le_bytes());

        // Page table (sorted deterministically by hash via BTreeMap)
        for (hash, entry) in &self.pages {
            buf.extend_from_slice(hash);
            buf.extend_from_slice(&(entry.data.len() as u64).to_le_bytes());
            buf.extend_from_slice(&(entry.ref_count as u64).to_le_bytes());
        }

        // Nodes in pre-order
        for &orig_id in &order {
            let node = &self.nodes[orig_id];
            let parent_dense = node.parent.map_or(u32::MAX, |p| id_map[p]);
            buf.extend_from_slice(&parent_dense.to_le_bytes());

            let edge_len = u32::try_from(node.edge.len())
                .map_err(|_| "edge length exceeds u32::MAX".to_string())?;
            buf.extend_from_slice(&edge_len.to_le_bytes());
            for &tok in &node.edge {
                buf.extend_from_slice(&tok.to_le_bytes());
            }

            let mut flags = 0u8;
            if node.is_terminal {
                flags |= FLAG_TERMINAL;
            }
            if node.pinned {
                flags |= FLAG_PINNED;
            }
            buf.push(flags);
            buf.extend_from_slice(&node.hit_count.to_le_bytes());
            buf.extend_from_slice(&node.last_access.to_le_bytes());

            let full_len = u32::try_from(node.full_pages.len())
                .map_err(|_| "full_pages length exceeds u32::MAX".to_string())?;
            buf.extend_from_slice(&full_len.to_le_bytes());
            for &(page_idx, hash) in &node.full_pages {
                buf.extend_from_slice(&(page_idx as u64).to_le_bytes());
                buf.extend_from_slice(&hash);
            }

            match node.partial_page {
                None => buf.push(0),
                Some((page_idx, hash)) => {
                    buf.push(1);
                    buf.extend_from_slice(&(page_idx as u64).to_le_bytes());
                    buf.extend_from_slice(&hash);
                }
            }
        }

        // Trailer: SHA-256 over the entire preceding payload.
        let digest = sha256(&buf);
        buf.extend_from_slice(&digest);
        Ok(buf)
    }

    fn deserialize_index(
        raw: &[u8],
        expected_model_sha256: [u8; 32],
    ) -> Result<(Self, BTreeMap<[u8; 32], usize>), String> {
        const HEADER_LEN: usize = 8 + 4 + 4 + 32;
        const TRAILER_LEN: usize = 32;
        if raw.len() < HEADER_LEN + TRAILER_LEN {
            return Err("index file truncated".to_string());
        }

        let payload = &raw[..raw.len() - TRAILER_LEN];
        let stored_digest = &raw[raw.len() - TRAILER_LEN..];
        let actual_digest = sha256(payload);
        if stored_digest != actual_digest {
            return Err("index checksum mismatch".to_string());
        }

        let mut cur = Reader::new(payload);
        let magic = cur.read_bytes::<8>()?;
        if magic != RADIX_MAGIC {
            return Err("invalid radix index magic".to_string());
        }
        let version = cur.read_u32()?;
        if version != RADIX_FORMAT_VERSION {
            return Err(format!("unsupported radix index version {version}"));
        }
        let page_tokens =
            usize::try_from(cur.read_u32()?).map_err(|_| "page_tokens overflow".to_string())?;
        if page_tokens == 0 {
            return Err("corrupt index: page_tokens is zero".to_string());
        }
        let model_sha256 = cur.read_bytes::<32>()?;
        if model_sha256 != expected_model_sha256 {
            return Err("model_sha256 mismatch".to_string());
        }

        let max_bytes =
            usize::try_from(cur.read_u64()?).map_err(|_| "max_bytes overflow".to_string())?;
        let clock = cur.read_u64()?;
        let node_count =
            usize::try_from(cur.read_u32()?).map_err(|_| "node_count overflow".to_string())?;
        let page_count =
            usize::try_from(cur.read_u32()?).map_err(|_| "page_count overflow".to_string())?;

        if node_count == 0 {
            return Err("corrupt index: missing root node".to_string());
        }

        let mut pages = BTreeMap::<[u8; 32], PageEntry>::new();
        let mut expected_refs = BTreeMap::<[u8; 32], usize>::new();
        let mut page_lens = BTreeMap::<[u8; 32], usize>::new();
        let mut unique_bytes = 0usize;

        for _ in 0..page_count {
            let hash = cur.read_bytes::<32>()?;
            let len =
                usize::try_from(cur.read_u64()?).map_err(|_| "page length overflow".to_string())?;
            let ref_count = usize::try_from(cur.read_u64()?)
                .map_err(|_| "page ref_count overflow".to_string())?;
            if ref_count == 0 {
                return Err(format!(
                    "corrupt index: zero ref_count for {}",
                    hex_encode(&hash)
                ));
            }
            if pages.contains_key(&hash) {
                return Err(format!(
                    "corrupt index: duplicate page hash {}",
                    hex_encode(&hash)
                ));
            }
            unique_bytes = unique_bytes
                .checked_add(len)
                .ok_or_else(|| "unique_bytes overflow".to_string())?;
            // Placeholder buffer of expected length; actual bytes loaded and verified next.
            pages.insert(
                hash,
                PageEntry {
                    data: vec![0u8; 0],
                    ref_count,
                },
            );
            // Store declared length in a side map temporarily (avoid allocating before verification).
            page_lens.insert(hash, len);
            expected_refs.insert(hash, 0);
        }

        let mut nodes = Vec::with_capacity(node_count);
        let mut depths = Vec::with_capacity(node_count);
        let mut terminal_entries = 0usize;
        let mut logical_pages = 0usize;
        let mut logical_bytes = 0usize;

        for id in 0..node_count {
            let raw_parent = cur.read_u32()?;
            let edge_len =
                usize::try_from(cur.read_u32()?).map_err(|_| "edge_len overflow".to_string())?;
            if edge_len > cur.remaining() / 4 {
                return Err("corrupt index: edge length exceeds payload".to_string());
            }
            let mut edge = Vec::with_capacity(edge_len);
            for _ in 0..edge_len {
                edge.push(cur.read_u32()?);
            }
            let flags = cur.read_u8()?;
            if flags & !(FLAG_TERMINAL | FLAG_PINNED) != 0 {
                return Err(format!("corrupt index: unknown node flags {flags:#x}"));
            }
            let is_terminal = (flags & FLAG_TERMINAL) != 0;
            let pinned = (flags & FLAG_PINNED) != 0;
            let hit_count = cur.read_u64()?;
            let last_access = cur.read_u64()?;

            let full_count = usize::try_from(cur.read_u32()?)
                .map_err(|_| "full_page_count overflow".to_string())?;
            if full_count > cur.remaining() / 40 {
                return Err("corrupt index: full_pages length exceeds payload".to_string());
            }
            let mut full_pages = Vec::with_capacity(full_count);
            for _ in 0..full_count {
                let page_idx = usize::try_from(cur.read_u64()?)
                    .map_err(|_| "page_idx overflow".to_string())?;
                let hash = cur.read_bytes::<32>()?;
                full_pages.push((page_idx, hash));
            }

            let has_partial = cur.read_u8()?;
            let partial_page = match has_partial {
                0 => None,
                1 => {
                    let page_idx = usize::try_from(cur.read_u64()?)
                        .map_err(|_| "partial page_idx overflow".to_string())?;
                    let hash = cur.read_bytes::<32>()?;
                    Some((page_idx, hash))
                }
                _ => return Err("corrupt index: invalid partial_page marker".to_string()),
            };

            let (parent, parent_depth) = if id == ROOT_ID {
                if raw_parent != u32::MAX
                    || !edge.is_empty()
                    || is_terminal
                    || !full_pages.is_empty()
                    || partial_page.is_some()
                {
                    return Err("corrupt index: invalid root node".to_string());
                }
                (None, 0usize)
            } else {
                let p =
                    usize::try_from(raw_parent).map_err(|_| "parent index overflow".to_string())?;
                if p >= id {
                    return Err("corrupt index: invalid parent reference".to_string());
                }
                if edge.is_empty() {
                    return Err("corrupt index: non-root node has empty edge".to_string());
                }
                (Some(p), depths[p])
            };

            let node_depth = parent_depth
                .checked_add(edge.len())
                .ok_or_else(|| "node depth overflow".to_string())?;

            // Validate full_pages ordering, bounds, and page references.
            let mut prev_idx: Option<usize> = None;
            for &(page_idx, hash) in &full_pages {
                if let Some(pi) = prev_idx
                    && page_idx <= pi
                {
                    return Err("corrupt index: full_pages not strictly sorted".to_string());
                }
                prev_idx = Some(page_idx);
                let page_end = page_idx
                    .checked_add(1)
                    .and_then(|v| v.checked_mul(page_tokens))
                    .ok_or_else(|| "page_end overflow".to_string())?;
                if page_end <= parent_depth || page_end > node_depth {
                    return Err("corrupt index: full page outside node edge bounds".to_string());
                }
                let rc = expected_refs
                    .get_mut(&hash)
                    .ok_or_else(|| format!("corrupt index: missing page {}", hex_encode(&hash)))?;
                *rc = rc
                    .checked_add(1)
                    .ok_or_else(|| "ref_count overflow".to_string())?;
                logical_pages += 1;
                logical_bytes = logical_bytes
                    .checked_add(page_lens[&hash])
                    .ok_or_else(|| "logical_bytes overflow".to_string())?;
            }

            if let Some((page_idx, hash)) = partial_page {
                if !is_terminal
                    || node_depth.is_multiple_of(page_tokens)
                    || page_idx != node_depth / page_tokens
                {
                    return Err("corrupt index: invalid partial page metadata".to_string());
                }
                let rc = expected_refs.get_mut(&hash).ok_or_else(|| {
                    format!("corrupt index: missing partial page {}", hex_encode(&hash))
                })?;
                *rc = rc
                    .checked_add(1)
                    .ok_or_else(|| "ref_count overflow".to_string())?;
                logical_pages += 1;
                logical_bytes = logical_bytes
                    .checked_add(page_lens[&hash])
                    .ok_or_else(|| "logical_bytes overflow".to_string())?;
            }

            if is_terminal {
                terminal_entries += 1;
            }

            depths.push(node_depth);
            nodes.push(Node {
                alive: true,
                parent,
                edge,
                children: BTreeMap::new(),
                full_pages,
                partial_page,
                is_terminal,
                pinned,
                hit_count,
                last_access,
                lru_prev: None,
                lru_next: None,
                in_lru: false,
            });
        }

        if cur.remaining() != 0 {
            return Err("corrupt index: trailing bytes after payload".to_string());
        }

        // Link children, reject duplicate leading tokens, and verify tree minimality.
        for id in 1..node_count {
            let parent = nodes[id].parent.expect("non-root has parent");
            let first = nodes[id].edge[0];
            if nodes[parent].children.insert(first, id).is_some() {
                return Err("corrupt index: duplicate child edge prefix".to_string());
            }
        }
        for (id, node) in nodes.iter().enumerate().skip(1) {
            if !node.is_terminal && node.children.len() < 2 {
                return Err(format!(
                    "corrupt index: non-minimal internal node {id} with {} children",
                    node.children.len()
                ));
            }
        }

        // Reject corrupt refcounts by comparing serialized vs recomputed counts.
        for (hash, entry) in &pages {
            let recomputed = expected_refs[hash];
            if entry.ref_count != recomputed {
                return Err(format!(
                    "corrupt index: ref_count mismatch for {}: stored {}, actual {recomputed}",
                    hex_encode(hash),
                    entry.ref_count
                ));
            }
        }

        let cache = Self {
            model_sha256,
            page_tokens,
            max_bytes,
            nodes,
            free_list: Vec::new(),
            pages,
            unique_bytes,
            logical_bytes,
            logical_pages,
            terminal_entries,
            clock,
            lru_head: None,
            lru_tail: None,
        };
        Ok((cache, page_lens))
    }
}

// ---------------------------------------------------------------------------
// Helpers: Common Prefix, Binary Reader, Crash-Safe Private I/O
// ---------------------------------------------------------------------------

fn common_prefix_len(a: &[u32], b: &[u32]) -> usize {
    a.iter().zip(b.iter()).take_while(|(x, y)| x == y).count()
}

struct Reader<'a> {
    bytes: &'a [u8],
    pos: usize,
}

impl<'a> Reader<'a> {
    fn new(bytes: &'a [u8]) -> Self {
        Self { bytes, pos: 0 }
    }

    fn remaining(&self) -> usize {
        self.bytes.len().saturating_sub(self.pos)
    }

    fn read_bytes<const N: usize>(&mut self) -> Result<[u8; N], String> {
        if self.remaining() < N {
            return Err("index file truncated".to_string());
        }
        let arr: [u8; N] = self.bytes[self.pos..self.pos + N]
            .try_into()
            .expect("slice length checked");
        self.pos += N;
        Ok(arr)
    }

    fn read_u8(&mut self) -> Result<u8, String> {
        Ok(self.read_bytes::<1>()?[0])
    }

    fn read_u32(&mut self) -> Result<u32, String> {
        Ok(u32::from_le_bytes(self.read_bytes::<4>()?))
    }

    fn read_u64(&mut self) -> Result<u64, String> {
        Ok(u64::from_le_bytes(self.read_bytes::<8>()?))
    }
}

fn ensure_private_dir(path: &Path) -> Result<(), String> {
    fs::create_dir_all(path)
        .map_err(|e| format!("failed to create directory {}: {e}", path.display()))?;
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        fs::set_permissions(path, fs::Permissions::from_mode(0o700))
            .map_err(|e| format!("failed to chmod directory {}: {e}", path.display()))?;
    }
    Ok(())
}

struct TempFileGuard {
    path: PathBuf,
    committed: bool,
}

impl Drop for TempFileGuard {
    fn drop(&mut self) {
        if !self.committed {
            let _ = fs::remove_file(&self.path);
        }
    }
}

fn atomic_write_private_file(dest: &Path, data: &[u8]) -> Result<(), String> {
    let parent = dest
        .parent()
        .ok_or_else(|| format!("path has no parent directory: {}", dest.display()))?;
    let name = dest
        .file_name()
        .and_then(|s| s.to_str())
        .ok_or_else(|| format!("invalid file name: {}", dest.display()))?;
    let seq = TMP_SEQ.fetch_add(1, Ordering::Relaxed);
    let tmp_path = parent.join(format!(".{name}.tmp.{}.{seq}", std::process::id()));
    let mut guard = TempFileGuard {
        path: tmp_path.clone(),
        committed: false,
    };

    {
        let mut file = create_private_file(&tmp_path)
            .map_err(|e| format!("failed to create temp file {}: {e}", tmp_path.display()))?;
        file.write_all(data)
            .map_err(|e| format!("failed to write temp file {}: {e}", tmp_path.display()))?;
        file.sync_all()
            .map_err(|e| format!("failed to sync temp file {}: {e}", tmp_path.display()))?;
    }

    fs::rename(&tmp_path, dest).map_err(|e| {
        format!(
            "failed to rename {} -> {}: {e}",
            tmp_path.display(),
            dest.display()
        )
    })?;
    guard.committed = true;
    Ok(())
}

fn create_private_file(path: &Path) -> io::Result<File> {
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt;
        fs::OpenOptions::new()
            .write(true)
            .create_new(true)
            .mode(0o600)
            .open(path)
    }
    #[cfg(not(unix))]
    {
        fs::OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(path)
    }
}

fn sync_dir(path: &Path) {
    #[cfg(unix)]
    {
        if let Ok(dir) = File::open(path) {
            let _ = dir.sync_all();
        }
    }
    #[cfg(not(unix))]
    {
        let _ = path;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::{SystemTime, UNIX_EPOCH};

    const MODEL_A: [u8; 32] = [0x11; 32];
    const MODEL_B: [u8; 32] = [0x22; 32];

    struct TempDir(PathBuf);

    impl TempDir {
        fn new(label: &str) -> Self {
            let nanos = SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .expect("clock")
                .as_nanos();
            let seq = TMP_SEQ.fetch_add(1, Ordering::Relaxed);
            let path = std::env::temp_dir().join(format!(
                "ml2-radix-test-{label}-{}-{nanos}-{seq}",
                std::process::id()
            ));
            Self(path)
        }

        fn path(&self) -> &Path {
            &self.0
        }
    }

    impl Drop for TempDir {
        fn drop(&mut self) {
            let _ = fs::remove_dir_all(&self.0);
        }
    }

    fn mk_page(tag: u64, size: usize) -> Vec<u8> {
        let mut out = vec![0u8; size];
        for (i, b) in out.iter_mut().enumerate() {
            let v = tag
                .wrapping_mul(0x9e37_79b9_7f4a_7c15)
                .wrapping_add(i as u64);
            *b = (v ^ (v >> 8) ^ (v >> 24)) as u8;
        }
        out
    }

    fn mk_pages(tokens: &[u32], page_tokens: usize, size: usize, salt: u64) -> Vec<Vec<u8>> {
        tokens
            .chunks(page_tokens)
            .enumerate()
            .map(|(i, chunk)| {
                let mut h = Sha256::new();
                h.update(&salt.to_le_bytes());
                h.update(&(i as u64).to_le_bytes());
                for &t in chunk {
                    h.update(&t.to_le_bytes());
                }
                let digest = h.finalize();
                let tag = u64::from_le_bytes(digest[0..8].try_into().unwrap());
                mk_page(tag, size)
            })
            .collect()
    }

    /// Exhaustive structural invariant checker used across tests.
    fn assert_invariants(cache: &RadixCache) {
        let mut live_count = 0usize;
        let mut free_set = BTreeSet::new();
        for &id in &cache.free_list {
            assert!(id > ROOT_ID && id < cache.nodes.len());
            assert!(!cache.nodes[id].alive);
            assert!(free_set.insert(id), "duplicate id in free_list: {id}");
        }

        let mut recomputed_refs = BTreeMap::<[u8; 32], usize>::new();
        let mut recomputed_logical_pages = 0usize;
        let mut recomputed_logical_bytes = 0usize;
        let mut recomputed_terminals = 0usize;
        let mut lru_expected = BTreeSet::new();

        fn depth_of(cache: &RadixCache, mut id: usize) -> usize {
            let mut d = 0usize;
            while id != ROOT_ID {
                d += cache.nodes[id].edge.len();
                id = cache.nodes[id].parent.expect("non-root has parent");
            }
            d
        }

        for (id, node) in cache.nodes.iter().enumerate() {
            if !node.alive {
                assert!(
                    free_set.contains(&id),
                    "dead node {id} missing from free_list"
                );
                assert!(!node.in_lru);
                continue;
            }
            live_count += 1;
            if id == ROOT_ID {
                assert!(node.parent.is_none());
                assert!(node.edge.is_empty());
                assert!(!node.is_terminal);
                assert!(node.full_pages.is_empty());
                assert!(node.partial_page.is_none());
                assert!(!node.in_lru);
            } else {
                let p = node.parent.expect("non-root must have parent");
                assert!(cache.nodes[p].alive);
                assert!(!node.edge.is_empty());
                assert_eq!(cache.nodes[p].children.get(&node.edge[0]), Some(&id));
                if !node.is_terminal {
                    assert!(
                        node.children.len() >= 2,
                        "non-minimal internal node {id} with {} children",
                        node.children.len()
                    );
                }
                let d_n = depth_of(cache, id);
                let d_p = d_n - node.edge.len();
                let mut prev = None;
                for &(pidx, hash) in &node.full_pages {
                    if let Some(p_prev) = prev {
                        assert!(pidx > p_prev, "full_pages unsorted at node {id}");
                    }
                    prev = Some(pidx);
                    let end = (pidx + 1) * cache.page_tokens;
                    assert!(
                        end > d_p && end <= d_n,
                        "full_page {pidx} (end {end}) outside ({d_p}, {d_n}] at node {id}"
                    );
                    *recomputed_refs.entry(hash).or_insert(0) += 1;
                    recomputed_logical_pages += 1;
                    recomputed_logical_bytes += cache.pages[&hash].data.len();
                }
                if let Some((pidx, hash)) = node.partial_page {
                    assert!(node.is_terminal);
                    assert_ne!(d_n % cache.page_tokens, 0);
                    assert_eq!(pidx, d_n / cache.page_tokens);
                    *recomputed_refs.entry(hash).or_insert(0) += 1;
                    recomputed_logical_pages += 1;
                    recomputed_logical_bytes += cache.pages[&hash].data.len();
                }
                if node.is_terminal {
                    recomputed_terminals += 1;
                }
                if node.is_leaf() && !node.pinned {
                    lru_expected.insert(id);
                }
            }
            for (&tok, &child) in &node.children {
                assert!(cache.nodes[child].alive);
                assert_eq!(cache.nodes[child].parent, Some(id));
                assert_eq!(cache.nodes[child].edge[0], tok);
            }
        }

        assert_eq!(live_count, cache.live_nodes());
        assert_eq!(recomputed_terminals, cache.terminal_entries);
        assert_eq!(recomputed_logical_pages, cache.logical_pages);
        assert_eq!(recomputed_logical_bytes, cache.logical_bytes);

        let mut recomputed_unique_bytes = 0usize;
        assert_eq!(recomputed_refs.len(), cache.pages.len());
        for (hash, entry) in &cache.pages {
            assert!(entry.ref_count > 0);
            assert_eq!(entry.ref_count, recomputed_refs[hash]);
            assert_eq!(sha256(&entry.data), *hash);
            recomputed_unique_bytes += entry.data.len();
        }
        assert_eq!(recomputed_unique_bytes, cache.unique_bytes);
        assert!(cache.unique_bytes <= cache.max_bytes);

        // Verify intrusive LRU doubly-linked list matches unpinned leaves exactly.
        let mut lru_seen = BTreeSet::new();
        let mut prev = None;
        let mut cur = cache.lru_head;
        while let Some(id) = cur {
            assert!(lru_seen.insert(id), "cycle in LRU list at {id}");
            assert!(cache.nodes[id].in_lru);
            assert_eq!(cache.nodes[id].lru_prev, prev);
            prev = Some(id);
            cur = cache.nodes[id].lru_next;
        }
        assert_eq!(prev, cache.lru_tail);
        assert_eq!(lru_seen, lru_expected);
    }

    #[test]
    fn sha256_matches_nist_vectors() {
        assert_eq!(
            hex_encode(&sha256(b"")),
            "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"
        );
        assert_eq!(
            hex_encode(&sha256(b"abc")),
            "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
        );
        let msg = b"abcdbcdecdefdefgefghfghighijhijkijkljklmklmnlmnomnopnopq";
        assert_eq!(
            hex_encode(&sha256(msg)),
            "248d6a61d20638b8e5c026930c3e6039a33ce45964ff2167f6ecedd419db06c1"
        );
        let mut s = Sha256::new();
        s.update(&msg[..7]);
        s.update(&msg[7..31]);
        s.update(&msg[31..]);
        assert_eq!(
            hex_encode(&s.finalize()),
            "248d6a61d20638b8e5c026930c3e6039a33ce45964ff2167f6ecedd419db06c1"
        );
    }

    #[test]
    fn empty_exact_partial_split_and_multibranch_lookup() {
        let mut cache = RadixCache::new(MODEL_A, 4, 4096).unwrap();

        let empty_hit = cache.longest_prefix(&[1, 2, 3, 4]);
        assert_eq!(empty_hit.matched_tokens, 0);
        assert!(empty_hit.page_hashes.is_empty());
        assert_eq!(empty_hit.node_id, ROOT_ID);
        assert!(!empty_hit.exact);

        let root_hit = cache.longest_prefix(&[]);
        assert_eq!(root_hit.matched_tokens, 0);
        assert!(root_hit.exact);

        // Insert 12 tokens (3 full pages).
        let seq_a: Vec<u32> = (10..22).collect();
        let pages_a = mk_pages(&seq_a, 4, 64, 0);
        let hashes_a: Vec<[u8; 32]> = pages_a.iter().map(|p| sha256(p)).collect();
        let st_a = cache.insert(&seq_a, pages_a).unwrap();
        assert_eq!(st_a.splits, 0);
        assert_eq!(st_a.inserted_pages, 3);
        assert_invariants(&cache);

        // Exact lookup.
        let hit = cache.longest_prefix(&seq_a);
        assert_eq!(hit.matched_tokens, 12);
        assert_eq!(hit.page_hashes, hashes_a);
        assert!(hit.exact);
        assert!(hit.is_terminal);
        assert_eq!(hit.partial_page, None);

        // Partial lookup stopping mid-edge inside page 1 (6 tokens -> 1 full page).
        let hit_6 = cache.longest_prefix(&seq_a[..6]);
        assert_eq!(hit_6.matched_tokens, 6);
        assert_eq!(hit_6.page_hashes, hashes_a[..1]);
        assert!(!hit_6.exact);

        // Split mid-page at token 6 (branch diverges at index 6).
        let mut seq_b = seq_a[..6].to_vec();
        seq_b.extend([99, 100, 101, 102]); // total 10 tokens (2 full + 1 partial)
        let pages_b = mk_pages(&seq_b, 4, 64, 0);
        let hashes_b: Vec<[u8; 32]> = pages_b.iter().map(|p| sha256(p)).collect();
        let st_b = cache.insert(&seq_b, pages_b).unwrap();
        assert_eq!(st_b.splits, 1);
        assert_invariants(&cache);

        // Both branches return their exact full pages.
        let hit_a = cache.longest_prefix(&seq_a);
        assert_eq!(hit_a.matched_tokens, 12);
        assert_eq!(hit_a.page_hashes, hashes_a);
        let hit_b = cache.longest_prefix(&seq_b);
        assert_eq!(hit_b.matched_tokens, 10);
        assert_eq!(hit_b.page_hashes, hashes_b[..2]);
        assert_eq!(hit_b.partial_page, Some(hashes_b[2]));

        // Branch C shares 8 tokens with A (splits A's lower edge [16..22) at token 8).
        let mut seq_c = seq_a[..8].to_vec();
        seq_c.extend([200, 201, 202, 203]);
        let pages_c = mk_pages(&seq_c, 4, 64, 0);
        let hashes_c: Vec<[u8; 32]> = pages_c.iter().map(|p| sha256(p)).collect();
        let st_c = cache.insert(&seq_c, pages_c).unwrap();
        assert_eq!(st_c.splits, 1);
        assert_invariants(&cache);

        let hit_c = cache.longest_prefix(&seq_c);
        assert_eq!(hit_c.matched_tokens, 12);
        assert_eq!(hit_c.page_hashes, hashes_c);
        // Diverging query at token 9 returns 9 matched tokens and 2 full pages.
        let mut query = seq_c[..9].to_vec();
        query.push(999);
        let hit_q = cache.longest_prefix(&query);
        assert_eq!(hit_q.matched_tokens, 9);
        assert_eq!(hit_q.page_hashes, hashes_c[..2]);
        assert!(!hit_q.exact);
    }

    #[test]
    fn shared_page_deduplication_and_refcounts() {
        let mut cache = RadixCache::new(MODEL_A, 4, 4096).unwrap();
        let sys_page = mk_page(42, 128);
        let sys_hash = sha256(&sys_page);
        let page_a = mk_page(100, 128);
        let page_b = mk_page(200, 128);

        // Unrelated sequences sharing the exact same system-prompt KV page bytes.
        let s1: Vec<u32> = vec![1, 2, 3, 4, 10, 11, 12, 13];
        let s2: Vec<u32> = vec![9, 8, 7, 6, 20, 21, 22, 23];

        let st1 = cache
            .insert(&s1, vec![sys_page.clone(), page_a.clone()])
            .unwrap();
        assert_eq!(st1.inserted_pages, 2);
        assert_eq!(st1.deduplicated_pages, 0);
        assert_eq!(cache.page_ref_count(&sys_hash), 1);

        let st2 = cache
            .insert(&s2, vec![sys_page.clone(), page_b.clone()])
            .unwrap();
        assert_eq!(st2.inserted_pages, 1);
        assert_eq!(st2.deduplicated_pages, 1);
        assert_eq!(cache.page_ref_count(&sys_hash), 2);
        assert_eq!(cache.unique_pages(), 3);
        assert_eq!(cache.logical_pages(), 4);
        assert_eq!(cache.unique_bytes(), 3 * 128);
        assert_eq!(cache.logical_bytes(), 4 * 128);
        assert_invariants(&cache);

        // Also share a common tree prefix branch.
        let s3: Vec<u32> = vec![1, 2, 3, 4, 30, 31, 32, 33];
        let page_c = mk_page(300, 128);
        let st3 = cache
            .insert(&s3, vec![sys_page.clone(), page_c.clone()])
            .unwrap();
        // s1 splits at token 4, moving sys_page to the shared internal node;
        // s3 reuses that existing slot without duplicating the tree reference.
        assert_eq!(st3.splits, 1);
        assert_eq!(cache.page_ref_count(&sys_hash), 2);
        assert_eq!(cache.unique_bytes(), 4 * 128);
        assert_eq!(cache.logical_bytes(), 5 * 128);
        assert_invariants(&cache);

        // Evicting s2 drops its sys_page refcount from 2 -> 1; bytes stay intact for s1 & s3.
        cache.longest_prefix(&s1);
        cache.longest_prefix(&s3);
        cache.set_max_bytes(3 * 128);
        assert_eq!(cache.page_ref_count(&sys_hash), 1);
        assert!(cache.get_page(&sys_hash).is_some());
        assert_eq!(cache.longest_prefix(&s2).matched_tokens, 0);
        assert_eq!(cache.longest_prefix(&s1).matched_tokens, 8);
        assert_eq!(cache.longest_prefix(&s3).matched_tokens, 8);
        assert_invariants(&cache);
    }

    #[test]
    fn lru_eviction_pinning_and_parent_coalescing() {
        // Capacity holds exactly 3 pages of 100 bytes.
        let mut cache = RadixCache::new(MODEL_A, 4, 300).unwrap();

        let s1 = vec![1, 2, 3, 4, 5, 6, 7, 8]; // 200 bytes
        let s2 = vec![1, 2, 3, 4, 9, 10, 11, 12]; // splits at 4 -> adds 100 bytes (total 300)
        let s3 = vec![50, 51, 52, 53]; // 100 bytes

        let p0 = mk_page(1, 100);
        let p1 = mk_page(2, 100);
        let p2 = mk_page(3, 100);
        let p3 = mk_page(4, 100);

        let st1 = cache.insert(&s1, vec![p0.clone(), p1.clone()]).unwrap();
        let st2 = cache.insert(&s2, vec![p0.clone(), p2.clone()]).unwrap();
        assert_eq!(st2.splits, 1);
        assert_eq!(cache.unique_bytes(), 300);
        assert_eq!(cache.live_nodes(), 4); // root, mid([1..4]), s1([5..8]), s2([9..12])
        assert_invariants(&cache);

        // Touch s1 so s2 becomes the LRU leaf.
        cache.longest_prefix(&s1);

        // Inserting s3 must evict s2 (LRU) and coalesce mid([1..4]) into s1([5..8])!
        let st3 = cache.insert(&s3, vec![p3.clone()]).unwrap();
        assert_eq!(st3.evicted_leaves, 1);
        assert_eq!(cache.unique_bytes(), 300);
        assert_eq!(cache.live_nodes(), 3); // root, coalesced s1([1..8]), s3([50..53])
        assert_eq!(cache.longest_prefix(&s1).matched_tokens, 8);
        assert_eq!(cache.longest_prefix(&s2).matched_tokens, 4);
        assert_eq!(cache.longest_prefix(&s3).matched_tokens, 4);
        assert_invariants(&cache);

        // Pin s3 and confirm s1 is evicted before s3 even if s1 was more recently used.
        let s3_id = cache.longest_prefix(&s3).node_id;
        cache.pin(s3_id).unwrap();
        cache.longest_prefix(&s1);

        let s4 = vec![60, 61, 62, 63, 64, 65, 66, 67];
        let p4a = mk_page(5, 100);
        let p4b = mk_page(6, 100);
        let st4 = cache.insert(&s4, vec![p4a, p4b]).unwrap();
        assert_eq!(st4.evicted_leaves, 1);
        assert_eq!(cache.longest_prefix(&s1).matched_tokens, 0);
        assert_eq!(cache.longest_prefix(&s3).matched_tokens, 4);
        assert_eq!(cache.longest_prefix(&s4).matched_tokens, 8);
        assert_invariants(&cache);

        // Reject an entry that cannot fit with pinned s3 without corrupting existing cache.
        let huge = vec![70, 71, 72, 73, 74, 75, 76, 77, 78, 79, 80, 81];
        let err = cache
            .insert(
                &huge,
                vec![mk_page(7, 100), mk_page(8, 100), mk_page(9, 100)],
            )
            .unwrap_err();
        assert!(err.contains("insufficient unpinned capacity"));
        assert_eq!(cache.longest_prefix(&s4).matched_tokens, 8);
        assert_invariants(&cache);

        let _ = st1;
    }

    #[test]
    fn disk_round_trip_incremental_save_and_corruption_rejection() {
        let tmp = TempDir::new("persist");
        let dir = tmp.path();

        let mut cache = RadixCache::new(MODEL_A, 4, 4096).unwrap();
        let s1: Vec<u32> = (1..=8).collect();
        let s2: Vec<u32> = vec![1, 2, 3, 4, 9, 10, 11, 12];
        let p0 = mk_page(10, 128);
        let p1 = mk_page(11, 128);
        let p2 = mk_page(12, 128);
        let p0_hash = sha256(&p0);
        cache.insert(&s1, vec![p0.clone(), p1.clone()]).unwrap();
        cache.insert(&s2, vec![p0.clone(), p2.clone()]).unwrap();

        let s1_match = cache.longest_prefix(&s1);
        cache.pin(s1_match.node_id).unwrap();

        let save1 = cache.save_to_dir(dir).unwrap();
        assert_eq!(save1.pages_written, 3);
        assert_eq!(save1.pages_skipped, 0);

        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            let dir_mode = fs::metadata(dir).unwrap().permissions().mode() & 0o777;
            let pages_mode = fs::metadata(dir.join(PAGES_DIR_NAME))
                .unwrap()
                .permissions()
                .mode()
                & 0o777;
            let idx_mode = fs::metadata(dir.join(INDEX_FILE_NAME))
                .unwrap()
                .permissions()
                .mode()
                & 0o777;
            let page_mode = fs::metadata(
                dir.join(PAGES_DIR_NAME)
                    .join(format!("{}.bin", hex_encode(&p0_hash))),
            )
            .unwrap()
            .permissions()
            .mode()
                & 0o777;
            assert_eq!(dir_mode, 0o700);
            assert_eq!(pages_mode, 0o700);
            assert_eq!(idx_mode, 0o600);
            assert_eq!(page_mode, 0o600);
        }

        // Round-trip load preserves lookups, refcounts, and pinned status.
        let mut loaded = RadixCache::load_from_dir(dir, MODEL_A).unwrap();
        assert_invariants(&loaded);
        assert_eq!(loaded.unique_bytes(), cache.unique_bytes());
        assert_eq!(loaded.logical_bytes(), cache.logical_bytes());
        let hit1 = loaded.longest_prefix(&s1);
        assert_eq!(hit1.matched_tokens, 8);
        assert!(hit1.pinned);
        assert_eq!(hit1.page_hashes, vec![p0_hash, sha256(&p1)]);

        // Incremental save after adding one new branch skips all 3 existing pages.
        let s3: Vec<u32> = vec![90, 91, 92, 93, 94];
        loaded
            .insert(&s3, vec![mk_page(13, 128), mk_page(14, 32)])
            .unwrap();
        let save2 = loaded.save_to_dir(dir).unwrap();
        assert_eq!(save2.pages_skipped, 3);
        assert_eq!(save2.pages_written, 2);

        // Wrong model_sha256 rejected.
        assert!(RadixCache::load_from_dir(dir, MODEL_B).is_err());

        // Good index backup for tamper tests.
        let index_path = dir.join(INDEX_FILE_NAME);
        let good_index = fs::read(&index_path).unwrap();

        // Bad magic (even with valid recomputed trailer digest).
        let mut bad_magic = good_index.clone();
        bad_magic[0] = b'X';
        let d = sha256(&bad_magic[..bad_magic.len() - 32]);
        bad_magic[good_index.len() - 32..].copy_from_slice(&d);
        fs::write(&index_path, &bad_magic).unwrap();
        assert!(
            RadixCache::load_from_dir(dir, MODEL_A)
                .unwrap_err()
                .contains("magic")
        );

        // Bad version (with valid recomputed digest).
        let mut bad_ver = good_index.clone();
        bad_ver[8..12].copy_from_slice(&99u32.to_le_bytes());
        let d = sha256(&bad_ver[..bad_ver.len() - 32]);
        bad_ver[good_index.len() - 32..].copy_from_slice(&d);
        fs::write(&index_path, &bad_ver).unwrap();
        assert!(
            RadixCache::load_from_dir(dir, MODEL_A)
                .unwrap_err()
                .contains("version")
        );

        // Corrupt ref_count (with valid recomputed digest) rejected!
        // Page table starts at offset 48 (header) + 24 (metadata) = 72; first ref_count at 72+32+8.
        let mut bad_rc = good_index.clone();
        let rc_off = 48 + 24 + 32 + 8;
        let old_rc = u64::from_le_bytes(bad_rc[rc_off..rc_off + 8].try_into().unwrap());
        bad_rc[rc_off..rc_off + 8].copy_from_slice(&(old_rc + 1).to_le_bytes());
        let d = sha256(&bad_rc[..bad_rc.len() - 32]);
        bad_rc[good_index.len() - 32..].copy_from_slice(&d);
        fs::write(&index_path, &bad_rc).unwrap();
        assert!(
            RadixCache::load_from_dir(dir, MODEL_A)
                .unwrap_err()
                .contains("ref_count mismatch")
        );

        // Single tampered byte in index rejected by checksum.
        let mut flipped = good_index.clone();
        flipped[20] ^= 0x01;
        fs::write(&index_path, &flipped).unwrap();
        assert!(
            RadixCache::load_from_dir(dir, MODEL_A)
                .unwrap_err()
                .contains("checksum")
        );

        // Truncated index rejected.
        fs::write(&index_path, &good_index[..16]).unwrap();
        assert!(RadixCache::load_from_dir(dir, MODEL_A).is_err());

        // Trailing garbage rejected.
        let mut extended = good_index.clone();
        extended.push(0xaa);
        fs::write(&index_path, &extended).unwrap();
        assert!(RadixCache::load_from_dir(dir, MODEL_A).is_err());

        // Restore good index, then tamper a page file.
        fs::write(&index_path, &good_index).unwrap();
        let page_path = dir
            .join(PAGES_DIR_NAME)
            .join(format!("{}.bin", hex_encode(&p0_hash)));
        let mut good_page = fs::read(&page_path).unwrap();
        good_page[7] ^= 0xff;
        fs::write(&page_path, &good_page).unwrap();
        assert!(
            RadixCache::load_from_dir(dir, MODEL_A)
                .unwrap_err()
                .contains("page checksum mismatch")
        );
    }

    #[test]
    fn randomized_stress_matches_brute_force_reference() {
        struct XorShift64(u64);
        impl XorShift64 {
            fn next(&mut self) -> u64 {
                let mut x = self.0;
                x ^= x << 13;
                x ^= x >> 7;
                x ^= x << 17;
                self.0 = x;
                x
            }
            fn gen_range(&mut self, upper: usize) -> usize {
                (self.next() as usize) % upper
            }
        }

        let mut rng = XorShift64(0xdead_beef_cafe_babe);
        let page_tokens = 4;
        // Large enough to test 250+ branching sequences without eviction first.
        let mut cache = RadixCache::new(MODEL_A, page_tokens, 1024 * 1024).unwrap();
        let mut ref_seqs: Vec<Vec<u32>> = Vec::new();
        let prefixes: Vec<Vec<u32>> = vec![
            vec![],
            vec![1, 2],
            vec![1, 2, 3, 4],
            vec![1, 2, 3, 4, 5, 6],
            vec![7, 8, 9],
            vec![7, 8, 9, 10, 11, 12],
        ];

        for i in 0..250u64 {
            let base = if !ref_seqs.is_empty() && rng.gen_range(3) != 0 {
                let src = &ref_seqs[rng.gen_range(ref_seqs.len())];
                let cut = rng.gen_range(src.len() + 1);
                src[..cut].to_vec()
            } else {
                prefixes[rng.gen_range(prefixes.len())].clone()
            };
            let mut seq = base;
            let extra = rng.gen_range(14);
            for _ in 0..extra {
                seq.push(rng.gen_range(8) as u32);
            }
            if seq.is_empty() {
                seq.push(rng.gen_range(8) as u32);
            }
            let pages = mk_pages(&seq, page_tokens, 32, i + 1);
            cache.insert(&seq, pages).unwrap();
            ref_seqs.push(seq);

            if i % 25 == 24 {
                assert_invariants(&cache);
            }

            // Query a random prefix/mutation and compare matched_tokens against brute force.
            let qbase = &ref_seqs[rng.gen_range(ref_seqs.len())];
            let qlen = rng.gen_range(qbase.len() + 3);
            let mut query = qbase[..qlen.min(qbase.len())].to_vec();
            while query.len() < qlen {
                query.push(rng.gen_range(10) as u32);
            }
            if !query.is_empty() && rng.gen_range(2) == 0 {
                let flip = rng.gen_range(query.len());
                query[flip] = rng.gen_range(10) as u32;
            }

            let expected_lcp = ref_seqs
                .iter()
                .map(|s| common_prefix_len(s, &query))
                .max()
                .unwrap_or(0);
            let got = cache.longest_prefix(&query);
            assert_eq!(got.matched_tokens, expected_lcp, "mismatch at iter {i}");
            assert_eq!(got.page_hashes.len(), expected_lcp / page_tokens);
        }

        // Now enforce a tight cap to exercise heavy eviction + coalescing.
        let evicted = cache.set_max_bytes(512);
        assert!(evicted > 0);
        assert!(cache.unique_bytes() <= 512);
        assert_invariants(&cache);
    }
}
