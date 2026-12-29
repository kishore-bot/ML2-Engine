//! Prompt-lookup speculative decoding for greedy requests. On by default,
//! `ML2_SPEC_NGRAM` sets the most drafts per pass and 0 turns it off.
//! Drafts are copied from earlier text and verified by one multi-token pass.
//! A draft token is kept only when the pass's own argmax equals it, so the
//! output is the same as one-token-at-a-time greedy decoding.
//!
//! A failed pass costs more than the tokens it was meant to save, so guessing
//! has to earn its place first. Every step looks up the longest earlier match
//! of the latest tokens. While the expected gain is too small the predicted
//! token is only compared with the one the model produces, which costs
//! nothing, and that record decides when passes begin. The policy reads no
//! clock, so a prompt always takes the same steps.

use std::collections::HashMap;

/// Most draft tokens per verify pass. One more row than this fills four tiles.
pub const MAX_DRAFT: usize = 15;
/// Draft length when `ML2_SPEC_NGRAM` is not set.
const DEFAULT_DRAFT: usize = MAX_DRAFT;
/// Rows the multi-token kernels compute together. A partial tile costs a full
/// one.
const TILE: usize = 4;
/// Matches are not told apart beyond this length.
const LONGEST: usize = 16;
/// Expected speedup a pass must promise.
const MARGIN: f32 = 1.15;
/// Weight of a matching outcome in an acceptance estimate.
const STEP_HIT: f32 = 0.15;
/// Weight of a missed outcome in an acceptance estimate. Penalizing misses
/// harder stops short structured prompts from wasting verify passes.
const STEP_MISS: f32 = 0.30;

/// Draft length from `ML2_SPEC_NGRAM`. Zero or unparsable is off.
pub fn parse(value: Option<&str>) -> usize {
    match value {
        None => DEFAULT_DRAFT,
        Some(v) => v.trim().parse::<usize>().map_or(0, |n| n.min(MAX_DRAFT)),
    }
}

/// Number of leading drafts equal to the verify pass's argmax. `predictions`
/// holds one entry per fed position: after the pending token, then after each
/// draft. The first `accepted + 1` predictions are the tokens to emit.
pub fn accepted(drafts: &[i32], predictions: &[usize]) -> usize {
    drafts
        .iter()
        .zip(predictions)
        .take_while(|&(&d, &p)| usize::try_from(d).is_ok_and(|d| d == p))
        .count()
}

/// Sentinel for empty intrusive linked-list links and root suffix links.
const NONE: u32 = u32::MAX;
/// Maximum chain probes per lookup so adversarial all-same-token inputs stay
/// strictly O(1).
const PROBE_CAP: usize = 64;
/// Trailing tokens checked during `SuffixIndex::sync` in O(1).
const SYNC_TAIL_CHECK: usize = 16;
/// Default maximum states in [`SuffixAutomaton`] to bound memory.
const SAM_MAX_STATES: usize = 65_536;

/// Bijective packing of a bigram `(a, b)` into a collision-free `u64` key.
#[inline]
fn bigram_key(a: i32, b: i32) -> u64 {
    ((a as u32 as u64) << 32) | (b as u32 as u64)
}

/// Fast deterministic hash for a trigram `(a, b, c)` (collisions are verified
/// against the token slice before accepting a match).
#[inline]
fn trigram_hash(a: i32, b: i32, c: i32) -> u64 {
    let mut x = (a as u32 as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15);
    x ^= (b as u32 as u64).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    x ^= (c as u32 as u64).wrapping_mul(0x94d0_49bb_1331_11eb);
    x ^ (x >> 31)
}

/// An earlier occurrence of the final tokens found by [`SuffixIndex`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SuffixMatch {
    /// The index immediately after the matched occurrence.
    pub from: usize,
    /// Matched suffix length, in `2..=LONGEST`.
    pub len: usize,
    /// Whether all probed occurrences this long go on with the same token.
    /// They do not where the text makes a choice, such as a name out of a list.
    pub agree: bool,
    /// Continuation token of the latest occurrence of length `len`.
    pub primary: i32,
    /// Continuation token of the latest earlier occurrence of length `len`
    /// that disagrees with `primary`, if any.
    pub alt: Option<i32>,
    /// Index immediately after the alternate occurrence (`history[alt_from]`
    /// equals `alt.unwrap()`).
    pub alt_from: Option<usize>,
}

/// O(1)-amortized indexed suffix matcher backed by a collision-free bigram hash
/// table and an intrusive backward link array (`prev`), with a trigram fallback
/// when a hot bigram hits `PROBE_CAP` at match length 2.
#[derive(Clone, Debug, Default)]
pub struct SuffixIndex {
    /// Copy of indexed tokens for O(1) prefix verification and exact extension.
    tokens: Vec<i32>,
    /// Latest position `i` (`1 <= i < tokens.len()`) for each bigram key.
    heads: HashMap<u64, u32>,
    /// Intrusive backward links for bigrams (`NONE` terminates each chain).
    prev: Vec<u32>,
    /// Latest position `i` (`2 <= i < tokens.len()`) for each trigram hash.
    tri_heads: HashMap<u64, u32>,
    /// Intrusive backward links for trigrams (`NONE` terminates each chain).
    tri_prev: Vec<u32>,
}

impl SuffixIndex {
    /// Create an empty suffix index.
    pub fn new() -> Self {
        Self::default()
    }

    /// Build a suffix index from an existing token slice in O(n) time.
    pub fn from_slice(history: &[i32]) -> Self {
        let mut idx = Self::new();
        idx.reserve_additional(history.len());
        for &token in history {
            idx.push(token);
        }
        idx
    }

    /// Number of indexed tokens.
    pub fn len(&self) -> usize {
        self.tokens.len()
    }

    /// Whether the index has no tokens.
    pub fn is_empty(&self) -> bool {
        self.tokens.is_empty()
    }

    /// Clear all indexed state while retaining allocated buffers.
    pub fn clear(&mut self) {
        self.tokens.clear();
        self.heads.clear();
        self.prev.clear();
        self.tri_heads.clear();
        self.tri_prev.clear();
    }

    fn reserve_additional(&mut self, additional: usize) {
        self.tokens.reserve(additional);
        self.prev.reserve(additional);
        self.tri_prev.reserve(additional);
    }

    /// Append a single token to the index in O(1) amortized time.
    pub fn push(&mut self, token: i32) {
        let pos = self.tokens.len();
        self.tokens.push(token);
        let Ok(pos_u32) = u32::try_from(pos) else {
            self.prev.push(NONE);
            self.tri_prev.push(NONE);
            return;
        };
        if pos >= 1 {
            let key = bigram_key(self.tokens[pos - 1], token);
            let old = self.heads.insert(key, pos_u32).unwrap_or(NONE);
            self.prev.push(old);
        } else {
            self.prev.push(NONE);
        }
        if pos >= 2 {
            let tri_key = trigram_hash(self.tokens[pos - 2], self.tokens[pos - 1], token);
            let old = self.tri_heads.insert(tri_key, pos_u32).unwrap_or(NONE);
            self.tri_prev.push(old);
        } else {
            self.tri_prev.push(NONE);
        }
    }

    /// Incrementally synchronize the index with `history`.
    ///
    /// Runs in O(1) amortized time when `history` monotonically extends the
    /// previously indexed tokens, and rebuilds cleanly if `history` was reset
    /// or changed.
    pub fn sync(&mut self, history: &[i32]) {
        if !self.matches_prefix(history) {
            self.clear();
        }
        if self.tokens.len() == history.len() {
            return;
        }
        let start = self.tokens.len();
        self.reserve_additional(history.len() - start);
        for &token in &history[start..] {
            self.push(token);
        }
    }

    fn matches_prefix(&self, history: &[i32]) -> bool {
        let n = self.tokens.len();
        if n == 0 {
            return true;
        }
        if history.len() < n {
            return false;
        }
        let anchors = [0, n / 4, n / 2, (3 * n) / 4];
        for idx in anchors {
            if self.tokens[idx] != history[idx] {
                return false;
            }
        }
        let tail_start = n.saturating_sub(SYNC_TAIL_CHECK);
        self.tokens[tail_start..n] == history[tail_start..n]
    }

    /// Find the longest earlier match (up to `LONGEST`, latest among equals)
    /// of the trailing tokens of `history`, tracking top-2 distinct
    /// continuation tokens (`primary` and `alt`) and `agree`.
    ///
    /// Caller should call [`Self::sync`] first when `history` may have changed.
    pub fn lookup(&self, history: &[i32]) -> Option<SuffixMatch> {
        let n = history.len();
        if n < 2 || self.tokens.len() < n {
            return None;
        }
        let key = bigram_key(history[n - 2], history[n - 1]);
        let &(mut pos) = self.heads.get(&key)?;
        let mut best_from = 0usize;
        let mut best_len = 1usize;
        let mut primary = 0i32;
        let mut alt = None;
        let mut alt_from = None;
        let mut agree = true;
        let mut probes = 0usize;

        while pos != NONE && probes < PROBE_CAP {
            let p = pos as usize;
            pos = self.prev[p];
            if p < 1 || p >= n - 1 {
                continue;
            }
            let mut len = 2usize;
            let mut a = p - 1;
            let mut b = n - 2;
            while len < LONGEST && a > 0 && b > 0 && history[a - 1] == history[b - 1] {
                a -= 1;
                b -= 1;
                len += 1;
            }
            let next_tok = history[p + 1];
            if len > best_len {
                best_len = len;
                best_from = p + 1;
                primary = next_tok;
                alt = None;
                alt_from = None;
                agree = true;
            } else if len == best_len && next_tok != primary {
                agree = false;
                if alt.is_none() {
                    alt = Some(next_tok);
                    alt_from = Some(p + 1);
                }
            }
            if best_len == LONGEST {
                break;
            }
            probes += 1;
        }

        // If a hot bigram hit PROBE_CAP at length 2, check the trigram chain so
        // a longer match hiding behind >PROBE_CAP bigram occurrences is still
        // found in O(1) bounded time.
        if probes == PROBE_CAP && best_len == 2 && n >= 3 {
            let tri_key = trigram_hash(history[n - 3], history[n - 2], history[n - 1]);
            if let Some(&(mut tpos)) = self.tri_heads.get(&tri_key) {
                let mut tprobes = 0usize;
                while tpos != NONE && tprobes < PROBE_CAP {
                    let p = tpos as usize;
                    tpos = self.tri_prev[p];
                    if p < 2 || p >= n - 1 {
                        continue;
                    }
                    if history[p - 2] != history[n - 3]
                        || history[p - 1] != history[n - 2]
                        || history[p] != history[n - 1]
                    {
                        tprobes += 1;
                        continue;
                    }
                    let mut len = 3usize;
                    let mut a = p - 2;
                    let mut b = n - 3;
                    while len < LONGEST && a > 0 && b > 0 && history[a - 1] == history[b - 1] {
                        a -= 1;
                        b -= 1;
                        len += 1;
                    }
                    let next_tok = history[p + 1];
                    if len > best_len {
                        best_len = len;
                        best_from = p + 1;
                        primary = next_tok;
                        alt = None;
                        alt_from = None;
                        agree = true;
                    } else if len == best_len && next_tok != primary {
                        agree = false;
                        if alt.is_none() {
                            alt = Some(next_tok);
                            alt_from = Some(p + 1);
                        }
                    }
                    if best_len == LONGEST {
                        break;
                    }
                    tprobes += 1;
                }
            }
        }

        (best_len > 1).then_some(SuffixMatch {
            from: best_from,
            len: best_len,
            agree,
            primary,
            alt,
            alt_from,
        })
    }

    /// Find the first position `k` (`1 <= k < primary.len()`) where another
    /// occurrence matching the extended suffix of length
    /// `(match_len + k).min(LONGEST)` disagrees with `primary[k]`.
    fn find_fork(
        &self,
        history: &[i32],
        primary: &[i32],
        match_from: usize,
        match_len: usize,
    ) -> Option<(usize, i32, usize)> {
        let hlen = history.len();
        if self.tokens.len() < hlen {
            return None;
        }
        for (k, &expected_next) in primary.iter().enumerate().skip(1) {
            let end_pos = match_from + k - 1;
            if end_pos < 1 || end_pos >= hlen {
                break;
            }
            let target_len = (match_len + k).min(LONGEST);
            let key = bigram_key(history[end_pos - 1], history[end_pos]);
            let Some(&(mut pos)) = self.heads.get(&key) else {
                continue;
            };
            let mut probes = 0usize;
            while pos != NONE && probes < PROBE_CAP {
                let p = pos as usize;
                pos = self.prev[p];
                if p < 1 || p == end_pos || p + 1 >= hlen {
                    continue;
                }
                let mut len = 2usize;
                let mut a = p - 1;
                let mut b = end_pos - 1;
                while len < target_len && a > 0 && b > 0 && history[a - 1] == history[b - 1] {
                    a -= 1;
                    b -= 1;
                    len += 1;
                }
                if len == target_len && history[p + 1] != expected_next {
                    return Some((k, history[p + 1], p + 1));
                }
                probes += 1;
            }
        }
        None
    }
}

#[derive(Clone, Debug)]
struct SamState {
    /// Length of the longest substring in this equivalence class.
    len: usize,
    /// Suffix link (`NONE` for root state 0).
    link: u32,
    /// Latest 1-based end index (exclusive) recorded for this state.
    endpos: usize,
    /// Transitions `(token, next_state)` stored inline for small fan-out.
    next: Vec<(i32, u32)>,
}

impl SamState {
    fn get(&self, token: i32) -> Option<u32> {
        self.next
            .iter()
            .find_map(|&(t, s)| (t == token).then_some(s))
    }

    fn set(&mut self, token: i32, state: u32) {
        if let Some(entry) = self.next.iter_mut().find(|(t, _)| *t == token) {
            entry.1 = state;
        } else {
            self.next.push((token, state));
        }
    }
}

/// Compact bounded arena Suffix Automaton (SAM) with suffix links and per-state
/// `endpos` tracking.
///
/// Uses zero `unsafe` and zero extra dependencies. `push` runs in O(1)
/// amortized time up to `max_states`; `longest_suffix` returns `(endpos, len)`
/// for a valid occurrence of the longest suffix of `pattern` present in the
/// automaton.
#[derive(Clone, Debug)]
pub struct SuffixAutomaton {
    states: Vec<SamState>,
    last: u32,
    len: usize,
    max_states: usize,
}

impl Default for SuffixAutomaton {
    fn default() -> Self {
        Self::with_max_states(SAM_MAX_STATES)
    }
}

impl SuffixAutomaton {
    /// Create a new bounded suffix automaton with the default state cap.
    pub fn new() -> Self {
        Self::default()
    }

    /// Create a new suffix automaton capped at `max_states` (at least 2).
    pub fn with_max_states(max_states: usize) -> Self {
        let cap = max_states.max(2);
        Self {
            states: vec![SamState {
                len: 0,
                link: NONE,
                endpos: 0,
                next: Vec::new(),
            }],
            last: 0,
            len: 0,
            max_states: cap,
        }
    }

    /// Number of tokens pushed so far.
    pub fn len(&self) -> usize {
        self.len
    }

    /// Whether no tokens have been pushed yet.
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    /// Number of arena states currently allocated.
    pub fn state_count(&self) -> usize {
        self.states.len()
    }

    /// Whether the automaton cannot guarantee space for another push.
    pub fn is_full(&self) -> bool {
        self.states.len() + 2 > self.max_states
    }

    /// Reset the automaton to the empty root state while keeping allocations.
    pub fn clear(&mut self) {
        self.states.clear();
        self.states.push(SamState {
            len: 0,
            link: NONE,
            endpos: 0,
            next: Vec::new(),
        });
        self.last = 0;
        self.len = 0;
    }

    /// Push `token` into the automaton. Returns `false` if the state cap would
    /// be exceeded.
    pub fn push(&mut self, token: i32) -> bool {
        if self.is_full() {
            return false;
        }
        let Ok(cur) = u32::try_from(self.states.len()) else {
            return false;
        };
        self.len += 1;
        let cur_len = self.states[self.last as usize].len + 1;
        self.states.push(SamState {
            len: cur_len,
            link: 0,
            endpos: self.len,
            next: Vec::new(),
        });

        let mut p = self.last;
        while p != NONE && self.states[p as usize].get(token).is_none() {
            self.states[p as usize].set(token, cur);
            p = self.states[p as usize].link;
        }
        if p == NONE {
            self.states[cur as usize].link = 0;
        } else {
            let q = self.states[p as usize].get(token).unwrap();
            if self.states[p as usize].len + 1 == self.states[q as usize].len {
                self.states[cur as usize].link = q;
            } else {
                let clone = self.states.len() as u32;
                let cloned = SamState {
                    len: self.states[p as usize].len + 1,
                    link: self.states[q as usize].link,
                    endpos: self.states[q as usize].endpos,
                    next: self.states[q as usize].next.clone(),
                };
                self.states.push(cloned);
                while p != NONE && self.states[p as usize].get(token) == Some(q) {
                    self.states[p as usize].set(token, clone);
                    p = self.states[p as usize].link;
                }
                self.states[q as usize].link = clone;
                self.states[cur as usize].link = clone;
            }
        }
        self.last = cur;
        true
    }

    /// Return `Some((endpos, match_len))` for the longest suffix of `pattern`
    /// appearing in the automaton, where `endpos` is a valid 1-based exclusive
    /// end index in the pushed sequence.
    pub fn longest_suffix(&self, pattern: &[i32]) -> Option<(usize, usize)> {
        let mut state = 0u32;
        let mut cur_len = 0usize;
        for &token in pattern {
            while state != 0 && self.states[state as usize].get(token).is_none() {
                state = self.states[state as usize].link;
                cur_len = self.states[state as usize].len;
            }
            if let Some(next) = self.states[state as usize].get(token) {
                state = next;
                cur_len += 1;
            } else {
                state = 0;
                cur_len = 0;
            }
        }
        (cur_len > 0).then_some((self.states[state as usize].endpos, cur_len))
    }
}

/// Lossless 2-branch draft tree for speculative decoding.
///
/// Represents a primary linear draft chain (`primary`) plus an optional
/// alternate branch token (`alt`) at `fork_at` where two equal-length matches
/// disagree on their continuation.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct DraftTree {
    /// Primary draft tokens starting after the pending token.
    pub primary: Vec<i32>,
    /// Index in `primary` (`0..=primary.len()`) where the alternate branch forks.
    pub fork_at: usize,
    /// Optional alternate token diverging from `primary[fork_at]`.
    pub alt: Option<i32>,
    /// Optional continuation tokens following `alt` from the alternate match.
    pub alt_continuation: Vec<i32>,
}

/// Verify a [`DraftTree`] against greedy argmax predictions.
///
/// `primary_preds` holds one argmax per position along the primary path (after
/// the pending token, then after each token in `tree.primary`). `alt_pred`,
/// when provided, is the argmax after `[pending, primary[..fork_at], alt]`.
///
/// Returns `(took_alt, accepted_count)`:
/// - `(false, k)`: accept `primary[..k]`, emit `primary_preds[..=k]`.
/// - `(true, fork_at + 1)`: accept `primary[..fork_at]` plus `alt`, emit
///   `primary[..fork_at]`, `alt`, and `alt_pred.unwrap()`.
///
/// Because every accepted token equals the model's exact greedy argmax at that
/// prefix, this verification is completely lossless.
pub fn accepted_tree(
    tree: &DraftTree,
    primary_preds: &[usize],
    alt_pred: Option<usize>,
) -> (bool, usize) {
    let primary_acc = accepted(&tree.primary, primary_preds);
    if primary_acc == tree.fork_at
        && let Some(alt_tok) = tree.alt
        && let Ok(alt_usize) = usize::try_from(alt_tok)
        && alt_pred.is_some()
        && primary_preds.get(tree.fork_at) == Some(&alt_usize)
    {
        return (true, tree.fork_at + 1);
    }
    (false, primary_acc)
}

/// Build a linear continuation starting at `from`, wrapping into itself for
/// short-period repeating text.
fn extend_chain(history: &[i32], from: usize, count: usize) -> Vec<i32> {
    let mut out = Vec::with_capacity(count);
    for i in from..from + count {
        if let Some(&token) = history.get(i) {
            out.push(token);
        } else if let Some(&token) = out.get(i - history.len()) {
            out.push(token);
        } else {
            break;
        }
    }
    out
}

/// The longest earlier occurrence, the latest among equals.
#[cfg(test)]
fn lookup(history: &[i32]) -> Option<SuffixMatch> {
    SuffixIndex::from_slice(history).lookup(history)
}

/// Tile counts a verify pass can span: one more row than `MAX_DRAFT` fills four.
const TILES: usize = 4;

/// Cost of a verify pass by tile count, in single-token decode steps. Measured
/// once per device during calibration and then frozen; without a measurement
/// the default table is used.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Costs {
    /// Index `t` is one pass over `t` tiles. Index 0 is unused.
    tiles: [f32; TILES + 1],
}

impl Default for Costs {
    /// The constants used before any device measurement, without I8MM.
    fn default() -> Self {
        Self::linear(0.4, 1.45)
    }
}

impl Costs {
    fn linear(base: f32, tile: f32) -> Self {
        let mut tiles = [0.; TILES + 1];
        for (t, cost) in tiles.iter_mut().enumerate().skip(1) {
            *cost = base + tile * t as f32;
        }
        Self { tiles }
    }

    /// The constants for this processor. The I8MM kernels compute a tile in
    /// less time: 1.6, 2.9, 4.3 and 5.5 steps on a Snapdragon 7+ Gen 3 with an
    /// LFM2 700M Q4_K_M file.
    pub fn built_in(i8mm: bool) -> Self {
        if i8mm {
            Self::linear(0.3, 1.3)
        } else {
            Self::default()
        }
    }

    /// Build from measured ratios: `ratios[t - 1]` is one verify pass over `t`
    /// tiles divided by one single-token decode step. None unless every ratio
    /// is finite and positive.
    pub fn measured(ratios: [f32; TILES]) -> Option<Self> {
        if !ratios.iter().all(|r| r.is_finite() && *r > 0.) {
            return None;
        }
        let mut tiles = [0.; TILES + 1];
        tiles[1..].copy_from_slice(&ratios);
        Some(Self { tiles })
    }

    /// Cost of one pass over `rows` tokens, in single-token steps.
    fn cost(&self, rows: usize) -> f32 {
        self.tiles[rows.div_ceil(TILE).clamp(1, TILES)]
    }
}

/// Match lengths with their own acceptance estimate.
fn class(len: usize) -> usize {
    match len {
        0..=2 => 0,
        3..=4 => 1,
        5..=8 => 2,
        9..LONGEST => 3,
        _ => 4,
    }
}

/// Decides what to draft. It never changes which tokens are emitted, only
/// whether a verify pass is attempted and how long it is.
#[derive(Clone, Debug)]
pub struct Drafter {
    /// Verify-pass costs used to judge whether a pass pays.
    costs: Costs,
    /// Chance that the token after a match of each class is right.
    rates: [f32; 5],
    /// Match length behind the prediction or the drafts in flight.
    len: usize,
    /// The next token as predicted without a pass.
    guess: Option<i32>,
    /// Incremental O(1)-amortized suffix matcher kept synced with `history`.
    index: SuffixIndex,
    /// Predictions checked without a pass, and how many were right.
    pub watched: usize,
    pub right: usize,
}

impl Default for Drafter {
    fn default() -> Self {
        Self {
            costs: Costs::default(),
            // Conservative priors for short/medium matches so coincidental
            // template prefixes are watched before spending a verify pass.
            rates: [0.25, 0.35, 0.52, 0.70, 0.95],
            len: 0,
            guess: None,
            index: SuffixIndex::new(),
            watched: 0,
            right: 0,
        }
    }
}

impl Drafter {
    /// A drafter that judges passes with the given cost table.
    pub fn with_costs(costs: Costs) -> Self {
        Self {
            costs,
            ..Self::default()
        }
    }

    fn learn(&mut self, len: usize, right: bool) {
        let rate = &mut self.rates[class(len)];
        let step = if right { STEP_HIT } else { STEP_MISS };
        *rate += step * (f32::from(u8::from(right)) - *rate);
    }

    fn best_draft_len(&self, len: usize, max: usize) -> usize {
        // Each right token lengthens the match for the one after it.
        let (mut chance, mut expected, mut best, mut gain) = (1f32, 1f32, 0, MARGIN);
        for k in 1..=max.min(MAX_DRAFT) {
            chance *= self.rates[class(len + k - 1)];
            expected += chance;
            if (k + 1).is_multiple_of(TILE) || k == max {
                let speed = expected / self.costs.cost(k + 1);
                if speed > gain {
                    (best, gain) = (k, speed);
                }
            }
        }
        best
    }

    /// Drafts for the step that feeds the last token of `history`, at most
    /// `max`. Empty means decode one token. Follow it with `observe` or
    /// `record`.
    pub fn draft(&mut self, history: &[i32], max: usize) -> Vec<i32> {
        self.guess = None;
        self.index.sync(history);
        let Some(SuffixMatch {
            from, len, agree, ..
        }) = self.index.lookup(history)
        else {
            return Vec::new();
        };
        self.len = len;
        let best = self.best_draft_len(len, max);
        // In recorded replies fewer than one in four of such guesses was right.
        if best == 0 || !agree {
            self.guess = Some(history[from]);
            return Vec::new();
        }
        // Text that repeats with a short period runs into its own drafts.
        extend_chain(history, from, best)
    }

    /// Propose a lossless 2-branch [`DraftTree`] for the step feeding the last
    /// token of `history`, without changing [`Self::draft`] behavior.
    ///
    /// When the longest earlier matches disagree right after the matched suffix
    /// (`agree == false`), forks at `fork_at = 0` with `primary[0]` and `alt`.
    /// When they agree at position 0, searches along `primary` for the earliest
    /// downstream fork where equal-length matches diverge.
    pub fn propose_tree(&mut self, history: &[i32]) -> Option<DraftTree> {
        self.guess = None;
        self.index.sync(history);
        let m = self.index.lookup(history)?;
        self.len = m.len;

        if !m.agree
            && let Some(alt_tok) = m.alt
        {
            let max_primary = MAX_DRAFT.saturating_sub(1);
            let primary_len = self
                .best_draft_len(m.len, max_primary)
                .max(1)
                .min(max_primary);
            let primary = extend_chain(history, m.from, primary_len);
            let alt_continuation = m
                .alt_from
                .map(|af| extend_chain(history, af + 1, primary_len))
                .unwrap_or_default();
            return Some(DraftTree {
                primary,
                fork_at: 0,
                alt: Some(alt_tok),
                alt_continuation,
            });
        }

        let best = self.best_draft_len(m.len, MAX_DRAFT);
        if best == 0 {
            return None;
        }
        let mut primary = extend_chain(history, m.from, best);
        if let Some((fork_at, alt_tok, alt_from)) =
            self.index.find_fork(history, &primary, m.from, m.len)
        {
            if primary.len() == MAX_DRAFT && fork_at < primary.len().saturating_sub(1) {
                primary.pop();
            }
            if fork_at < primary.len() {
                let alt_continuation = extend_chain(history, alt_from + 1, primary.len() - fork_at);
                return Some(DraftTree {
                    primary,
                    fork_at,
                    alt: Some(alt_tok),
                    alt_continuation,
                });
            }
        }
        Some(DraftTree {
            primary,
            fork_at: 0,
            alt: None,
            alt_continuation: Vec::new(),
        })
    }

    /// Report the token of a step without drafts.
    pub fn observe(&mut self, token: i32) {
        if let Some(guess) = self.guess.take() {
            self.watched += 1;
            self.right += usize::from(guess == token);
            self.learn(self.len, guess == token);
        }
    }

    /// Report a verify pass of `drafted` tokens of which `accepted` matched.
    pub fn record(&mut self, drafted: usize, accepted: usize) {
        for i in 0..accepted.min(drafted) {
            self.learn(self.len + i, true);
        }
        if accepted < drafted {
            self.learn(self.len + accepted, false);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parse_switch() {
        assert_eq!(parse(None), MAX_DRAFT);
        assert_eq!(parse(Some("0")), 0);
        assert_eq!(parse(Some("x")), 0);
        assert_eq!(parse(Some(" 4 ")), 4);
        assert_eq!(parse(Some("999")), MAX_DRAFT);
    }

    #[test]
    fn the_longest_then_latest_match_wins() {
        // [1,2,3] occurs at 0 and at 4, [2,3] also at 8.
        let found = |h: &[i32]| lookup(h).map(|m| (m.from, m.len));
        let h = [1, 2, 3, 9, 1, 2, 3, 7, 2, 3, 5, 1, 2, 3];
        assert_eq!(found(&h), Some((7, 3)));
        assert_eq!(found(&[4, 5, 6, 7, 3, 4, 5]), Some((2, 2)));
        assert_eq!(lookup(&[1, 2, 3, 4, 5]), None);
        // One equal token is no match, and the suffix never matches itself.
        assert_eq!(lookup(&[1, 7, 2, 7]), None);
        assert_eq!(lookup(&[7]), None);
        assert_eq!(lookup(&[]), None);
        let long: Vec<i32> = (0..40).chain(0..40).collect();
        assert_eq!(found(&long), Some((40, LONGEST)));
        assert_eq!(found(&[3; 30]), Some((29, LONGEST)));
    }

    #[test]
    fn matches_that_disagree_are_not_drafted() {
        let agree = |h: &[i32]| lookup(h).unwrap().agree;
        assert!(!agree(&[1, 2, 3, 9, 1, 2, 3, 7, 1, 2, 3]));
        assert!(!agree(&[
            1, 2, 3, 7, 5, 1, 2, 3, 9, 6, 1, 2, 3, 7, 4, 1, 2, 3
        ]));
        assert!(agree(&[1, 2, 3, 7, 5, 1, 2, 3, 7, 4, 1, 2, 3]));
        // Shorter occurrences have no say.
        assert!(agree(&[2, 3, 9, 1, 2, 3, 7, 1, 2, 3]));

        let costs = Costs::built_in(true);
        // A list of names behind the same words, each with its own text.
        let words = [1, 2, 3, 4, 5, 6];
        let list = |names: [i32; 3]| -> Vec<i32> {
            let mut h = Vec::new();
            for name in names {
                h.extend(words);
                h.extend([name, 30, 31, 32]);
            }
            h.extend(words);
            h
        };
        let drafts = |h: &[i32]| Drafter::with_costs(costs).draft(h, MAX_DRAFT);
        assert!(drafts(&list([20, 21, 22])).is_empty());
        assert_eq!(drafts(&list([20, 20, 20]))[..3], [20, 30, 31]);
    }

    #[test]
    fn repeating_text_fills_whole_tiles_and_runs_into_its_drafts() {
        let mut d = Drafter::default();
        let h: Vec<i32> = [5, 6, 7].repeat(8);
        let drafts = d.draft(&h, MAX_DRAFT);
        assert!((drafts.len() + 1).is_multiple_of(TILE));
        // Passes get longer while they succeed.
        for _ in 0..20 {
            let n = d.draft(&h, MAX_DRAFT).len();
            d.record(n, n);
        }
        let drafts = d.draft(&h, MAX_DRAFT);
        assert_eq!(drafts.len(), MAX_DRAFT);
        let want: Vec<i32> = [5, 6, 7].into_iter().cycle().take(drafts.len()).collect();
        assert_eq!(drafts, want);
        // Never more than asked for.
        assert!(d.draft(&h, 5).len() <= 5);
        assert!(d.draft(&h, 0).is_empty());
    }

    #[test]
    fn missing_measurement_keeps_the_default_costs() {
        // The default table is exactly the original per-tile formula.
        let d = Costs::default();
        for rows in 1..=MAX_DRAFT + 1 {
            let old = 0.4 + 1.45 * rows.div_ceil(TILE) as f32;
            assert_eq!(d.cost(rows), old, "rows {rows}");
        }
        assert_eq!(Drafter::default().costs, d);
        assert_eq!(Drafter::with_costs(d).costs, d);
        // Same drafts with an explicit default table as with no table.
        let h: Vec<i32> = [5, 6, 7].repeat(8);
        let mut a = Drafter::default();
        let mut b = Drafter::with_costs(d);
        assert_eq!(a.draft(&h, MAX_DRAFT), b.draft(&h, MAX_DRAFT));
    }

    #[test]
    fn measured_costs_decide_whether_and_how_far_to_draft() {
        let h: Vec<i32> = [5, 6, 7].repeat(8);
        // Passes that cost as much as a decode step: draft to the maximum.
        let cheap = Costs::measured([1.; TILES]).unwrap();
        assert_eq!(
            Drafter::with_costs(cheap).draft(&h, MAX_DRAFT).len(),
            MAX_DRAFT
        );
        // Passes a hundred times a decode step never pay: no draft.
        let dear = Costs::measured([100.; TILES]).unwrap();
        assert!(Drafter::with_costs(dear).draft(&h, MAX_DRAFT).is_empty());
        // Ratios must be finite and positive, one per tile count.
        assert!(Costs::measured([1., 0., 2., 3.]).is_none());
        assert!(Costs::measured([1., f32::NAN, 2., 3.]).is_none());
        assert!(Costs::measured([1., f32::INFINITY, 2., 3.]).is_none());
        let m = Costs::measured([1.5, 2.5, 3.5, 4.5]).unwrap();
        assert_eq!(m.cost(1), 1.5);
        assert_eq!(m.cost(4), 1.5);
        assert_eq!(m.cost(5), 2.5);
        assert_eq!(m.cost(16), 4.5);
    }

    #[test]
    fn accept_prefix_only() {
        assert_eq!(accepted(&[5, 6, 7], &[5, 6, 7, 9]), 3);
        assert_eq!(accepted(&[5, 6, 7], &[5, 8, 7, 9]), 1);
        assert_eq!(accepted(&[5, 6, 7], &[4, 6, 7, 9]), 0);
        assert_eq!(accepted(&[], &[4]), 0);
        assert_eq!(accepted(&[-1], &[0]), 0);
    }

    #[test]
    fn short_matches_are_watched_until_they_prove_right() {
        // A pair and a longer run, always followed by the same tokens.
        let mut d = Drafter::default();
        let h = [1, 2, 3, 4, 8, 9, 1, 2];
        let mut steps = 0;
        while d.draft(&h, MAX_DRAFT).is_empty() {
            assert_eq!(d.guess, Some(3));
            d.observe(3);
            let n = d.draft(&[1, 2, 3, 4, 5, 9, 1, 2, 3, 4], MAX_DRAFT).len();
            if n == 0 {
                d.observe(5);
            } else {
                d.record(n, n);
            }
            steps += 1;
            assert!(steps < 40);
        }
        assert!(steps > 2);
        assert!(d.watched >= steps && d.right == d.watched);
        // Wrong guesses never lead to a pass.
        let mut d = Drafter::default();
        for _ in 0..200 {
            assert!(d.draft(&h, MAX_DRAFT).is_empty());
            d.observe(7);
        }
        assert_eq!((d.watched, d.right), (200, 0));
    }

    #[test]
    fn failed_passes_stop_drafting() {
        let mut d = Drafter::default();
        let h: Vec<i32> = (0..20).chain(0..20).collect();
        let mut passes = 0;
        loop {
            let drafts = d.draft(&h, MAX_DRAFT);
            if drafts.is_empty() {
                break;
            }
            d.record(drafts.len(), 0);
            passes += 1;
            assert!(passes < 10);
        }
        assert!(passes >= 1);
    }

    /// Fake model: next token is a function of the last two tokens, so text
    /// repeats and drafts are sometimes right and sometimes wrong.
    fn next(h: &[i32]) -> usize {
        let a = h[h.len() - 1] as usize;
        let b = if h.len() > 1 {
            h[h.len() - 2] as usize
        } else {
            0
        };
        (a * 7 + b * 3 + (a ^ b)) % 11 % 5
    }

    /// Returns the output and the cost in single-token steps.
    fn run(
        prompt: &[i32],
        limit: usize,
        max: usize,
        next: impl Fn(&[i32]) -> usize,
    ) -> (Vec<i32>, f32) {
        let mut h = prompt.to_vec();
        let mut d = Drafter::default();
        let mut spent = 0.;
        while h.len() < prompt.len() + limit {
            let room = prompt.len() + limit - h.len() - 1;
            let drafts = d.draft(&h, max.min(room));
            if drafts.is_empty() {
                let t = next(&h) as i32;
                d.observe(t);
                h.push(t);
                spent += 1.;
                continue;
            }
            spent += Costs::default().cost(drafts.len() + 1);
            let mut fed = h.clone();
            let mut predictions = vec![next(&fed)];
            for &t in &drafts {
                fed.push(t);
                predictions.push(next(&fed));
            }
            let m = accepted(&drafts, &predictions);
            d.record(drafts.len(), m);
            h.extend(predictions[..=m].iter().map(|&t| t as i32));
        }
        (h[prompt.len()..].to_vec(), spent)
    }

    #[test]
    fn drafting_never_changes_the_output() {
        for prompt in [vec![1, 2], vec![3, 1, 4, 1], vec![2, 2, 2], vec![0]] {
            let plain = run(&prompt, 120, 0, next).0;
            for max in 1..=MAX_DRAFT {
                let (got, spent) = run(&prompt, 120, max, next);
                assert_eq!(got, plain, "{prompt:?} {max}");
                assert!(spent <= 121., "{spent}");
            }
        }
    }

    #[test]
    fn text_without_repetition_costs_about_the_same() {
        // Random tokens from a small set: many short matches, no prediction.
        let noise = |h: &[i32]| {
            let mut x = 0x9e37_79b9_7f4a_7c15u64 ^ (h.len() as u64).wrapping_mul(0x2545_f491);
            x ^= x >> 12;
            x = x.wrapping_mul(0xbf58_476d_1ce4_e5b9);
            ((x >> 33) % 12) as usize
        };
        let (_, spent) = run(&[1, 2, 3], 600, MAX_DRAFT, noise);
        assert!(spent < 615., "{spent}");
        // And text that repeats gains.
        let (_, spent) = run(&[1, 2, 3], 600, MAX_DRAFT, |h| h.len() % 40);
        assert!(spent < 420., "{spent}");
    }

    #[test]
    fn short_structured_answers_avoid_wasting_verify_passes() {
        // Model a short JSON-like reply where a repeated prefix ("key": )
        // appears twice with different values, then new fields follow.
        let prompt = [1, 2, 3, 4, 5, 10, 1, 2, 3, 4, 11];
        let mut h = prompt.to_vec();
        let mut d = Drafter::with_costs(Costs::built_in(true));
        let mut drafted = 0usize;
        let mut kept = 0usize;
        let mut passes = 0usize;
        // Repeated 4-token template prefix followed by distinct payload tokens.
        let reply = [1, 2, 3, 4, 20, 21, 1, 2, 3, 4, 30, 31, 1, 2, 3, 4, 40, 41];
        let mut pos = 0;
        while pos < reply.len() {
            let room = reply.len() - pos - 1;
            let drafts = d.draft(&h, MAX_DRAFT.min(room));
            if drafts.is_empty() {
                let t = reply[pos];
                d.observe(t);
                h.push(t);
                pos += 1;
                continue;
            }
            passes += 1;
            drafted += drafts.len();
            let predictions: Vec<usize> = (0..=drafts.len())
                .map(|i| reply.get(pos + i).copied().unwrap_or(99) as usize)
                .collect();
            let m = accepted(&drafts, &predictions);
            kept += m;
            d.record(drafts.len(), m);
            h.extend(predictions[..=m].iter().map(|&t| t as i32));
            pos += m + 1;
        }
        assert!(
            passes <= 2 && drafted <= 6,
            "too many wasted guesses: passes={passes} drafted={drafted} kept={kept}"
        );
    }

    /// Brute-force reference matching the original `lookup` semantics exactly.
    fn reference_lookup(history: &[i32]) -> Option<(usize, usize, bool, i32, Option<i32>)> {
        let (&last, before) = history.split_last()?;
        let mut best = (0usize, 1usize);
        let mut agree = true;
        let mut alt = None;
        for (i, _) in before.iter().enumerate().rev().filter(|&(_, &t)| t == last) {
            let len = 1 + before[..i]
                .iter()
                .rev()
                .zip(before.iter().rev())
                .take(LONGEST - 1)
                .take_while(|(a, b)| a == b)
                .count();
            if len > best.1 {
                best = (i + 1, len);
                agree = true;
                alt = None;
            } else if len == best.1 {
                let next_tok = history[i + 1];
                if next_tok != history[best.0] {
                    agree = false;
                    if alt.is_none() {
                        alt = Some(next_tok);
                    }
                }
                if len == LONGEST {
                    break;
                }
            }
        }
        (best.1 > 1).then_some((best.0, best.1, agree, history[best.0], alt))
    }

    /// Deterministic xorshift64 PRNG (zero deps, zero clocks).
    fn rng_next(state: &mut u64) -> u64 {
        let mut x = *state;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        *state = x;
        x
    }

    fn assert_index_matches_reference(seq: &[i32], label: &str) {
        let mut idx = SuffixIndex::new();
        for len in 0..=seq.len() {
            let prefix = &seq[..len];
            idx.sync(prefix);
            let got = idx
                .lookup(prefix)
                .map(|m| (m.from, m.len, m.agree, m.primary, m.alt));
            let want = reference_lookup(prefix);
            assert_eq!(got, want, "{label} mismatch at len={len}");
        }
    }

    #[test]
    fn suffix_index_matches_reference_differential() {
        let mut rng = 0x5eed_c0de_cafe_babe_u64;

        // 400 random token sequences across small, medium, and large vocabularies.
        for case in 0..400usize {
            let vocab = match case % 4 {
                0 => 2,
                1 => 4,
                2 => 8,
                _ => 32,
            };
            let len = 1 + (rng_next(&mut rng) as usize % 80);
            let seq: Vec<i32> = (0..len)
                .map(|_| (rng_next(&mut rng) as usize % vocab) as i32)
                .collect();
            assert_index_matches_reference(&seq, &format!("random_{case}_v{vocab}"));
        }

        // 60 highly repetitive / periodic sequences (e.g. 0,1,0,1,... and all-same).
        for period in 1..=12usize {
            for trial in 0..5usize {
                let len = 40 + trial * 16;
                let seq: Vec<i32> = (0..len).map(|i| ((i + trial) % period) as i32).collect();
                assert_index_matches_reference(&seq, &format!("periodic_p{period}_t{trial}"));
            }
        }

        // 50 JSON-like structured sequences with repeated keys and varying values.
        let json_keys = [
            [100, 101, 102, 103],
            [100, 104, 102, 103],
            [105, 106, 102, 103],
        ];
        for case in 0..50usize {
            let mut seq = Vec::new();
            for field in 0..10 {
                let key = json_keys[(case + field) % json_keys.len()];
                seq.extend(key);
                seq.push(200 + (rng_next(&mut rng) as usize % 5) as i32);
                seq.push(199); // comma
            }
            assert_index_matches_reference(&seq, &format!("json_{case}"));
        }

        // 50 voice-command sequences with shared command prefixes and distinct targets.
        let cmds: [&[i32]; 4] = [&[1, 2, 3], &[1, 2, 4], &[5, 6, 3], &[1, 2, 3, 7]];
        for case in 0..50usize {
            let mut seq = Vec::new();
            for _ in 0..12 {
                let cmd = cmds[rng_next(&mut rng) as usize % cmds.len()];
                seq.extend_from_slice(cmd);
                let target = 50 + (rng_next(&mut rng) as usize % 4) as i32;
                seq.push(target);
                seq.push(99);
            }
            assert_index_matches_reference(&seq, &format!("voice_{case}"));
        }

        // Trigram fallback case: >PROBE_CAP occurrences of (0,0) hiding a length-3 match (1,0,0).
        let mut hidden = vec![1, 0, 0, 77];
        hidden.extend(std::iter::repeat_n(0, 120));
        hidden.extend([1, 0, 0]);
        let idx = SuffixIndex::from_slice(&hidden);
        let m = idx.lookup(&hidden).unwrap();
        assert_eq!((m.from, m.len, m.primary), (3, 3, 77));
    }

    #[test]
    fn suffix_index_handles_reset_and_mutation() {
        let mut idx = SuffixIndex::new();
        let a = [1, 2, 3, 9, 1, 2, 3];
        idx.sync(&a);
        assert_eq!(idx.lookup(&a).map(|m| (m.from, m.len)), Some((3, 3)));

        // Switch to a shorter history.
        let b = [4, 5, 6, 4, 5];
        idx.sync(&b);
        assert_eq!(idx.lookup(&b).map(|m| (m.from, m.len)), Some((2, 2)));

        // Mutate a token inside the trailing window at the same length.
        let c = [4, 5, 6, 7, 5];
        idx.sync(&c);
        assert_eq!(idx.lookup(&c), None);

        // Mutate an earlier anchor token at the same length.
        let d = [9, 5, 6, 7, 5];
        idx.sync(&d);
        assert_eq!(idx.lookup(&d), None);
    }

    #[test]
    fn suffix_index_adversarial_16k_repetitive() {
        let n = 16_384usize;
        // Case 1: all-same tokens.
        let ones = vec![7i32; n];
        let mut idx = SuffixIndex::new();
        let mut h = Vec::with_capacity(n);
        for &t in &ones {
            h.push(t);
            idx.sync(&h);
            let m = idx.lookup(&h);
            if h.len() >= 3 {
                let m = m.unwrap();
                assert_eq!(m.from, h.len() - 1);
                assert_eq!(m.len, (h.len() - 1).min(LONGEST));
            } else {
                assert_eq!(m, None);
            }
        }

        // Case 2: periodic 0, 1, 0, 1, ...
        let mut idx = SuffixIndex::new();
        let mut h = Vec::with_capacity(n);
        for i in 0..n {
            h.push((i & 1) as i32);
            idx.sync(&h);
            let m = idx.lookup(&h);
            if h.len() >= 4 {
                let m = m.unwrap();
                assert_eq!(m.len, (h.len() - 2).min(LONGEST));
            }
        }

        // Case 3: adversarial hot bigram ending with a mismatching prefix (never hits LONGEST).
        let mut adv = vec![0i32; n - 3];
        adv.extend([99, 0, 0]);
        let mut idx = SuffixIndex::new();
        idx.sync(&adv);
        let m = idx.lookup(&adv).unwrap();
        assert_eq!(m.len, 2);
        assert_eq!(m.primary, 99);
        assert_eq!(m.alt, Some(0));
        assert!(!m.agree);
    }

    #[test]
    fn suffix_automaton_tracks_suffixes_and_bounds() {
        let text = [1, 2, 3, 9, 1, 2, 3, 7, 2, 3];
        let mut sam = SuffixAutomaton::new();
        for &t in &text {
            assert!(sam.push(t));
        }
        assert_eq!(sam.len(), text.len());
        assert!(!sam.is_empty());

        // Exact suffix match.
        let (endpos, len) = sam.longest_suffix(&[8, 1, 2, 3]).unwrap();
        assert_eq!(len, 3);
        assert_eq!(&text[endpos - len..endpos], &[1, 2, 3]);

        // Full sequence match.
        let (endpos, len) = sam.longest_suffix(&text).unwrap();
        assert_eq!(len, text.len());
        assert_eq!(endpos, text.len());

        // Disjoint query.
        assert_eq!(sam.longest_suffix(&[42, 43]), None);

        // State bound enforcement.
        let mut bounded = SuffixAutomaton::with_max_states(8);
        let mut pushed = 0usize;
        for i in 0..50 {
            if !bounded.push(i) {
                break;
            }
            pushed += 1;
        }
        assert!(pushed < 50);
        assert!(bounded.is_full());
        assert!(bounded.state_count() <= 8);
        bounded.clear();
        assert!(bounded.is_empty());
        assert_eq!(bounded.state_count(), 1);
    }

    #[test]
    fn draft_tree_and_accepted_tree_are_lossless() {
        // Primary match with a fork at position 0.
        let tree = DraftTree {
            primary: vec![10, 20, 30],
            fork_at: 0,
            alt: Some(99),
            alt_continuation: vec![100, 101],
        };
        assert_eq!(
            accepted_tree(&tree, &[10, 20, 30, 40], Some(55)),
            (false, 3)
        );
        assert_eq!(
            accepted_tree(&tree, &[10, 20, 77, 40], Some(55)),
            (false, 2)
        );
        // Fork to alternate branch when primary[0] misses and alt matches.
        assert_eq!(
            accepted_tree(&tree, &[99, 20, 30, 40], Some(100)),
            (true, 1)
        );
        // Without alt_pred, we cannot emit post-alt token so stay on primary prefix.
        assert_eq!(accepted_tree(&tree, &[99, 20, 30, 40], None), (false, 0));
        // Full miss: neither primary[0] nor alt matches.
        assert_eq!(
            accepted_tree(&tree, &[77, 20, 30, 40], Some(100)),
            (false, 0)
        );

        // Mid-chain fork (fork_at = 2).
        let mid = DraftTree {
            primary: vec![1, 2, 3, 4],
            fork_at: 2,
            alt: Some(88),
            alt_continuation: vec![89],
        };
        // Miss before fork -> never takes alt.
        assert_eq!(accepted_tree(&mid, &[1, 9, 88, 4, 5], Some(89)), (false, 1));
        // Match prefix [1, 2], fork to alt 88.
        assert_eq!(accepted_tree(&mid, &[1, 2, 88, 4, 5], Some(89)), (true, 3));
        // Match past fork -> stays on primary.
        assert_eq!(accepted_tree(&mid, &[1, 2, 3, 99, 5], Some(89)), (false, 3));
        // Negative alt token is never accepted.
        let neg = DraftTree {
            primary: vec![1, 2],
            fork_at: 0,
            alt: Some(-1),
            alt_continuation: Vec::new(),
        };
        assert_eq!(accepted_tree(&neg, &[0, 0, 0], Some(5)), (false, 0));
        // Empty tree edge case.
        let empty = DraftTree::default();
        assert_eq!(accepted_tree(&empty, &[7], None), (false, 0));
    }

    #[test]
    fn drafter_propose_tree_handles_forks_and_agreements() {
        let mut d = Drafter::with_costs(Costs::built_in(true));

        // Disagreeing matches right at the matched suffix (fork_at = 0).
        let h_fork = [
            1, 2, 3, 4, 5, 6, 20, 30, 31, 1, 2, 3, 4, 5, 6, 21, 32, 33, 1, 2, 3, 4, 5, 6,
        ];
        let tree = d
            .propose_tree(&h_fork)
            .expect("expected 2-branch fork tree");
        assert_eq!(tree.fork_at, 0);
        assert_eq!(tree.primary[0], 21);
        assert_eq!(tree.alt, Some(20));
        assert_eq!(tree.alt_continuation.first().copied(), Some(30));
        assert!(tree.primary.len() < MAX_DRAFT);

        // Existing draft() behavior remains unchanged (refuses disagreeing match).
        assert!(d.draft(&h_fork, MAX_DRAFT).is_empty());

        // Downstream fork: [1,2,3,7] appears twice, followed by 9 then 8.
        let h_mid = [1, 2, 3, 7, 9, 10, 1, 2, 3, 7, 8, 11, 1, 2, 3];
        let mut d = Drafter::with_costs(Costs::measured([1.; TILES]).unwrap());
        let tree = d
            .propose_tree(&h_mid)
            .expect("expected downstream fork tree");
        assert_eq!(tree.fork_at, 1);
        assert_eq!(tree.primary[..2], [7, 8]);
        assert_eq!(tree.alt, Some(9));
        assert_eq!(tree.alt_continuation.first().copied(), Some(10));

        // No match -> None.
        assert_eq!(d.propose_tree(&[100, 101, 102, 103]), None);
        assert_eq!(d.propose_tree(&[1]), None);
        assert_eq!(d.propose_tree(&[]), None);
    }
}
