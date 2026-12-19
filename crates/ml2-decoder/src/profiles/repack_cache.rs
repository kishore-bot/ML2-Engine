//! On-disk copies of repacked matrices, so a second run skips the repack.
//! Opt in with `ML2_REPACK_CACHE=<dir>` on top of `ML2_ARM_REPACK=1`.
//!
//! One file per model, named by the verified SHA-256 of the GGUF, holds the
//! matrices the budget admitted. Layout, all integers little endian:
//!
//! ```text
//! 0    header, 128 bytes
//!        magic "ML2RPCK\x01", format u32, reserved u32 (0), model size u64,
//!        model SHA-256 [32], table offset u64, table entries u64,
//!        table checksum u64, file length u64, zeros, header checksum u64
//! 128  matrix data, each blob starting on a 64-byte boundary
//! ...  table, 64-byte aligned, 64 bytes per entry (the last bytes of the file)
//!        tag u32, 0 u32, start u64, rows u64, stride u64, offset u64,
//!        length u64, checksum u64, 0 u64
//! ```
//!
//! `start` is the matrix's file offset in the GGUF, which names it. `tag`
//! says which layout the blob has (`TAG_Q4K_WIDE8`; a new layout, such as a
//! Q6_K repack, takes a new tag, and entries with unknown tags are ignored).
//! Checksums are a fast non-cryptographic word hash that catches truncation
//! and bit rot. Nothing in the file is trusted: every offset and length is
//! checked against the table, the file length and the shape the caller asks
//! for, and any mismatch means "not cached". Blobs are 64-byte aligned so a
//! later version can map them read-only. Today they are read into the
//! resident buffer.
//!
//! A hit is decided per matrix: the file exists, its header matches this
//! model's digest, size and format, the table is intact, the entry's tag,
//! shape and length equal the request and the blob's checksum matches. Any
//! failure repacks that matrix in memory as before. New matrices are written
//! by `persist`, to a temporary file renamed over the old one.
use ml_tensor::quant::{self, Q4kMatrix};
use std::{
    collections::{BTreeMap, HashMap},
    fs::{self, File},
    io::{self, BufReader, BufWriter, Read, Seek, SeekFrom, Write},
    path::{Path, PathBuf},
};

const MAGIC: [u8; 8] = *b"ML2RPCK\x01";
const FORMAT: u32 = 3;
const HEADER: usize = 128;
const ENTRY: usize = 64;
const ALIGN: u64 = 64;
const MAX_ENTRIES: u64 = 1 << 16;
/// Eight interleaved rows per 256-column block, as `Q4kMatrix` keeps them.
pub(super) const TAG_Q4K_WIDE8: u32 = 1;

/// Fast hash of a byte stream, independent of how it is chunked.
pub(super) struct Sum {
    state: u64,
    tail: [u8; 8],
    n: usize,
    total: u64,
}

impl Sum {
    const P: u64 = 0x9E37_79B1_85EB_CA87;

    pub(super) fn new() -> Self {
        Self {
            state: 0x243F_6A88_85A3_08D3,
            tail: [0; 8],
            n: 0,
            total: 0,
        }
    }
    fn mix(&mut self, w: u64) {
        self.state = (self.state ^ w).wrapping_mul(Self::P).rotate_left(31);
    }
    pub(super) fn feed(&mut self, mut d: &[u8]) {
        self.total += d.len() as u64;
        while self.n != 0 && !d.is_empty() {
            self.tail[self.n] = d[0];
            self.n += 1;
            d = &d[1..];
            if self.n == 8 {
                self.mix(u64::from_le_bytes(self.tail));
                self.n = 0;
            }
        }
        if self.n != 0 {
            return;
        }
        let (words, rest) = d.as_chunks::<8>();
        for w in words {
            self.mix(u64::from_le_bytes(*w));
        }
        self.tail[..rest.len()].copy_from_slice(rest);
        self.n = rest.len();
    }
    pub(super) fn finish(mut self) -> u64 {
        let mut t = [0u8; 8];
        t[..self.n].copy_from_slice(&self.tail[..self.n]);
        self.mix(u64::from_le_bytes(t));
        self.mix(self.total);
        self.state ^ (self.state >> 29)
    }
}

fn sum_of(bytes: &[u8]) -> u64 {
    let mut s = Sum::new();
    s.feed(bytes);
    s.finish()
}

struct Summing<R> {
    inner: R,
    sum: Sum,
}
impl<R: Read> Read for Summing<R> {
    fn read(&mut self, buf: &mut [u8]) -> io::Result<usize> {
        let n = self.inner.read(buf)?;
        self.sum.feed(&buf[..n]);
        Ok(n)
    }
}

struct Counting<W> {
    inner: W,
    sum: Sum,
    written: u64,
}
impl<W: Write> Write for Counting<W> {
    fn write(&mut self, buf: &[u8]) -> io::Result<usize> {
        let n = self.inner.write(buf)?;
        self.sum.feed(&buf[..n]);
        self.written += n as u64;
        Ok(n)
    }
    fn flush(&mut self) -> io::Result<()> {
        self.inner.flush()
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Entry {
    tag: u32,
    start: u64,
    rows: u64,
    stride: u64,
    offset: u64,
    len: u64,
    sum: u64,
}

fn u64_at(b: &[u8], at: usize) -> u64 {
    u64::from_le_bytes(b[at..at + 8].try_into().unwrap())
}

impl Entry {
    fn encode(&self) -> [u8; ENTRY] {
        let mut b = [0u8; ENTRY];
        b[..4].copy_from_slice(&self.tag.to_le_bytes());
        for (i, v) in [
            self.start,
            self.rows,
            self.stride,
            self.offset,
            self.len,
            self.sum,
        ]
        .into_iter()
        .enumerate()
        {
            b[8 + 8 * i..16 + 8 * i].copy_from_slice(&v.to_le_bytes());
        }
        b
    }
    fn decode(b: &[u8]) -> Self {
        Self {
            tag: u32::from_le_bytes(b[..4].try_into().unwrap()),
            start: u64_at(b, 8),
            rows: u64_at(b, 16),
            stride: u64_at(b, 24),
            offset: u64_at(b, 32),
            len: u64_at(b, 40),
            sum: u64_at(b, 48),
        }
    }
    /// Blob length a known layout needs for this shape.
    fn expected_len(&self) -> Option<u64> {
        match self.tag {
            TAG_Q4K_WIDE8 => Q4kMatrix::required(
                usize::try_from(self.rows).ok()?,
                usize::try_from(self.stride).ok()?,
            )
            .map(|n| n as u64),
            _ => None,
        }
    }
}

#[derive(Clone, PartialEq, Eq, Debug)]
struct Key {
    digest: [u8; 32],
    size: u64,
}

fn parse_digest(hex: &str) -> Option<[u8; 32]> {
    let b = hex.as_bytes();
    if b.len() != 64 {
        return None;
    }
    let nib = |c: u8| (c as char).to_digit(16).map(|v| v as u8);
    let mut out = [0u8; 32];
    for (i, o) in out.iter_mut().enumerate() {
        *o = nib(b[2 * i])? << 4 | nib(b[2 * i + 1])?;
    }
    Some(out)
}

fn pad(w: &mut impl Write, pos: &mut u64) -> io::Result<()> {
    let n = (ALIGN - *pos % ALIGN) % ALIGN;
    w.write_all(&[0u8; ALIGN as usize][..n as usize])?;
    *pos += n;
    Ok(())
}

struct Index {
    entries: HashMap<usize, Entry>,
    file_len: u64,
}

/// Parse and validate header and table. `None` for anything not exactly right.
fn read_index(path: &Path, key: &Key) -> Option<Index> {
    let mut f = File::open(path).ok()?;
    let file_len = f.metadata().ok()?.len();
    if file_len < HEADER as u64 {
        return None;
    }
    let mut h = [0u8; HEADER];
    f.read_exact(&mut h).ok()?;
    let table_off = u64_at(&h, 56);
    let count = u64_at(&h, 64);
    if h[..8] != MAGIC
        || h[8..12] != FORMAT.to_le_bytes()
        || h[12..16] != [0; 4]
        || u64_at(&h, 16) != key.size
        || h[24..56] != key.digest
        || u64_at(&h, 80) != file_len
        || u64_at(&h, 120) != sum_of(&h[..120])
        || count > MAX_ENTRIES
        || !table_off.is_multiple_of(ALIGN)
        || table_off < HEADER as u64
        || table_off.checked_add(count * ENTRY as u64)? != file_len
    {
        return None;
    }
    let mut table = vec![0u8; count as usize * ENTRY];
    f.seek(SeekFrom::Start(table_off)).ok()?;
    f.read_exact(&mut table).ok()?;
    if sum_of(&table) != u64_at(&h, 72) {
        return None;
    }
    let mut entries = HashMap::new();
    for raw in table.as_chunks::<ENTRY>().0 {
        let e = Entry::decode(raw);
        // Unknown layouts are skipped, not fatal.
        let Some(want) = e.expected_len() else {
            continue;
        };
        if e.len != want
            || !e.offset.is_multiple_of(ALIGN)
            || e.offset < HEADER as u64
            || e.offset.checked_add(e.len)? > table_off
            || entries.insert(usize::try_from(e.start).ok()?, e).is_some()
        {
            return None;
        }
    }
    Some(Index { entries, file_len })
}

pub(super) struct RepackCache {
    path: PathBuf,
    key: Key,
    index: Option<Index>,
    write_failed: bool,
}

impl RepackCache {
    /// `None` unless `ML2_REPACK_CACHE` names a directory and the Q4_K repack
    /// is enabled.
    pub fn from_env(digest: &str, size: u64) -> Option<Self> {
        let dir = std::env::var_os("ML2_REPACK_CACHE").filter(|d| !d.is_empty())?;
        if !quant::q4_repack_enabled() {
            return None;
        }
        Self::new(Path::new(&dir), digest, size)
    }

    pub fn new(dir: &Path, digest: &str, size: u64) -> Option<Self> {
        let key = Key {
            digest: parse_digest(digest)?,
            size,
        };
        Some(Self {
            path: dir.join(format!("{digest}.ml2rpk")),
            key,
            index: None,
            write_failed: false,
        })
    }

    fn index(&mut self) -> &Index {
        let (path, key) = (&self.path, &self.key);
        self.index.get_or_insert_with(|| {
            read_index(path, key).unwrap_or(Index {
                entries: HashMap::new(),
                file_len: 0,
            })
        })
    }

    /// The stored copy of the Q4_K matrix at GGUF offset `start`, if a valid
    /// one of exactly this shape exists.
    pub fn load_q4k(&mut self, start: usize, rows: usize, stride: usize) -> Option<Q4kMatrix> {
        let index = self.index();
        let e = *index.entries.get(&start)?;
        let file_len = index.file_len;
        // A different shape is a miss that leaves the stored copy alone.
        if e.tag != TAG_Q4K_WIDE8 || e.rows != rows as u64 || e.stride != stride as u64 {
            return None;
        }
        let hit = (|| {
            let mut f = File::open(&self.path).ok()?;
            if f.metadata().ok()?.len() != file_len {
                return None;
            }
            f.seek(SeekFrom::Start(e.offset)).ok()?;
            let mut r = Summing {
                inner: BufReader::with_capacity(1 << 20, f.take(e.len)),
                sum: Sum::new(),
            };
            let m = Q4kMatrix::read_repacked(&mut r, rows, stride).ok()?;
            (r.sum.finish() == e.sum).then_some(m)
        })();
        if hit.is_none()
            && let Some(i) = &mut self.index
        {
            i.entries.remove(&start);
        }
        hit
    }

    /// Whether the blob is intact (full read, checksum compared).
    fn verify(&self, e: &Entry, file_len: u64) -> bool {
        (|| {
            let mut f = File::open(&self.path).ok()?;
            if f.metadata().ok()?.len() != file_len {
                return None;
            }
            f.seek(SeekFrom::Start(e.offset)).ok()?;
            let mut r = Summing {
                inner: BufReader::with_capacity(1 << 20, f.take(e.len)),
                sum: Sum::new(),
            };
            let n = io::copy(&mut r, &mut io::sink()).ok()?;
            (n == e.len && r.sum.finish() == e.sum).then_some(())
        })()
        .is_some()
    }

    /// Write every listed matrix, plus intact stored ones not listed, to a
    /// temporary file and rename it over the cache. The old file stays
    /// whole on any failure. Failures are logged once and later calls do
    /// nothing, so the request is never affected.
    pub fn persist(&mut self, items: &[(usize, &Q4kMatrix)]) {
        if self.write_failed {
            return;
        }
        if let Err(e) = self.try_persist(items) {
            self.write_failed = true;
            eprintln!(
                "ml2: repack cache write to {} failed: {e}",
                self.path.display()
            );
        }
    }

    fn try_persist(&mut self, items: &[(usize, &Q4kMatrix)]) -> io::Result<()> {
        self.index();
        let dir = self.path.parent().unwrap_or(Path::new("."));
        fs::create_dir_all(dir)?;
        let tmp = self
            .path
            .with_extension(format!("tmp{}", std::process::id()));
        let result = self
            .write_file(&tmp, items)
            .and_then(|index| fs::rename(&tmp, &self.path).map(|()| index));
        match result {
            Ok(index) => {
                self.index = Some(index);
                Ok(())
            }
            Err(e) => {
                let _ = fs::remove_file(&tmp);
                Err(e)
            }
        }
    }

    fn write_file(&self, tmp: &Path, items: &[(usize, &Q4kMatrix)]) -> io::Result<Index> {
        let old = self.index.as_ref();
        let mut w = BufWriter::with_capacity(1 << 20, File::create(tmp)?);
        w.write_all(&[0u8; HEADER])?;
        let mut pos = HEADER as u64;
        let mut entries: BTreeMap<usize, Entry> = BTreeMap::new();
        for &(start, m) in items {
            pad(&mut w, &mut pos)?;
            let mut c = Counting {
                inner: &mut w,
                sum: Sum::new(),
                written: 0,
            };
            m.write_repacked(&mut c)?;
            let (len, sum) = (c.written, c.sum.finish());
            entries.insert(
                start,
                Entry {
                    tag: TAG_Q4K_WIDE8,
                    start: start as u64,
                    rows: m.rows() as u64,
                    stride: m.stride() as u64,
                    offset: pos,
                    len,
                    sum,
                },
            );
            pos += len;
        }
        // Keep stored matrices this run did not hold, if still intact.
        if let Some(old) = old {
            let mut kept: Vec<_> = old
                .entries
                .iter()
                .filter(|(s, _)| !entries.contains_key(s))
                .map(|(_, e)| *e)
                .collect();
            kept.sort_by_key(|e| e.offset);
            for e in kept {
                if !self.verify(&e, old.file_len) {
                    continue;
                }
                let mut f = File::open(&self.path)?;
                f.seek(SeekFrom::Start(e.offset))?;
                pad(&mut w, &mut pos)?;
                if io::copy(&mut f.take(e.len), &mut w)? != e.len {
                    return Err(io::ErrorKind::UnexpectedEof.into());
                }
                entries.insert(e.start as usize, Entry { offset: pos, ..e });
                pos += e.len;
            }
        }
        pad(&mut w, &mut pos)?;
        let table_off = pos;
        let mut table = Vec::with_capacity(entries.len() * ENTRY);
        for e in entries.values() {
            table.extend_from_slice(&e.encode());
        }
        w.write_all(&table)?;
        let file_len = table_off + table.len() as u64;
        let mut h = [0u8; HEADER];
        h[..8].copy_from_slice(&MAGIC);
        h[8..12].copy_from_slice(&FORMAT.to_le_bytes());
        h[16..24].copy_from_slice(&self.key.size.to_le_bytes());
        h[24..56].copy_from_slice(&self.key.digest);
        h[56..64].copy_from_slice(&table_off.to_le_bytes());
        h[64..72].copy_from_slice(&(entries.len() as u64).to_le_bytes());
        h[72..80].copy_from_slice(&sum_of(&table).to_le_bytes());
        h[80..88].copy_from_slice(&file_len.to_le_bytes());
        let hs = sum_of(&h[..120]);
        h[120..].copy_from_slice(&hs.to_le_bytes());
        let mut file = w.into_inner().map_err(|e| e.into_error())?;
        file.seek(SeekFrom::Start(0))?;
        file.write_all(&h)?;
        file.flush()?;
        Ok(Index {
            entries: entries.into_iter().collect(),
            file_len,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicUsize, Ordering};

    const DIGEST: &str = "00112233445566778899aabbccddeeff00112233445566778899aabbccddeeff";
    const BLOCK: usize = 144;

    struct Dir(PathBuf);
    impl Dir {
        fn new() -> Self {
            static N: AtomicUsize = AtomicUsize::new(0);
            let p = std::env::temp_dir().join(format!(
                "ml2-repack-cache-{}-{}",
                std::process::id(),
                N.fetch_add(1, Ordering::Relaxed)
            ));
            let _ = fs::remove_dir_all(&p);
            Self(p)
        }
    }
    impl Drop for Dir {
        fn drop(&mut self) {
            let _ = fs::remove_dir_all(&self.0);
        }
    }

    fn weights(rows: usize, blocks: usize, seed: u32) -> Vec<u8> {
        let mut data: Vec<u8> = (0..rows * blocks * BLOCK)
            .map(|i| (i as u32 ^ seed).wrapping_mul(2654435761).to_le_bytes()[3])
            .collect();
        for (i, b) in data.as_chunks_mut::<BLOCK>().0.iter_mut().enumerate() {
            let scale = [0x1753u16, 0x9321, 0x03ff, 0x8001, 0, 0x3c00, 0xb76a][i % 7];
            b[..2].copy_from_slice(&scale.to_le_bytes());
            b[2..4].copy_from_slice(&(scale ^ 0x0a10).to_le_bytes());
        }
        data
    }

    fn matrix(rows: usize, blocks: usize, seed: u32) -> Q4kMatrix {
        Q4kMatrix::new(&weights(rows, blocks, seed), blocks * BLOCK).unwrap()
    }

    fn bytes(m: &Q4kMatrix) -> Vec<u8> {
        let mut v = Vec::new();
        m.write_repacked(&mut v).unwrap();
        v
    }

    fn cache(dir: &Dir) -> RepackCache {
        RepackCache::new(&dir.0, DIGEST, 1234).unwrap()
    }

    #[test]
    fn round_trip_is_bit_identical_and_aligned() {
        let dir = Dir::new();
        let shapes = [(1000usize, 9usize, 2usize), (4096, 17, 3), (777, 8, 1)];
        let mats: Vec<_> = shapes
            .iter()
            .map(|&(s, r, b)| (s, r, b, matrix(r, b, s as u32)))
            .collect();
        let mut c = cache(&dir);
        c.persist(&mats.iter().map(|(s, _, _, m)| (*s, m)).collect::<Vec<_>>());
        let mut c = cache(&dir);
        for (s, r, b, m) in &mats {
            let got = c.load_q4k(*s, *r, b * BLOCK).expect("hit");
            assert_eq!(bytes(&got), bytes(m));
            assert_eq!((got.rows(), got.stride()), (*r, b * BLOCK));
        }
        for e in c.index().entries.values() {
            assert_eq!(e.offset % 64, 0);
        }
        // Shape or offset not stored.
        assert!(c.load_q4k(1000, 10, 2 * BLOCK).is_none());
        assert!(c.load_q4k(1000, 9, 3 * BLOCK).is_none());
        assert!(c.load_q4k(5, 9, 2 * BLOCK).is_none());
        // The in-memory repack of the same bytes matches the loaded copy.
        let again = c.load_q4k(1000, 9, 2 * BLOCK);
        assert_eq!(bytes(&again.unwrap()), bytes(&matrix(9, 2, 1000)));
    }

    #[test]
    fn other_model_or_version_is_a_miss() {
        let dir = Dir::new();
        let m = matrix(9, 2, 1);
        cache(&dir).persist(&[(64, &m)]);
        assert!(cache(&dir).load_q4k(64, 9, 2 * BLOCK).is_some());
        let mut other = RepackCache::new(&dir.0, DIGEST, 1235).unwrap();
        assert!(other.load_q4k(64, 9, 2 * BLOCK).is_none());
        let mut other = RepackCache::new(&dir.0, &DIGEST.replace('0', "1"), 1234).unwrap();
        assert!(other.load_q4k(64, 9, 2 * BLOCK).is_none());
        assert!(RepackCache::new(&dir.0, "xyz", 1).is_none());

        let path = dir.0.join(format!("{DIGEST}.ml2rpk"));
        let good = fs::read(&path).unwrap();
        // Newer format with a valid header checksum.
        let mut v = good.clone();
        v[8] = FORMAT as u8 + 1;
        let hs = sum_of(&v[..120]);
        v[120..HEADER].copy_from_slice(&hs.to_le_bytes());
        fs::write(&path, &v).unwrap();
        assert!(cache(&dir).load_q4k(64, 9, 2 * BLOCK).is_none());
        // Unknown layout tag with a valid table checksum: skipped.
        let mut v = good.clone();
        let table_off = u64_at(&v, 56) as usize;
        v[table_off] = 99;
        let ts = sum_of(&v[table_off..]);
        v[72..80].copy_from_slice(&ts.to_le_bytes());
        let hs = sum_of(&v[..120]);
        v[120..HEADER].copy_from_slice(&hs.to_le_bytes());
        fs::write(&path, &v).unwrap();
        assert!(cache(&dir).load_q4k(64, 9, 2 * BLOCK).is_none());
        // A rewrite replaces it with a good file.
        let mut c = cache(&dir);
        c.persist(&[(64, &m)]);
        assert_eq!(bytes(&c.load_q4k(64, 9, 2 * BLOCK).unwrap()), bytes(&m));
    }

    #[test]
    fn truncation_and_bit_flips_never_panic_or_return_wrong_data() {
        let dir = Dir::new();
        let a = matrix(9, 2, 7);
        let b = matrix(8, 1, 8);
        cache(&dir).persist(&[(64, &a), (4096, &b)]);
        let path = dir.0.join(format!("{DIGEST}.ml2rpk"));
        let good = fs::read(&path).unwrap();
        let (want_a, want_b) = (bytes(&a), bytes(&b));
        let check = |v: &[u8]| {
            fs::write(&path, v).unwrap();
            let mut c = cache(&dir);
            let ga = c.load_q4k(64, 9, 2 * BLOCK);
            let gb = c.load_q4k(4096, 8, BLOCK);
            if let Some(m) = &ga {
                assert_eq!(bytes(m), want_a);
            }
            if let Some(m) = &gb {
                assert_eq!(bytes(m), want_b);
            }
            (ga.is_some(), gb.is_some())
        };
        assert_eq!(check(&good), (true, true));
        for n in 0..good.len() {
            let (x, y) = check(&good[..n]);
            assert!(!(x && y), "truncated to {n} still hit");
        }
        let mut grown = good.clone();
        grown.push(0);
        assert_eq!(check(&grown), (false, false));
        // Bytes outside header, blobs and table are alignment padding.
        let mut c = cache(&dir);
        fs::write(&path, &good).unwrap();
        let mut used = vec![false; good.len()];
        used[..HEADER].fill(true);
        let table_off = u64_at(&good, 56) as usize;
        used[table_off..].fill(true);
        for e in c.index().entries.values() {
            used[e.offset as usize..][..e.len as usize].fill(true);
        }
        for i in 0..good.len() {
            for mask in [0x01u8, 0x80, 0xff] {
                let mut v = good.clone();
                v[i] ^= mask;
                let (x, y) = check(&v);
                assert!(!(x && y) || !used[i], "flip at {i} went unnoticed");
            }
        }
    }

    #[test]
    fn replacing_keeps_intact_entries_leaves_no_temp_and_drops_bad_ones() {
        let dir = Dir::new();
        let (a, b, c3) = (matrix(9, 2, 1), matrix(8, 1, 2), matrix(3, 1, 3));
        let mut c = cache(&dir);
        c.persist(&[(64, &a), (4096, &b)]);
        // A later run held only a new matrix: old ones are carried over.
        let mut c = cache(&dir);
        c.persist(&[(9000, &c3)]);
        let mut c = cache(&dir);
        assert_eq!(bytes(&c.load_q4k(64, 9, 2 * BLOCK).unwrap()), bytes(&a));
        assert_eq!(bytes(&c.load_q4k(4096, 8, BLOCK).unwrap()), bytes(&b));
        assert_eq!(bytes(&c.load_q4k(9000, 3, BLOCK).unwrap()), bytes(&c3));
        let names: Vec<_> = fs::read_dir(&dir.0)
            .unwrap()
            .map(|e| e.unwrap().file_name().into_string().unwrap())
            .collect();
        assert_eq!(names, [format!("{DIGEST}.ml2rpk")]);
        // Corrupt one stored blob, then persist from another handle.
        let path = dir.0.join(format!("{DIGEST}.ml2rpk"));
        let mut v = fs::read(&path).unwrap();
        let off = c.index().entries[&4096].offset as usize;
        v[off + 100] ^= 0x55;
        fs::write(&path, &v).unwrap();
        let mut c = cache(&dir);
        assert!(c.load_q4k(4096, 8, BLOCK).is_none());
        c.persist(&[(9000, &c3)]);
        let mut c = cache(&dir);
        assert!(c.load_q4k(4096, 8, BLOCK).is_none());
        assert!(c.load_q4k(64, 9, 2 * BLOCK).is_some());
        assert!(c.load_q4k(9000, 3, BLOCK).is_some());
    }

    #[test]
    fn write_failure_is_not_fatal() {
        let dir = Dir::new();
        fs::create_dir_all(&dir.0).unwrap();
        // The cache directory is a regular file.
        let blocked = dir.0.join("file");
        fs::write(&blocked, b"x").unwrap();
        let mut c = RepackCache::new(&blocked, DIGEST, 1).unwrap();
        let m = matrix(9, 2, 1);
        c.persist(&[(64, &m)]);
        assert!(c.write_failed);
        assert!(c.load_q4k(64, 9, 2 * BLOCK).is_none());
        // A garbage file is just a miss.
        let mut c = cache(&dir);
        fs::write(dir.0.join(format!("{DIGEST}.ml2rpk")), [7u8; 1000]).unwrap();
        assert!(c.load_q4k(64, 9, 2 * BLOCK).is_none());
        c.persist(&[(64, &m)]);
        assert!(cache(&dir).load_q4k(64, 9, 2 * BLOCK).is_some());
    }

    #[test]
    fn hash_ignores_chunking() {
        let data: Vec<u8> = (0..1000u32).map(|i| (i * 31 % 251) as u8).collect();
        let whole = sum_of(&data);
        for step in [1, 3, 7, 8, 9, 100] {
            let mut s = Sum::new();
            for c in data.chunks(step) {
                s.feed(c);
            }
            assert_eq!(s.finish(), whole);
        }
        let mut d = data.clone();
        d[500] ^= 1;
        assert_ne!(sum_of(&d), whole);
    }
}
