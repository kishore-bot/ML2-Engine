//! Bounded GGUF v3 tensor index and borrowed scalar metadata.
#![forbid(unsafe_code)]
use std::collections::HashMap;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Kind {
    F32,
    Q4_0,
    Q4_1,
    IQ4NL,
    IQ4XS,
    Q5_0,
    Q6K,
    Q4K,
    Q5K,
    Q8_0,
    F16,
}
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Span {
    pub start: usize,
    pub cols: usize,
    pub rows: usize,
    pub kind: Kind,
    pub stride: usize,
}

type Result<T> = std::result::Result<T, &'static str>;
struct Reader<'a>(&'a [u8]);
impl<'a> Reader<'a> {
    fn take(&mut self, n: usize) -> Result<&'a [u8]> {
        let (data, rest) = self.0.split_at_checked(n).ok_or("truncated GGUF header")?;
        self.0 = rest;
        Ok(data)
    }
    fn u32(&mut self) -> Result<u32> {
        Ok(u32::from_le_bytes(self.take(4)?.try_into().unwrap()))
    }
    fn size(&mut self) -> Result<usize> {
        usize::try_from(u64::from_le_bytes(self.take(8)?.try_into().unwrap()))
            .map_err(|_| "GGUF integer overflow")
    }
    fn string(&mut self) -> Result<&'a [u8]> {
        let len = self.size()?;
        self.take(len)
    }
    fn skip(&mut self, kind: u32, count: usize) -> Result<()> {
        let size: usize = match kind {
            0 | 1 | 7 => 1,
            2 | 3 => 2,
            4..=6 => 4,
            10..=12 => 8,
            8 => {
                for _ in 0..count {
                    self.string()?;
                }
                return Ok(());
            }
            _ => return Err("unsupported GGUF metadata type"),
        };
        self.take(size.checked_mul(count).ok_or("GGUF array overflow")?)?;
        Ok(())
    }
}

/// Parse a full file or its header prefix. Validate ranges against the full
/// file length, without loading any tensor data or allocating tokenizer arrays.
pub fn index(bytes: &[u8], file_len: usize) -> Result<HashMap<String, Span>> {
    Header::parse(bytes)?.index(file_len)
}

fn tensor_index(
    mut r: Reader<'_>,
    count: usize,
    prefix_len: usize,
    file_len: usize,
) -> Result<HashMap<String, Span>> {
    if !(1..=4096).contains(&count) {
        return Err("unsupported GGUF table size");
    }
    let mut index = HashMap::with_capacity(count);
    for _ in 0..count {
        let name = std::str::from_utf8(r.string()?).map_err(|_| "invalid tensor name")?;
        if name.is_empty() || name.len() > 64 || name.contains('\0') {
            return Err("invalid tensor name");
        }
        let rank = r.u32()?;
        if !(1..=4).contains(&rank) {
            return Err("invalid tensor rank");
        }
        let cols = r.size()?;
        let rows = if rank > 1 { r.size()? } else { 1 };
        // Singleton trailing dimensions are equivalent to a matrix.
        for _ in 2..rank {
            if r.size()? != 1 {
                return Err("unsupported tensor shape");
            }
        }
        let (kind, block, width) = match r.u32()? {
            0 => (Kind::F32, 1, 4),
            1 => (Kind::F16, 1, 2),
            2 => (Kind::Q4_0, 32, 18),
            3 => (Kind::Q4_1, 32, 20),
            20 => (Kind::IQ4NL, 32, 18),
            23 => (Kind::IQ4XS, 256, 136),
            6 => (Kind::Q5_0, 32, 22),
            8 => (Kind::Q8_0, 32, 34),
            12 => (Kind::Q4K, 256, 144),
            13 => (Kind::Q5K, 256, 176),
            14 => (Kind::Q6K, 256, 210),
            _ => return Err("unsupported tensor type"),
        };
        if cols == 0
            || rows == 0
            || cols.max(rows) > i32::MAX as usize
            || !cols.is_multiple_of(block)
        {
            return Err("invalid tensor dimensions");
        }
        let stride = (cols / block)
            .checked_mul(width)
            .ok_or("tensor stride overflow")?;
        let start = r.size()?;
        if !start.is_multiple_of(32) {
            return Err("unaligned tensor");
        }
        if index
            .insert(
                name.to_owned(),
                Span {
                    kind,
                    cols,
                    rows,
                    stride,
                    start,
                },
            )
            .is_some()
        {
            return Err("duplicate tensor");
        }
    }
    let base = (prefix_len - r.0.len()).next_multiple_of(32);
    let mut ordered: Vec<_> = index.values_mut().collect();
    ordered.sort_unstable_by_key(|s| s.start);
    let mut end = base;
    for span in ordered {
        span.start = span
            .start
            .checked_add(base)
            .ok_or("tensor offset overflow")?;
        if span.start < end {
            return Err("overlapping tensors");
        }
        end = span
            .rows
            .checked_mul(span.stride)
            .and_then(|n| span.start.checked_add(n))
            .filter(|&n| n <= file_len)
            .ok_or("invalid tensor extent")?;
    }
    Ok(index)
}

#[derive(Debug, Clone, Copy)]
pub enum Value<'a> {
    Text(&'a str),
    Uint(u32),
    Float(f32),
    Bool(bool),
}

struct Array<'a> {
    kind: u32,
    count: usize,
    bytes: &'a [u8],
}

/// One bounded scan shared by the tensor index, model settings and tokenizer.
/// Only descriptors are retained. Array payloads borrow the verified prefix.
pub struct Header<'a> {
    values: HashMap<&'a str, Value<'a>>,
    arrays: HashMap<&'a str, Array<'a>>,
    tensor_count: usize,
    tensors: &'a [u8],
    prefix_len: usize,
    input_len: usize,
}

impl<'a> Header<'a> {
    pub fn parse(bytes: &'a [u8]) -> Result<Self> {
        let prefix_len = bytes.len().min(16 << 20);
        let mut r = Reader(&bytes[..prefix_len]);
        if r.take(4)? != b"GGUF" || r.u32()? != 3 {
            return Err("expected GGUF v3");
        }
        let tensor_count = r.size()?;
        let n = r.size()?;
        if n > 4096 {
            return Err("excess metadata");
        }
        let mut values = HashMap::new();
        let mut arrays = HashMap::new();
        let mut seen = std::collections::HashSet::with_capacity(n);
        for _ in 0..n {
            let key = std::str::from_utf8(r.string()?).map_err(|_| "invalid key")?;
            if !seen.insert(key) {
                return Err("duplicate key");
            }
            let kind = r.u32()?;
            if key == "general.alignment" && kind != 4 {
                return Err("expected 32-byte tensor alignment");
            }
            let value = match kind {
                4 => Value::Uint(r.u32()?),
                6 => Value::Float(f32::from_bits(r.u32()?)),
                7 => Value::Bool(match r.take(1)?[0] {
                    0 => false,
                    1 => true,
                    _ => return Err("invalid bool"),
                }),
                8 => Value::Text(std::str::from_utf8(r.string()?).map_err(|_| "invalid metadata")?),
                9 => {
                    let kind = r.u32()?;
                    let count = r.size()?;
                    let start = r.0;
                    r.skip(kind, count)?;
                    arrays.insert(
                        key,
                        Array {
                            kind,
                            count,
                            bytes: &start[..start.len() - r.0.len()],
                        },
                    );
                    continue;
                }
                t => {
                    r.skip(t, 1)?;
                    continue;
                }
            };
            values.insert(key, value);
        }
        Ok(Self {
            values,
            arrays,
            tensor_count,
            tensors: r.0,
            prefix_len,
            input_len: bytes.len(),
        })
    }

    pub fn index(&self, file_len: usize) -> Result<HashMap<String, Span>> {
        if self.input_len > file_len {
            return Err("invalid GGUF prefix");
        }
        if let Some(alignment) = self.values.get("general.alignment")
            && !matches!(alignment, Value::Uint(32))
        {
            return Err("expected 32-byte tensor alignment");
        }
        tensor_index(
            Reader(self.tensors),
            self.tensor_count,
            self.prefix_len,
            file_len,
        )
    }

    pub fn metadata(&self) -> &HashMap<&'a str, Value<'a>> {
        &self.values
    }

    pub fn strings(&self, key: &str) -> Result<Vec<&'a str>> {
        let a = self
            .arrays
            .get(key)
            .filter(|a| a.kind == 8)
            .ok_or("missing GGUF string array")?;
        let mut r = Reader(a.bytes);
        (0..a.count)
            .map(|_| std::str::from_utf8(r.string()?).map_err(|_| "bad UTF-8"))
            .collect()
    }

    pub fn int32s(&self, key: &str) -> Result<Vec<i32>> {
        let a = self
            .arrays
            .get(key)
            .filter(|a| a.kind == 5)
            .ok_or("missing GGUF integer array")?;
        Ok(a.bytes
            .as_chunks::<4>()
            .0
            .iter()
            .map(|&v| i32::from_le_bytes(v))
            .collect())
    }
}

pub fn metadata(bytes: &[u8]) -> Result<HashMap<&str, Value<'_>>> {
    Ok(Header::parse(bytes)?.values)
}
pub fn strings<'a>(bytes: &'a [u8], key: &str) -> Result<Vec<&'a str>> {
    Header::parse(bytes)?.strings(key)
}
pub fn int32s(bytes: &[u8], key: &str) -> Result<Vec<i32>> {
    Header::parse(bytes)?.int32s(key)
}

#[cfg(test)]
mod tests {
    use super::*;
    fn header(name: u8, offset: u64) -> Vec<u8> {
        let mut b = b"GGUF".to_vec();
        b.extend(3u32.to_le_bytes());
        b.extend(2u64.to_le_bytes());
        b.extend(0u64.to_le_bytes());
        for (key, start) in [(b'a', 0), (name, offset)] {
            b.extend(1u64.to_le_bytes());
            b.push(key);
            b.extend(1u32.to_le_bytes());
            b.extend(32u64.to_le_bytes());
            b.extend(2u32.to_le_bytes());
            b.extend(start.to_le_bytes());
        }
        b
    }
    #[test]
    fn shared_header_bounds_arrays_and_preserves_alignment() {
        let mut b = header(b'b', 32);
        let tensors = b.split_off(24);
        b[16..24].copy_from_slice(&3u64.to_le_bytes());
        for (name, kind, payload) in [
            (
                "words",
                8u32,
                [1u64.to_le_bytes().as_slice(), b"x"].concat(),
            ),
            ("ids", 5, (-42i32).to_le_bytes().to_vec()),
        ] {
            b.extend((name.len() as u64).to_le_bytes());
            b.extend(name.as_bytes());
            b.extend(9u32.to_le_bytes());
            b.extend(kind.to_le_bytes());
            b.extend(1u64.to_le_bytes());
            b.extend(payload);
        }
        b.extend(17u64.to_le_bytes());
        b.extend(b"general.alignment");
        b.extend(4u32.to_le_bytes());
        let alignment = b.len();
        b.extend(32u32.to_le_bytes());
        for n in 0..b.len() {
            assert!(Header::parse(&b[..n]).is_err());
        }
        b.extend(tensors);
        let h = Header::parse(&b).unwrap();
        assert_eq!(h.strings("words").unwrap(), ["x"]);
        assert_eq!(h.int32s("ids").unwrap(), [-42]);
        assert!(h.int32s("words").is_err());
        assert!(h.strings("ids").is_err());
        assert_eq!(
            h.index(512).unwrap()["a"].start,
            b.len().next_multiple_of(32)
        );
        b[alignment] = 64;
        assert!(index(&b, 512).is_err());
    }
    #[test]
    fn header_only_and_invalid_extents() {
        let b = header(b'b', 32);
        let spans = index(&b, 146).unwrap();
        assert_eq!(spans["a"].start, 96);
        assert_eq!(spans["b"].start, 128);
        for n in 0..b.len() {
            assert!(index(&b[..n], 146).is_err());
        }
        assert!(index(&b, 145).is_err());
        for bad in [
            header(b'a', 32),
            header(b'b', 0),
            header(b'b', 31),
            header(b'b', u64::MAX - 31),
        ] {
            assert!(index(&bad, usize::MAX).is_err());
        }
    }
}
