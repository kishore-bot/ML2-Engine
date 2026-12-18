//! Q4_K rows interleaved for SMMLA kernels on four tokens.
//!
//! Opt in with `ML2_ARM_REPACK=1`. `PackedK::dot_tile` interleaves four rows
//! on the worker stack, one block at a time, so it holds no extra weight copy.
//! `Q4kMatrix` keeps eight interleaved rows resident for a caller that owns
//! verified weights. It costs 1216 bytes per eight blocks, about 106% of the
//! original Q4_K matrix, plus zero rows padding the last group. With
//! `ML2_REPACK_ONCE=1` the decoder releases the original bytes, so the net
//! cost is the 6% of padding and scales. `Q4kMatrix::dot_one` is the
//! single-token GEMV over the same layout, with the bits of `PackedK::dot`.
//! Its activations are interleaved once per group of four tokens. A single
//! token takes `Q4kTokens::single` and an SDOT 8x1 kernel instead, which wastes
//! no column of the SMMLA tile.
//!
//! Integer sums are exact. The float operations per row, token and block are
//! those of `PackedK::dot`, so scores match it to the bit.
use super::packed::{Block, PackedK, arm_reference};
use crate::cpu::decode_half;

#[cfg(all(target_arch = "aarch64", target_endian = "little"))]
const ROWS: usize = 4;
const TOKENS: usize = 4;
const BLOCK: usize = 144;

#[cfg(all(target_arch = "aarch64", target_endian = "little"))]
/// One 256-column block of four rows.
#[repr(C)]
pub(super) struct Group {
    /// Block scale and offset scale of each row.
    pub(super) d: [f32; ROWS],
    pub(super) dmin: [f32; ROWS],
    /// Six-bit scale and minimum of each of the eight groups, per row.
    pub(super) scales: [[u8; ROWS]; 8],
    pub(super) mins: [[u8; ROWS]; 8],
    /// [plane][eight-column chunk][row pair]: eight bytes of the first row,
    /// then eight of the second. The low nibbles belong to group 2 * plane
    /// and the high nibbles to the next one, as in the GGUF block.
    pub(super) w: [[[[u8; 16]; 2]; 4]; 4],
}

#[cfg(all(target_arch = "aarch64", target_endian = "little"))]
const _: () = assert!(size_of::<Group>() == 608);

const WIDE: usize = 8;

/// One 256-column block of eight resident rows.
#[repr(C)]
pub(super) struct Wide {
    pub(super) d: [f32; WIDE],
    pub(super) dmin: [f32; WIDE],
    pub(super) scales: [[u8; WIDE]; 8],
    pub(super) mins: [[u8; WIDE]; 8],
    /// [plane][eight-column chunk][row], nibbles as in the GGUF block. Two
    /// adjacent rows fill one SMMLA weight register.
    pub(super) w: [[[[u8; 8]; WIDE]; 4]; 4],
}

const _: () = assert!(size_of::<Wide>() == 1216);

impl Wide {
    fn pack(rows: [&[u8; BLOCK]; WIDE]) -> Self {
        let mut out = Self {
            d: [0.; WIDE],
            dmin: [0.; WIDE],
            scales: [[0; WIDE]; 8],
            mins: [[0; WIDE]; 8],
            w: [[[[0; 8]; WIDE]; 4]; 4],
        };
        for (r, b) in rows.into_iter().enumerate() {
            out.d[r] = decode_half([b[0], b[1]]);
            out.dmin[r] = decode_half([b[2], b[3]]);
            for g in 0..8 {
                (out.scales[g][r], out.mins[g][r]) = super::scale_min(&b[4..16], g);
            }
            for (plane, bytes) in out.w.iter_mut().zip(b[16..].as_chunks::<32>().0) {
                for (chunk, eight) in plane.iter_mut().zip(bytes.as_chunks::<8>().0) {
                    chunk[r] = *eight;
                }
            }
        }
        out
    }
}

const WIDE_BYTES: usize = size_of::<Wide>();

impl Wide {
    fn to_bytes(&self, out: &mut [u8; WIDE_BYTES]) {
        let mut at = 0;
        for v in self.d.iter().chain(&self.dmin) {
            out[at..at + 4].copy_from_slice(&v.to_le_bytes());
            at += 4;
        }
        for row in self.scales.iter().chain(&self.mins) {
            out[at..at + WIDE].copy_from_slice(row);
            at += WIDE;
        }
        for chunk in self.w.iter().flatten().flatten() {
            out[at..at + 8].copy_from_slice(chunk);
            at += 8;
        }
        debug_assert_eq!(at, WIDE_BYTES);
    }

    fn from_bytes(b: &[u8; WIDE_BYTES]) -> Self {
        let f = |i: usize| f32::from_le_bytes(b[4 * i..4 * i + 4].try_into().unwrap());
        let mut out = Self {
            d: std::array::from_fn(f),
            dmin: std::array::from_fn(|i| f(WIDE + i)),
            scales: [[0; WIDE]; 8],
            mins: [[0; WIDE]; 8],
            w: [[[[0; 8]; WIDE]; 4]; 4],
        };
        let mut at = 64;
        for row in out.scales.iter_mut().chain(out.mins.iter_mut()) {
            row.copy_from_slice(&b[at..at + WIDE]);
            at += WIDE;
        }
        for chunk in out.w.iter_mut().flatten().flatten() {
            chunk.copy_from_slice(&b[at..at + 8]);
            at += 8;
        }
        out
    }
}

/// One activation block of four tokens.
#[repr(C)]
pub(super) struct TokenBlock {
    /// [group][eight-column chunk][token pair]: eight values of the first
    /// token, then eight of the second.
    pub(super) values: [[[[i8; 16]; 2]; 4]; 8],
    /// [group][token].
    pub(super) sums: [[i32; TOKENS]; 8],
    pub(super) scale: [f32; TOKENS],
}

/// Up to four activations interleaved for `Q4kMatrix`. Build once and share
/// between all rows and threads.
pub struct Q4kTokens {
    form: Form,
    count: usize,
}

/// One activation block of a single token, as made by `PackedK`.
#[repr(C)]
pub(super) struct OneBlock {
    pub(super) values: [i8; 256],
    pub(super) sums: [i32; 8],
    pub(super) scale: f32,
}

enum Form {
    Batch(Vec<TokenBlock>),
    One(Vec<OneBlock>),
}

impl Q4kTokens {
    /// Takes one to four tokens made with `PackedK::new`. Short groups repeat
    /// the last token, whose copies are not reported.
    pub fn new(tokens: &[PackedK]) -> Result<Self, &'static str> {
        let count = tokens.len();
        if !(1..=TOKENS).contains(&count)
            || tokens
                .iter()
                .any(|t| t.is_gemm() || t.blocks().len() != tokens[0].blocks().len())
        {
            return Err("invalid repacked activation");
        }
        let x: [&[Block]; TOKENS] = std::array::from_fn(|t| tokens[t.min(count - 1)].blocks());
        let blocks = (0..x[0].len())
            .map(|i| {
                let a = x.map(|x| &x[i]);
                TokenBlock {
                    values: std::array::from_fn(|g| {
                        std::array::from_fn(|chunk| {
                            std::array::from_fn(|pair| {
                                std::array::from_fn(|j| {
                                    a[2 * pair + j / 8].values[32 * g + 8 * chunk + j % 8]
                                })
                            })
                        })
                    }),
                    sums: std::array::from_fn(|g| a.map(|a| a.sums[g])),
                    scale: a.map(|a| a.scale),
                }
            })
            .collect();
        Ok(Self {
            form: Form::Batch(blocks),
            count,
        })
    }

    /// One token made with `PackedK::new`, for `Q4kMatrix::dot_one`. Keeps
    /// 292 bytes per block instead of the 1168 of the four-token layout.
    pub fn single(token: &PackedK) -> Result<Self, &'static str> {
        if token.is_gemm() {
            return Err("invalid repacked activation");
        }
        let blocks = token
            .blocks()
            .iter()
            .map(|a| OneBlock {
                values: a.values,
                sums: a.sums,
                scale: a.scale,
            })
            .collect();
        Ok(Self {
            form: Form::One(blocks),
            count: 1,
        })
    }

    fn batch(&self) -> &[TokenBlock] {
        match &self.form {
            Form::Batch(b) => b,
            Form::One(_) => &[],
        }
    }

    fn len(&self) -> usize {
        match &self.form {
            Form::Batch(b) => b.len(),
            Form::One(b) => b.len(),
        }
    }
}

/// Portable form of the 8x1 kernel over the same weight layout.
fn reference_one(groups: &[Wide], x: &[OneBlock]) -> [f32; WIDE] {
    let mut acc = [0f32; WIDE];
    let mut offset = acc;
    for (group, a) in groups.iter().zip(x) {
        for r in 0..WIDE {
            let (mut total, mut min) = (0i32, 0i32);
            for g in 0..8 {
                let mut sum = 0i32;
                for j in 0..32 {
                    let q = (group.w[g / 2][j / 8][r][j % 8] >> (4 * (g % 2))) & 15;
                    sum += i32::from(q) * i32::from(a.values[32 * g + j]);
                }
                total += i32::from(group.scales[g][r]) * sum;
                min += i32::from(group.mins[g][r]) * a.sums[g];
            }
            offset[r] = (group.dmin[r] * a.scale).mul_add(min as f32, offset[r]);
            acc[r] = (group.d[r] * a.scale).mul_add(total as f32, acc[r]);
        }
    }
    std::array::from_fn(|r| acc[r] - offset[r])
}

fn kernel_one(groups: &[Wide], x: &[OneBlock]) -> [f32; WIDE] {
    #[cfg(all(target_arch = "aarch64", target_endian = "little"))]
    if dotprod() {
        // SAFETY: NEON and DOTPROD were detected. All loads cover whole arrays.
        return unsafe { super::arm::repack::q4_8x1(groups, x) };
    }
    reference_one(groups, x)
}

fn dotprod() -> bool {
    cfg!(all(target_arch = "aarch64", target_endian = "little"))
        && crate::arm_isa::capabilities().neon
        && crate::arm_isa::capabilities().dotprod
}

/// Portable form of the 8x4 kernel over the same two layouts.
fn reference_wide(groups: &[Wide], x: &[TokenBlock]) -> [[f32; TOKENS]; WIDE] {
    let mut acc = [[0f32; TOKENS]; WIDE];
    let mut offset = acc;
    for (group, a) in groups.iter().zip(x) {
        for r in 0..WIDE {
            for t in 0..TOKENS {
                let (mut total, mut min) = (0i32, 0i32);
                for g in 0..8 {
                    let mut sum = 0i32;
                    for j in 0..32 {
                        let q = (group.w[g / 2][j / 8][r][j % 8] >> (4 * (g % 2))) & 15;
                        let value = a.values[g][j / 8][t / 2][8 * (t % 2) + j % 8];
                        sum += i32::from(q) * i32::from(value);
                    }
                    total += i32::from(group.scales[g][r]) * sum;
                    min += i32::from(group.mins[g][r]) * a.sums[g][t];
                }
                offset[r][t] = (group.dmin[r] * a.scale[t]).mul_add(min as f32, offset[r][t]);
                acc[r][t] = (group.d[r] * a.scale[t]).mul_add(total as f32, acc[r][t]);
            }
        }
    }
    std::array::from_fn(|r| std::array::from_fn(|t| acc[r][t] - offset[r][t]))
}

fn kernel_wide(groups: &[Wide], x: &[TokenBlock]) -> [[f32; TOKENS]; WIDE] {
    #[cfg(all(target_arch = "aarch64", target_endian = "little"))]
    if i8mm() {
        // SAFETY: NEON and I8MM were detected. All loads cover whole arrays.
        return unsafe { super::arm::repack::q4_8x4(groups, x) };
    }
    reference_wide(groups, x)
}

#[cfg(all(target_arch = "aarch64", target_endian = "little"))]
impl Group {
    #[inline]
    pub(super) fn pack(rows: [&[u8; BLOCK]; ROWS]) -> Self {
        let mut out = Self {
            d: [0.; ROWS],
            dmin: [0.; ROWS],
            scales: [[0; ROWS]; 8],
            mins: [[0; ROWS]; 8],
            w: [[[[0; 16]; 2]; 4]; 4],
        };
        for (r, b) in rows.into_iter().enumerate() {
            out.d[r] = decode_half([b[0], b[1]]);
            out.dmin[r] = decode_half([b[2], b[3]]);
            for g in 0..8 {
                (out.scales[g][r], out.mins[g][r]) = super::scale_min(&b[4..16], g);
            }
            for (plane, bytes) in out.w.iter_mut().zip(b[16..].as_chunks::<32>().0) {
                for (chunk, eight) in plane.iter_mut().zip(bytes.as_chunks::<8>().0) {
                    chunk[r / 2][8 * (r % 2)..][..8].copy_from_slice(eight);
                }
            }
        }
        out
    }
}

fn i8mm() -> bool {
    cfg!(all(target_arch = "aarch64", target_endian = "little"))
        && crate::arm_isa::capabilities().neon
        && crate::arm_isa::capabilities().i8mm
}

/// True when `ML2_ARM_REPACK=1`, read once, and the SMMLA kernel can run.
/// The ggml reference mode keeps its own rounding and takes precedence.
pub fn q4_repack_enabled() -> bool {
    static FLAG: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *FLAG.get_or_init(|| std::env::var_os("ML2_ARM_REPACK").is_some_and(|v| v == "1"))
        && i8mm()
        && !arm_reference()
}

/// True with `ML2_REPACK_ONCE=1` on top of `ML2_ARM_REPACK=1`. Decode and
/// prefill then read only the eight-row copy: the decoder releases the
/// original bytes of each matrix whose copy it built. Off by default.
pub fn q4_repack_once_enabled() -> bool {
    static FLAG: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *FLAG.get_or_init(|| std::env::var_os("ML2_REPACK_ONCE").is_some_and(|v| v == "1"))
        && q4_repack_enabled()
}

/// Score the leading complete groups of four rows for four tokens, packing
/// each block on the stack. Returns the number of rows consumed. The caller
/// has checked that `rows` is a whole number of rows.
#[cfg(all(target_arch = "aarch64", target_endian = "little"))]
pub(super) fn transient(
    tokens: &[PackedK],
    rows: &[u8],
    stride: usize,
    consume: &mut impl FnMut(usize, &[f32]),
) -> Result<usize, &'static str> {
    let [a, b, c, d] = tokens else {
        return Ok(0);
    };
    if tokens.iter().any(|t| t.blocks().len() * BLOCK != stride) {
        return Err("K width mismatch");
    }
    if tokens.iter().any(PackedK::is_gemm) || !i8mm() {
        return Ok(0);
    }
    let x = [a, b, c, d].map(PackedK::blocks);
    let mut first = 0;
    for panel in rows.chunks_exact(ROWS * stride) {
        let r: [&[[u8; BLOCK]]; ROWS] =
            std::array::from_fn(|r| panel[r * stride..][..stride].as_chunks().0);
        crate::dispatch::record(
            crate::gguf::Kind::Q4K,
            "i8mm_smmla_repack",
            ROWS,
            TOKENS,
            stride,
        );
        let groups = (0..r[0].len()).map(|i| Group::pack([&r[0][i], &r[1][i], &r[2][i], &r[3][i]]));
        // SAFETY: NEON and I8MM were detected above. The kernel indexes the
        // activation blocks with checked slices.
        for scores in unsafe { super::arm::repack::q4_4x4(groups, x) } {
            if !scores.iter().all(|v| v.is_finite()) {
                return Err("nonfinite K dot");
            }
            consume(first, &scores);
            first += 1;
        }
    }
    Ok(first)
}

/// A resident interleaved copy of one Q4_K matrix.
pub struct Q4kMatrix {
    groups: Vec<Wide>,
    rows: usize,
    blocks: usize,
}

impl Q4kMatrix {
    /// Rows scored together. Ranges starting and ending on it waste no work.
    pub const ROWS: usize = WIDE;

    /// Heap bytes, including zero rows that pad the last group.
    pub fn required(rows: usize, stride: usize) -> Option<usize> {
        if rows == 0 || stride == 0 || !stride.is_multiple_of(BLOCK) {
            return None;
        }
        let bytes = rows
            .div_ceil(WIDE)
            .checked_mul(stride / BLOCK)?
            .checked_mul(size_of::<Wide>())?;
        (bytes <= isize::MAX as usize).then_some(bytes)
    }

    pub fn new(data: &[u8], stride: usize) -> Result<Self, &'static str> {
        if stride == 0 || !data.len().is_multiple_of(stride) {
            return Err("invalid Q4_K matrix length");
        }
        let rows = data.len() / stride;
        let bytes = Self::required(rows, stride).ok_or("invalid Q4_K matrix dimensions")?;
        let blocks = stride / BLOCK;
        let mut groups = Vec::new();
        groups
            .try_reserve_exact(bytes / size_of::<Wide>())
            .map_err(|_| "Q4_K repack allocation failed")?;
        let zero = [0u8; BLOCK];
        for first in (0..rows).step_by(WIDE) {
            for i in 0..blocks {
                let group = Wide::pack(std::array::from_fn(|r| {
                    if first + r < rows {
                        data[(first + r) * stride + i * BLOCK..]
                            .first_chunk()
                            .unwrap()
                    } else {
                        &zero
                    }
                }));
                if !group.d.iter().chain(&group.dmin).all(|v| v.is_finite()) {
                    return Err("nonfinite Q4_K scale");
                }
                groups.push(group);
            }
        }
        Ok(Self {
            groups,
            rows,
            blocks,
        })
    }

    /// Rows of the original matrix.
    pub fn rows(&self) -> usize {
        self.rows
    }

    /// Bytes per row of the original matrix.
    pub fn stride(&self) -> usize {
        self.blocks * BLOCK
    }

    /// Write the resident layout, little endian, exactly `required` bytes.
    /// The format does not depend on the host, so a stored copy loads anywhere.
    pub fn write_repacked(&self, out: &mut impl std::io::Write) -> std::io::Result<()> {
        let mut buf = [0u8; WIDE_BYTES];
        for g in &self.groups {
            g.to_bytes(&mut buf);
            out.write_all(&buf)?;
        }
        Ok(())
    }

    /// Rebuild a copy written by `write_repacked` for a matrix of `rows` rows
    /// and `stride` bytes per row. Rejects short input and nonfinite scales.
    pub fn read_repacked(
        input: &mut impl std::io::Read,
        rows: usize,
        stride: usize,
    ) -> Result<Self, &'static str> {
        let bytes = Self::required(rows, stride).ok_or("invalid Q4_K matrix dimensions")?;
        let blocks = stride / BLOCK;
        let mut groups = Vec::new();
        groups
            .try_reserve_exact(bytes / WIDE_BYTES)
            .map_err(|_| "Q4_K repack allocation failed")?;
        let mut buf = [0u8; WIDE_BYTES];
        for _ in 0..bytes / WIDE_BYTES {
            input
                .read_exact(&mut buf)
                .map_err(|_| "short repacked Q4_K data")?;
            let group = Wide::from_bytes(&buf);
            if !group.d.iter().chain(&group.dmin).all(|v| v.is_finite()) {
                return Err("nonfinite Q4_K scale");
            }
            groups.push(group);
        }
        Ok(Self {
            groups,
            rows,
            blocks,
        })
    }

    /// Single-token GEMV over rows `first..first + count`. `x` holds exactly
    /// one token; `consume` gets the row relative to `first` and its score.
    /// The float steps and their order are those of `PackedK::dot`, so the
    /// scores have the same bits as the original layout on every path.
    pub fn dot_one(
        &self,
        x: &Q4kTokens,
        first: usize,
        count: usize,
        mut consume: impl FnMut(usize, f32),
    ) -> Result<(), &'static str> {
        if x.count != 1 {
            return Err("single-token repacked projection needs one token");
        }
        let Form::One(blocks) = &x.form else {
            return self.dot_rows(std::slice::from_ref(x), first, count, |r, _, scores| {
                consume(r, scores[0]);
            });
        };
        if blocks.len() != self.blocks
            || first > self.rows
            || count > self.rows - first
            || arm_reference()
        {
            return Err("invalid repacked projection");
        }
        let end = first + count;
        let path = if dotprod() {
            "dotprod_sdot_repack"
        } else {
            "scalar_repack"
        };
        for index in first / WIDE..end.div_ceil(WIDE) {
            let base = index * WIDE;
            let groups = &self.groups[index * self.blocks..][..self.blocks];
            crate::dispatch::record(crate::gguf::Kind::Q4K, path, WIDE, 1, self.stride());
            let scores = kernel_one(groups, blocks);
            for (r, score) in scores.into_iter().enumerate() {
                if base + r < first || base + r >= end {
                    continue;
                }
                if !score.is_finite() {
                    return Err("nonfinite K dot");
                }
                consume(base + r - first, score);
            }
        }
        Ok(())
    }

    /// Score rows `first..first + count` for every token group. `consume` gets
    /// the row relative to `first`, the group index and that group's scores.
    /// Without I8MM this runs the slow portable kernel.
    pub fn dot_rows(
        &self,
        tokens: &[Q4kTokens],
        first: usize,
        count: usize,
        mut consume: impl FnMut(usize, usize, &[f32]),
    ) -> Result<(), &'static str> {
        if tokens.is_empty()
            || tokens
                .iter()
                .any(|t| !matches!(t.form, Form::Batch(_)) || t.len() != self.blocks)
            || first > self.rows
            || count > self.rows - first
            || arm_reference()
        {
            return Err("invalid repacked projection");
        }
        if count == 0 {
            return Ok(());
        }
        let end = first + count;
        let path = if i8mm() {
            "i8mm_smmla_repack"
        } else {
            "scalar_repack"
        };
        // Row groups outside so one stays cached for every token group.
        for index in first / WIDE..end.div_ceil(WIDE) {
            let base = index * WIDE;
            let groups = &self.groups[index * self.blocks..][..self.blocks];
            for (g, x) in tokens.iter().enumerate() {
                crate::dispatch::record(
                    crate::gguf::Kind::Q4K,
                    path,
                    WIDE,
                    x.count,
                    self.blocks * BLOCK,
                );
                for (r, row) in kernel_wide(groups, x.batch()).iter().enumerate() {
                    if base + r < first || base + r >= end {
                        continue;
                    }
                    if !row[..x.count].iter().all(|v| v.is_finite()) {
                        return Err("nonfinite K dot");
                    }
                    consume(base + r - first, g, &row[..x.count]);
                }
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::gguf::Kind;

    fn tokens(blocks: usize) -> [PackedK; TOKENS] {
        std::array::from_fn(|t| {
            let x: Vec<_> = (0..256 * blocks)
                .map(|i| (((i * 53 + t * 71 + i / 97) % 255) as f32 - 127.) * (t + 1) as f32 / 31.)
                .collect();
            PackedK::new(&x).unwrap()
        })
    }

    // Arbitrary parameters and nibbles with finite, signed half scales.
    fn weights(rows: usize, blocks: usize) -> Vec<u8> {
        let mut data: Vec<u8> = (0..rows * blocks * BLOCK)
            .map(|i| (i as u32).wrapping_mul(2654435761).to_le_bytes()[3])
            .collect();
        for (i, b) in data.as_chunks_mut::<BLOCK>().0.iter_mut().enumerate() {
            let scale = [0x1753u16, 0x9321, 0x03ff, 0x8001, 0, 0x3c00, 0xb76a][i % 7];
            b[..2].copy_from_slice(&scale.to_le_bytes());
            b[2..4].copy_from_slice(&(scale ^ 0x0a10).to_le_bytes());
        }
        data
    }

    fn expected(x: &[PackedK], data: &[u8], stride: usize) -> Vec<Vec<u32>> {
        data.chunks_exact(stride)
            .map(|row| {
                x.iter()
                    .map(|x| x.dot_inner(Kind::Q4K, row, false).unwrap().to_bits())
                    .collect()
            })
            .collect()
    }

    #[test]
    fn repacked_layout_matches_scalar_for_odd_shapes_and_ranges() {
        for blocks in [1, 3, 7] {
            let x = tokens(blocks);
            let stride = blocks * BLOCK;
            for rows in [1, 3, 7, 8, 9, 15, 17] {
                let data = weights(rows, blocks);
                let want = expected(&x, &data, stride);
                let m = Q4kMatrix::new(&data, stride).unwrap();
                assert_eq!(
                    Q4kMatrix::required(rows, stride),
                    Some(rows.div_ceil(8) * blocks * 1216)
                );
                for n in 1..=TOKENS {
                    let a = [Q4kTokens::new(&x[..n]).unwrap()];
                    // The portable kernel, whatever this host would dispatch.
                    let got: Vec<Vec<u32>> = m
                        .groups
                        .chunks_exact(blocks)
                        .flat_map(|g| reference_wide(g, a[0].batch()))
                        .take(rows)
                        .map(|r| r[..n].iter().map(|v| v.to_bits()).collect())
                        .collect();
                    assert!(got.iter().zip(&want).all(|(g, w)| g[..] == w[..n]));
                    for first in 0..=rows {
                        for count in 0..=rows - first {
                            let mut seen = 0;
                            m.dot_rows(&a, first, count, |i, g, scores| {
                                assert_eq!((i, g), (seen, 0));
                                assert_eq!(scores.len(), n);
                                for (t, v) in scores.iter().enumerate() {
                                    assert_eq!(v.to_bits(), want[first + i][t]);
                                }
                                seen += 1;
                            })
                            .unwrap();
                            assert_eq!(seen, count);
                        }
                    }
                }
                // Several token groups, the last one short.
                let groups = [&x[..], &x[1..3]].map(|x| Q4kTokens::new(x).unwrap());
                let mut seen = 0;
                m.dot_rows(&groups, 0, rows, |i, g, scores| {
                    for (t, v) in scores.iter().enumerate() {
                        assert_eq!(v.to_bits(), want[i][t + g]);
                    }
                    seen += scores.len();
                })
                .unwrap();
                assert_eq!(seen, 6 * rows);
            }
        }
    }

    #[cfg(all(target_arch = "aarch64", target_endian = "little"))]
    #[test]
    fn smmla_8x4_matches_reference_and_existing_tiles() {
        if !i8mm() || arm_reference() {
            return;
        }
        for blocks in [1, 3, 7] {
            let x = tokens(blocks);
            let a = Q4kTokens::new(&x).unwrap();
            let stride = blocks * BLOCK;
            for fill in [None, Some(0xff)] {
                // Nine rows leave seven padded ones in the second group.
                let mut data = weights(9, blocks);
                if let Some(fill) = fill {
                    for b in data.as_chunks_mut::<BLOCK>().0 {
                        b[4..].fill(fill);
                    }
                }
                let m = Q4kMatrix::new(&data, stride).unwrap();
                for g in m.groups.chunks_exact(blocks) {
                    assert_eq!(
                        kernel_wide(g, a.batch()).map(|r| r.map(f32::to_bits)),
                        reference_wide(g, a.batch()).map(|r| r.map(f32::to_bits))
                    );
                }
                for (r, row) in data.chunks_exact(stride).enumerate() {
                    let mut want = [0.; TOKENS];
                    PackedK::dot_tokens(&x, Kind::Q4K, row, &mut want).unwrap();
                    let got = kernel_wide(&m.groups[r / 8 * blocks..][..blocks], a.batch());
                    assert_eq!(got[r % 8].map(f32::to_bits), want.map(f32::to_bits));
                }
            }
        }
    }

    #[cfg(all(target_arch = "aarch64", target_endian = "little"))]
    #[test]
    fn smmla_and_transient_packing_match_scalar() {
        if !i8mm() || arm_reference() {
            return;
        }
        for blocks in [1, 3, 7] {
            let x = tokens(blocks);
            let stride = blocks * BLOCK;
            for fill in [None, Some(0xff)] {
                let mut data = weights(9, blocks);
                if let Some(fill) = fill {
                    for b in data.as_chunks_mut::<BLOCK>().0 {
                        b[4..].fill(fill);
                    }
                }
                let want = expected(&x, &data, stride);
                let mut seen = 0;
                let used = transient(&x, &data, stride, &mut |i, scores| {
                    assert_eq!(i, seen);
                    for (t, v) in scores.iter().enumerate() {
                        assert_eq!(v.to_bits(), want[i][t]);
                    }
                    seen += 1;
                })
                .unwrap();
                assert_eq!((used, seen), (8, 8));
            }
        }
    }

    #[test]
    fn one_token_gemv_matches_reference_bits_for_odd_shapes_and_ranges() {
        for blocks in [1, 3, 7] {
            let x = tokens(blocks);
            let stride = blocks * BLOCK;
            for rows in [1, 3, 8, 9, 15, 17] {
                let data = weights(rows, blocks);
                let want: Vec<u32> = expected(&x[..1], &data, stride)
                    .into_iter()
                    .map(|r| r[0])
                    .collect();
                let m = Q4kMatrix::new(&data, stride).unwrap();
                let forms = [
                    Q4kTokens::new(&x[..1]).unwrap(),
                    Q4kTokens::single(&x[0]).unwrap(),
                ];
                assert_eq!(
                    Q4kMatrix::required(rows, stride),
                    Some(rows.div_ceil(8) * blocks * size_of::<Wide>())
                );
                for (first, one) in (0..=rows).flat_map(|f| forms.iter().map(move |o| (f, o))) {
                    for count in 0..=rows - first {
                        let mut got = Vec::new();
                        m.dot_one(one, first, count, |i, v| {
                            assert_eq!(i, got.len());
                            got.push(v.to_bits());
                        })
                        .unwrap();
                        assert_eq!(got, want[first..first + count]);
                    }
                }
                // Two tokens are a caller error for the GEMV entry point.
                let two = Q4kTokens::new(&x[..2]).unwrap();
                assert!(m.dot_one(&two, 0, rows, |_, _| panic!()).is_err());
            }
        }
    }

    #[cfg(all(target_arch = "aarch64", target_endian = "little"))]
    #[test]
    fn one_token_gemv_matches_affine_decode_bits() {
        if !i8mm() || arm_reference() {
            return;
        }
        for blocks in [1, 3, 7] {
            let x = tokens(blocks);
            let stride = blocks * BLOCK;
            for rows in [1, 9, 17] {
                let data = weights(rows, blocks);
                let m = Q4kMatrix::new(&data, stride).unwrap();
                let one = Q4kTokens::single(&x[0]).unwrap();
                let mut got = vec![0u32; rows];
                m.dot_one(&one, 0, rows, |i, v| got[i] = v.to_bits())
                    .unwrap();
                for (row, bits) in data.chunks_exact(stride).zip(got) {
                    // The single-token decode path, which reads the original layout.
                    assert_eq!(x[0].dot(Kind::Q4K, row).unwrap().to_bits(), bits);
                }
            }
        }
    }

    #[test]
    fn rejects_bad_shapes_scales_and_tokens() {
        assert_eq!(Q4kMatrix::required(usize::MAX, BLOCK), None);
        assert_eq!(Q4kMatrix::required(0, BLOCK), None);
        assert_eq!(Q4kMatrix::required(1, 143), None);
        assert!(Q4kMatrix::new(&[0; 143], BLOCK).is_err());
        let mut data = [0; BLOCK];
        data[..2].copy_from_slice(&0x7c00u16.to_le_bytes());
        assert!(Q4kMatrix::new(&data, BLOCK).is_err());
        let m = Q4kMatrix::new(&[0; BLOCK], BLOCK).unwrap();
        let x = tokens(1);
        let a = [Q4kTokens::new(&x).unwrap()];
        for (first, count) in [(1, 1), (usize::MAX, 1), (0, usize::MAX)] {
            assert!(m.dot_rows(&a, first, count, |_, _, _| panic!()).is_err());
        }
        assert!(m.dot_rows(&[], 0, 1, |_, _, _| panic!()).is_err());
        let wide = [Q4kTokens::new(&tokens(2)).unwrap()];
        assert!(m.dot_rows(&wide, 0, 1, |_, _, _| panic!()).is_err());
        assert!(Q4kTokens::new(&x[..0]).is_err());
        assert!(Q4kTokens::new(&[PackedK::new_gemm(&[1.; 256]).unwrap()]).is_err());
        let [one, ..] = x;
        let [two, ..] = tokens(2);
        assert!(Q4kTokens::new(&[one, two]).is_err());
    }

    #[test]
    fn portable_one_token_kernel_matches_wide_kernel_and_sdot_matches_it() {
        for blocks in [1, 3, 7] {
            let x = tokens(blocks);
            let wide = Q4kTokens::new(&x[..1]).unwrap();
            let one = Q4kTokens::single(&x[0]).unwrap();
            let Form::One(one_blocks) = &one.form else {
                panic!()
            };
            for fill in [None, Some(0xff), Some(0)] {
                // Nine rows leave seven padded ones in the second group.
                let mut data = weights(9, blocks);
                if let Some(fill) = fill {
                    for b in data.as_chunks_mut::<BLOCK>().0 {
                        b[4..].fill(fill);
                    }
                }
                let m = Q4kMatrix::new(&data, blocks * BLOCK).unwrap();
                for g in m.groups.chunks_exact(blocks) {
                    let want = reference_wide(g, wide.batch()).map(|r| r[0].to_bits());
                    assert_eq!(reference_one(g, one_blocks).map(f32::to_bits), want);
                    // Dispatches to SDOT on a phone, so this is the cross check.
                    assert_eq!(kernel_one(g, one_blocks).map(f32::to_bits), want);
                }
            }
        }
    }

    #[cfg(all(target_arch = "aarch64", target_endian = "little"))]
    #[test]
    fn sdot_one_token_matches_smmla_tile_and_dot() {
        if !dotprod() || !i8mm() || arm_reference() {
            return;
        }
        for blocks in [1, 3, 7] {
            let x = tokens(blocks);
            let stride = blocks * BLOCK;
            let data = weights(17, blocks);
            let m = Q4kMatrix::new(&data, stride).unwrap();
            let (wide, one) = (
                Q4kTokens::new(&x[..1]).unwrap(),
                Q4kTokens::single(&x[0]).unwrap(),
            );
            let mut got = [0u32; 17];
            m.dot_one(&one, 0, 17, |i, v| got[i] = v.to_bits()).unwrap();
            let mut tile = [0u32; 17];
            m.dot_one(&wide, 0, 17, |i, v| tile[i] = v.to_bits())
                .unwrap();
            assert_eq!(got, tile);
            for (row, bits) in data.chunks_exact(stride).zip(got) {
                assert_eq!(x[0].dot(Kind::Q4K, row).unwrap().to_bits(), bits);
            }
        }
    }
}
