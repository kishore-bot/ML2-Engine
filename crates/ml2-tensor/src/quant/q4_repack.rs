//! Q4_K rows interleaved for SMMLA kernels on four tokens.
//!
//! Opt in with `ML2_ARM_REPACK=1`. `PackedK::dot_tile` interleaves four rows
//! on the worker stack, one block at a time, so it holds no extra weight copy.
//! `Q4kMatrix` keeps eight interleaved rows resident for a caller that owns
//! verified weights. Eight blocks take 1152 bytes, as in the file, so
//! `Q4kMatrix::place` can also convert a matrix where it lies. A copy adds only
//! zero rows padding the last group. `Q4kMatrix::dot_one` is the
//! single-token GEMV over the same layout, with the bits of `PackedK::dot`.
//! Its activations are interleaved once per group of four tokens. A single
//! token takes `Q4kTokens::single` and a USDOT 8x1 kernel instead, which wastes
//! no column of the SMMLA tile.
//!
//! Integer sums are exact. The float operations per row, token and block are
//! those of `PackedK::dot`, so scores match it to the bit.
use super::fill::Fill;
use super::packed::{Block, PackedK, arm_reference};
use super::screen::dotprod;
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

/// One 256-column block of eight resident rows, in the bytes the same eight
/// blocks take in the file, so a matrix can be repacked in place.
#[repr(C)]
pub(super) struct Wide {
    /// Block scale and offset scale of each row, half precision.
    pub(super) d: [[u8; 2]; WIDE],
    pub(super) dmin: [[u8; 2]; WIDE],
    /// [group][row]: the six-bit scale. Byte `i` also holds, in its top two
    /// bits, the low bits of minimum `i` in [row][group] order.
    pub(super) scales: [[u8; WIDE]; 8],
    /// The other four bits of minimum `i`: the low nibble of byte `i`, and the
    /// high nibble of byte `i - 32` for the second half.
    pub(super) mins: [[u8; 8]; WIDE / 2],
    /// [group][eight-column chunk][row]. The low nibbles belong to rows 0..4
    /// and the high nibbles to the same columns of rows 4..8. Both halves of a
    /// byte meet the same activation, so the kernels take a whole byte and its
    /// high part instead of shifting. Two adjacent rows fill one register.
    pub(super) w: [[[[u8; 8]; WIDE / 2]; 4]; 8],
}

const WIDE_BYTES: usize = size_of::<Wide>();
const _: () = assert!(WIDE_BYTES == WIDE * BLOCK && align_of::<Wide>() == 1);

impl Wide {
    fn pack(rows: [&[u8; BLOCK]; WIDE]) -> Self {
        let mut out = Self {
            d: rows.map(|b| [b[0], b[1]]),
            dmin: rows.map(|b| [b[2], b[3]]),
            scales: [[0; WIDE]; 8],
            mins: [[0; 8]; WIDE / 2],
            w: [[[[0; 8]; WIDE / 2]; 4]; 8],
        };
        for (r, b) in rows.into_iter().enumerate() {
            for g in 0..8 {
                let (scale, min) = super::scale_min(&b[4..16], g);
                let at = WIDE * r + g;
                out.scales[g][r] |= scale;
                out.scales.as_flattened_mut()[at] |= min << 6;
                out.mins.as_flattened_mut()[at % 32] |= min >> 2 << (4 * (at / 32));
            }
        }
        const LOW: u64 = 0x0f0f_0f0f_0f0f_0f0f;
        for r in 0..WIDE / 2 {
            let [a, b] = [rows[r], rows[r + WIDE / 2]].map(|b| b[16..].as_chunks::<8>().0);
            for (i, (a, b)) in a.iter().zip(b).enumerate() {
                let (a, b) = (u64::from_le_bytes(*a), u64::from_le_bytes(*b));
                let (plane, chunk) = (i / 4, i % 4);
                out.w[2 * plane][chunk][r] = (a & LOW | (b & LOW) << 4).to_le_bytes();
                out.w[2 * plane + 1][chunk][r] = (a >> 4 & LOW | b & !LOW).to_le_bytes();
            }
        }
        out
    }

    fn checked(rows: [&[u8; BLOCK]; WIDE]) -> Result<Self, String> {
        let group = Self::pack(rows);
        if group.is_finite() {
            Ok(group)
        } else {
            Err("nonfinite Q4_K scale".into())
        }
    }

    fn is_finite(&self) -> bool {
        let mut all = self.d.iter().chain(&self.dmin);
        all.all(|&v| decode_half(v).is_finite())
    }

    /// The scale and minimum of group `g` of `row`.
    fn scale_min(&self, g: usize, row: usize) -> (i32, i32) {
        let at = WIDE * row + g;
        let high = self.mins.as_flattened()[at % 32] >> (4 * (at / 32)) & 15;
        let min = self.scales.as_flattened()[at] >> 6 | high << 2;
        (i32::from(self.scales[g][row] & 63), i32::from(min))
    }

    fn slice(data: &[u8]) -> &[Self] {
        // SAFETY: the struct consists of byte arrays, so it has no padding, any
        // content is valid and no alignment is needed.
        unsafe { std::slice::from_raw_parts(data.as_ptr().cast(), data.len() / WIDE_BYTES) }
    }

    fn bytes(groups: &[Self]) -> &[u8] {
        // SAFETY: as in `slice`.
        unsafe { std::slice::from_raw_parts(groups.as_ptr().cast(), size_of_val(groups)) }
    }
}

/// One activation block of four tokens.
#[repr(C)]
pub(super) struct TokenBlock {
    /// [group][eight-column chunk][token pair]: eight values of the first
    /// token, then eight of the second.
    pub(super) values: [[[[i8; 16]; 2]; 4]; 8],
    /// [token pair]: the group sums of the first token, then of the second,
    /// as `low + 128 * high`.
    pub(super) low: [[i8; 16]; 2],
    pub(super) high: [[i8; 16]; 2],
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
    /// The group sums as `low + 128 * high`.
    pub(super) low: [i8; 8],
    pub(super) high: [i8; 8],
    pub(super) scale: f32,
}

/// Two signed bytes of a sum of 32 int8 values, at most 4096 in magnitude:
/// `low` in 0..128, and `high`, worth 128 each.
fn split(sum: i32) -> (i8, i8) {
    ((sum & 127) as i8, (sum >> 7) as i8)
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
                let parts = a.map(|a| a.sums.map(split));
                let pairs = |of: fn((i8, i8)) -> i8| {
                    std::array::from_fn(|pair| {
                        std::array::from_fn(|j| of(parts[2 * pair + j / 8][j % 8]))
                    })
                };
                TokenBlock {
                    values: std::array::from_fn(|g| {
                        std::array::from_fn(|chunk| {
                            std::array::from_fn(|pair| {
                                let at = 32 * g + 8 * chunk;
                                let mut both = [0; 16];
                                both[..8].copy_from_slice(&a[2 * pair].values[at..][..8]);
                                both[8..].copy_from_slice(&a[2 * pair + 1].values[at..][..8]);
                                both
                            })
                        })
                    }),
                    low: pairs(|p| p.0),
                    high: pairs(|p| p.1),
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
    /// 276 bytes per block instead of the 1104 of the four-token layout.
    pub fn single(token: &PackedK) -> Result<Self, &'static str> {
        if token.is_gemm() {
            return Err("invalid repacked activation");
        }
        let blocks = token
            .blocks()
            .iter()
            .map(|a| OneBlock {
                values: a.values,
                low: a.sums.map(|s| split(s).0),
                high: a.sums.map(|s| split(s).1),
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

/// The four-bit weight of `row` at column `j` of group `g`.
fn weight(w: &Wide, r: usize, g: usize, j: usize) -> i32 {
    let byte = w.w[g][j / 8][r % (WIDE / 2)][j % 8];
    i32::from(if r < WIDE / 2 { byte & 15 } else { byte >> 4 })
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
                    sum += weight(group, r, g, j) * i32::from(a.values[32 * g + j]);
                }
                let (scale, offset) = group.scale_min(g, r);
                total += scale * sum;
                min += offset * (i32::from(a.low[g]) + 128 * i32::from(a.high[g]));
            }
            let [d, dmin] = [group.d[r], group.dmin[r]].map(decode_half);
            offset[r] = (dmin * a.scale).mul_add(min as f32, offset[r]);
            acc[r] = (d * a.scale).mul_add(total as f32, acc[r]);
        }
    }
    std::array::from_fn(|r| acc[r] - offset[r])
}

fn kernel_one(groups: &[Wide], x: &[OneBlock]) -> [f32; WIDE] {
    #[cfg(all(target_arch = "aarch64", target_endian = "little"))]
    if i8mm() {
        // SAFETY: NEON and I8MM were detected. All loads cover whole arrays.
        return unsafe { super::arm::repack::q4_8x1(groups, x) };
    }
    #[cfg(all(target_arch = "aarch64", target_endian = "little"))]
    if dotprod() {
        // SAFETY: NEON and DOTPROD were detected. All loads cover whole arrays.
        return unsafe { super::arm::sdot::q4_8x1(groups, x) };
    }
    reference_one(groups, x)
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
                        let value = a.values[g][j / 8][t / 2][8 * (t % 2) + j % 8];
                        sum += weight(group, r, g, j) * i32::from(value);
                    }
                    let (scale, offset) = group.scale_min(g, r);
                    total += scale * sum;
                    let at = 8 * (t % 2) + g;
                    let part = i32::from(a.low[t / 2][at]) + 128 * i32::from(a.high[t / 2][at]);
                    min += offset * part;
                }
                let [d, dmin] = [group.d[r], group.dmin[r]].map(decode_half);
                offset[r][t] = (dmin * a.scale[t]).mul_add(min as f32, offset[r][t]);
                acc[r][t] = (d * a.scale[t]).mul_add(total as f32, acc[r][t]);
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
    #[cfg(all(target_arch = "aarch64", target_endian = "little"))]
    if dotprod() {
        // SAFETY: NEON and DOTPROD were detected. All loads cover whole arrays.
        return unsafe { super::arm::sdot::q4_8x4(groups, x) };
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

/// Whether this CPU has kernels for the resident eight-row layouts, with I8MM or
/// with SDOT alone. Others would run the slow portable ones.
fn fast() -> bool {
    i8mm() || dotprod()
}

/// Whether this CPU runs the kernels of the resident eight-row layouts, and
/// nothing asked for another route. `ML2_ARM_REPACK=0` turns them off.
pub fn repack_by_default() -> bool {
    cfg!(target_os = "android")
        && std::env::var_os("ML2_ARM_REPACK").is_none()
        && fast()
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

    pub fn new(data: &[u8], stride: usize) -> Result<Self, String> {
        Self::new_with(data, stride, &mut super::fill::Serial)
    }

    /// `new` with the packing spread by `fill`. The bytes do not depend on it.
    pub fn new_with(data: &[u8], stride: usize, fill: &mut impl Fill) -> Result<Self, String> {
        if stride == 0 || !data.len().is_multiple_of(stride) {
            return Err("invalid Q4_K matrix length".into());
        }
        let rows = data.len() / stride;
        let bytes = Self::required(rows, stride).ok_or("invalid Q4_K matrix dimensions")?;
        let blocks = stride / BLOCK;
        let pack = |first: usize, i: usize| {
            Wide::checked(std::array::from_fn(|r| {
                if first + r < rows {
                    data[(first + r) * stride + i * BLOCK..]
                        .first_chunk()
                        .unwrap()
                } else {
                    &[0u8; BLOCK]
                }
            }))
        };
        let groups = super::fill::collect(bytes / size_of::<Wide>(), blocks, fill, |at| {
            pack(at / blocks * WIDE, at % blocks)
        })?;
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
        out.write_all(Wide::bytes(&self.groups))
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
            // SAFETY: the struct is plain bytes of this size, see `slice`.
            let group = unsafe { std::mem::transmute::<[u8; WIDE_BYTES], Wide>(buf) };
            if !group.is_finite() {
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

    pub fn view(&self) -> Q4kRef<'_> {
        Q4kRef {
            groups: &self.groups,
            rows: self.rows,
            blocks: self.blocks,
        }
    }

    /// Repack `data`, whole rows of `stride` bytes, without a copy. The number
    /// of rows must be a multiple of `ROWS`. After an error the content is lost.
    pub fn place(data: &mut [u8], stride: usize, fill: &mut impl Fill) -> Result<(), String> {
        super::fill::place::<BLOCK, WIDE_BYTES, _>(data, stride, fill, Wide::checked)
    }
}

#[cfg(test)]
impl Q4kMatrix {
    fn dot_one(
        &self,
        x: &Q4kTokens,
        first: usize,
        count: usize,
        consume: impl FnMut(usize, f32),
    ) -> Result<(), &'static str> {
        self.view().dot_one(x, first, count, consume)
    }

    fn dot_rows(
        &self,
        tokens: &[Q4kTokens],
        first: usize,
        count: usize,
        consume: impl FnMut(usize, usize, &[f32]),
    ) -> Result<(), &'static str> {
        self.view().dot_rows(tokens, first, count, consume)
    }
}

/// Eight-row groups of a Q4_K matrix, in a `Q4kMatrix` or repacked in place.
#[derive(Clone, Copy)]
pub struct Q4kRef<'a> {
    groups: &'a [Wide],
    rows: usize,
    blocks: usize,
}

impl<'a> Q4kRef<'a> {
    /// The bytes `Q4kMatrix::place` left behind.
    pub fn placed(data: &'a [u8], stride: usize) -> Option<Self> {
        let whole = stride != 0 && stride.is_multiple_of(BLOCK) && !data.is_empty();
        (whole && data.len().is_multiple_of(WIDE * stride)).then(|| Self {
            groups: Wide::slice(data),
            rows: data.len() / stride,
            blocks: stride / BLOCK,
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
        let path = if i8mm() {
            "i8mm_usdot_repack"
        } else if dotprod() {
            "dotprod_sdot_repack"
        } else {
            "scalar_repack"
        };
        for index in first / WIDE..end.div_ceil(WIDE) {
            let base = index * WIDE;
            let groups = &self.groups[index * self.blocks..][..self.blocks];
            crate::dispatch::record(crate::gguf::Kind::Q4K, path, WIDE, 1, self.blocks * BLOCK);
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
        } else if dotprod() {
            "dotprod_sdot_repack"
        } else {
            "scalar_repack"
        };
        #[cfg(all(target_arch = "aarch64", target_endian = "little"))]
        let mut shared = (tokens.len() >= super::arm::shared::GROUPS && i8mm())
            .then(|| super::arm::shared::Shared::<super::arm::shared::Split4>::new(tokens.len()));
        // Row groups outside so one stays cached for every token group.
        for index in first / WIDE..end.div_ceil(WIDE) {
            let base = index * WIDE;
            let groups = &self.groups[index * self.blocks..][..self.blocks];
            for x in tokens {
                crate::dispatch::record(
                    crate::gguf::Kind::Q4K,
                    path,
                    WIDE,
                    x.count,
                    self.blocks * BLOCK,
                );
            }
            let mut emit = |g: usize, count: usize, rows: &[[f32; TOKENS]; WIDE]| {
                for (r, row) in rows.iter().enumerate() {
                    if base + r < first || base + r >= end {
                        continue;
                    }
                    let row = &row[..count];
                    if !row.iter().all(|v| v.is_finite()) {
                        return Err("nonfinite K dot");
                    }
                    consume(base + r - first, g, row);
                }
                Ok(())
            };
            #[cfg(all(target_arch = "aarch64", target_endian = "little"))]
            if let Some(shared) = &mut shared {
                // SAFETY: `shared` exists only when NEON and I8MM were detected.
                unsafe {
                    shared.score(groups, tokens, Q4kTokens::batch, |g, rows| {
                        emit(g, tokens[g].count, rows)
                    })
                }?;
                continue;
            }
            for (g, x) in tokens.iter().enumerate() {
                emit(g, x.count, &kernel_wide(groups, x.batch()))?;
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
        // The reference mode rejects repacked kernels by design.
        if arm_reference() {
            return;
        }
        for blocks in [1, 3, 7] {
            let x = tokens(blocks);
            let stride = blocks * BLOCK;
            for rows in [1, 3, 7, 8, 9, 15, 17] {
                let data = weights(rows, blocks);
                let want = expected(&x, &data, stride);
                let m = Q4kMatrix::new(&data, stride).unwrap();
                assert_eq!(
                    Q4kMatrix::required(rows, stride),
                    Some(rows.div_ceil(8) * blocks * 1152)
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

    // Enough token groups for the shared split, over whole and partial strips.
    #[test]
    fn many_token_groups_match_scalar_to_the_bit() {
        // The reference mode rejects repacked kernels by design.
        if arm_reference() {
            return;
        }
        for blocks in [1, 4, 6, 9] {
            let x = tokens(blocks);
            let stride = blocks * BLOCK;
            let data = weights(11, blocks);
            let want = expected(&x, &data, stride);
            let m = Q4kMatrix::new(&data, stride).unwrap();
            // (first token, count) of each group.
            let spans = [(0, 4), (1, 3), (0, 1), (2, 2), (0, 4), (3, 1)];
            for n in 1..=spans.len() {
                let groups: Vec<_> = spans[..n]
                    .iter()
                    .map(|&(s, c)| Q4kTokens::new(&x[s..s + c]).unwrap())
                    .collect();
                for (first, count) in [(0, 11), (3, 6), (8, 3)] {
                    let mut seen = vec![0; n];
                    m.dot_rows(&groups, first, count, |i, g, scores| {
                        let (s, c) = spans[g];
                        assert_eq!(scores.len(), c);
                        for (t, v) in scores.iter().enumerate() {
                            assert_eq!(v.to_bits(), want[first + i][s + t]);
                        }
                        seen[g] += 1;
                    })
                    .unwrap();
                    assert!(seen.iter().all(|&k| k == count));
                }
            }
        }
    }

    #[test]
    fn placed_rows_equal_a_copy_and_odd_shapes_are_refused() {
        for (rows, blocks) in [(8, 1), (24, 3), (512, 2)] {
            let stride = blocks * BLOCK;
            let mut data = weights(rows, blocks);
            let copy = Q4kMatrix::new(&data, stride).unwrap();
            let mut written = Vec::new();
            copy.write_repacked(&mut written).unwrap();
            let back = Q4kMatrix::read_repacked(&mut &written[..], rows, stride).unwrap();
            Q4kMatrix::place(&mut data, stride, &mut super::super::fill::Serial).unwrap();
            let placed = Q4kRef::placed(&data, stride).unwrap();
            assert_eq!((placed.rows, placed.blocks), (rows, blocks));
            assert!(data == written && Wide::bytes(&back.groups) == written);
        }
        let mut data = weights(9, 1);
        let mut fill = super::super::fill::Serial;
        assert!(Q4kMatrix::place(&mut data, BLOCK, &mut fill).is_err());
        assert!(Q4kMatrix::place(&mut data, 0, &mut fill).is_err());
        assert!(Q4kMatrix::place(&mut data, 100, &mut fill).is_err());
        assert!(Q4kRef::placed(&data, BLOCK).is_none());
        assert!(Q4kRef::placed(&[], BLOCK).is_none());
        data[1] = 0x7c;
        assert!(Q4kMatrix::place(&mut data[..8 * BLOCK], BLOCK, &mut fill).is_err());
    }

    /// Every scale and minimum survives the split into six, two and four bits.
    #[test]
    fn scales_and_minimums_are_kept() {
        let data = weights(8, 1);
        let rows: [&[u8; BLOCK]; WIDE] = std::array::from_fn(|r| &data.as_chunks().0[r]);
        let group = Wide::pack(rows);
        for (r, b) in rows.iter().enumerate() {
            for g in 0..8 {
                let (scale, min) = super::super::scale_min(&b[4..16], g);
                let want = (i32::from(scale), i32::from(min));
                assert_eq!(group.scale_min(g, r), want);
            }
        }
    }

    #[cfg(all(target_arch = "aarch64", target_endian = "little"))]
    #[test]
    fn smmla_8x4_matches_reference_and_existing_tiles() {
        if !fast() || arm_reference() {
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
        // The reference mode rejects repacked kernels by design.
        if arm_reference() {
            return;
        }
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
        if !fast() || arm_reference() {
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
                    // Dispatches to USDOT on a phone, so this is the cross check.
                    assert_eq!(kernel_one(g, one_blocks).map(f32::to_bits), want);
                }
            }
        }
    }

    #[cfg(all(target_arch = "aarch64", target_endian = "little"))]
    #[test]
    fn usdot_one_token_matches_smmla_tile_and_dot() {
        if !fast() || arm_reference() {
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
