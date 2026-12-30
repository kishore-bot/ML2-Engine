//! Q6_K rows interleaved eight at a time for USMMLA and USDOT kernels.
//!
//! Opt in with `ML2_ARM_REPACK=1`, the switch of the Q4_K copies in
//! `q4_repack`, which shares its budget and `ML2_REPACK_ONCE`. A `Wide6` is
//! one 256-column block of eight rows: sixteen int8 sub-block scales and a
//! half precision block scale per row, the 128 low and 64 high bytes of each
//! GGUF block split into eight-column chunks and interleaved by row. Every
//! matrix row pair then fills one 16-byte register per chunk. Eight blocks
//! take 1680 bytes, as in the file, so `Q6kMatrix::place` can also convert a
//! matrix where it lies. A copy adds only zero rows padding the last group.
//!
//! Integer sums are exact and the float steps are those of `PackedK::dot`
//! (see `fuse_q6`), so scores match it to the bit. On ARM64 that is one
//! rounding step per block, which lets USMMLA merge columns.
use super::fill::Fill;
use super::packed::{Block, PackedK, arm_reference, finish, fuse_q6};
use super::screen::dotprod;
use crate::cpu::decode_half;

const WIDE: usize = 8;
const TOKENS: usize = 4;
const BLOCK: usize = 210;

/// One 256-column block of eight resident rows.
#[repr(C)]
pub(super) struct Wide6 {
    /// Block scale of each row, half precision.
    pub(super) d: [[u8; 2]; WIDE],
    /// [sub-block][row]: signed int8 scales.
    pub(super) scales: [[i8; WIDE]; 16],
    /// [128-column tile][eight-column chunk][low-nibble file][row]: the
    /// 32-byte file of the GGUF block holds columns of groups 0 and 2, the
    /// next one groups 1 and 3, as in the GGUF block. Two adjacent rows fill
    /// one register.
    pub(super) ql: [[[[[u8; 8]; WIDE]; 2]; 4]; 2],
    /// [128-column tile][eight-column chunk][row]: two bits of each group.
    pub(super) qh: [[[[u8; 8]; WIDE]; 4]; 2],
}

const WIDE_BYTES: usize = size_of::<Wide6>();
const _: () = assert!(WIDE_BYTES == WIDE * BLOCK && align_of::<Wide6>() == 1);

impl Wide6 {
    fn pack(rows: [&[u8; BLOCK]; WIDE]) -> Self {
        let mut out = Self {
            d: rows.map(|b| [b[208], b[209]]),
            scales: [[0; WIDE]; 16],
            ql: [[[[[0; 8]; WIDE]; 2]; 4]; 2],
            qh: [[[[0; 8]; WIDE]; 4]; 2],
        };
        for (r, b) in rows.into_iter().enumerate() {
            for s in 0..16 {
                out.scales[s][r] = b[192 + s] as i8;
            }
            for tile in 0..2 {
                for chunk in 0..4 {
                    for which in 0..2 {
                        out.ql[tile][chunk][which][r]
                            .copy_from_slice(&b[tile * 64 + 32 * which + 8 * chunk..][..8]);
                    }
                    out.qh[tile][chunk][r].copy_from_slice(&b[128 + tile * 32 + 8 * chunk..][..8]);
                }
            }
        }
        out
    }

    fn checked(rows: [&[u8; BLOCK]; WIDE]) -> Result<Self, String> {
        let group = Self::pack(rows);
        if group.d.iter().all(|&v| decode_half(v).is_finite()) {
            Ok(group)
        } else {
            Err("nonfinite Q6_K scale".into())
        }
    }

    fn slice(data: &[u8]) -> &[Self] {
        // SAFETY: the struct consists of byte arrays, so it has no padding, any
        // content is valid and no alignment is needed.
        unsafe { std::slice::from_raw_parts(data.as_ptr().cast(), data.len() / WIDE_BYTES) }
    }

    #[cfg(test)]
    fn bytes(groups: &[Self]) -> &[u8] {
        // SAFETY: as in `slice`.
        unsafe { std::slice::from_raw_parts(groups.as_ptr().cast(), size_of_val(groups)) }
    }
}

/// What a sub-block adds to a sum of `4 * weight * activation` to center the
/// weights at zero.
fn bias(half: i16) -> i32 {
    -128 * i32::from(half)
}

/// One activation block of up to four tokens for the SMMLA kernel.
#[repr(C)]
pub(super) struct BatchBlock {
    /// [eight-column chunk][token pair]: eight values of the first token,
    /// then eight of the second.
    pub(super) act: [[[i8; 16]; 2]; 32],
    /// [sub-block][token pair]: the `bias` of both tokens, twice, in the lanes
    /// of a USMMLA result.
    pub(super) bias: [[[i32; 4]; 2]; 16],
    pub(super) scale: [f32; TOKENS],
}

/// One activation block of a single token for the SDOT kernel.
#[repr(C)]
pub(super) struct OneBlock {
    /// [eight-column chunk]: the eight values twice.
    pub(super) act: [[i8; 16]; 32],
    /// [sub-block]: the `bias` in the first of the two lanes of each row.
    pub(super) bias: [[i32; 4]; 16],
    pub(super) scale: f32,
}

enum Form {
    Batch(Vec<BatchBlock>),
    One(Vec<OneBlock>),
}

/// Activations made once and shared between all rows and threads.
/// `new` takes one to four tokens for `Q6kMatrix::dot_rows`, `single` one
/// token for `Q6kMatrix::dot_one`.
pub struct Q6kTokens {
    form: Form,
    count: usize,
}

impl Q6kTokens {
    fn check(tokens: &[PackedK]) -> Result<(), &'static str> {
        if tokens.is_empty()
            || tokens
                .iter()
                .any(|t| t.is_gemm() || t.blocks().len() != tokens[0].blocks().len())
        {
            return Err("invalid repacked activation");
        }
        Ok(())
    }

    /// Takes one to four tokens made with `PackedK::new`. Short groups repeat
    /// the last token, whose copies are not reported.
    pub fn new(tokens: &[PackedK]) -> Result<Self, &'static str> {
        let count = tokens.len();
        if count > TOKENS {
            return Err("invalid repacked activation");
        }
        Self::check(tokens)?;
        let x: [&[Block]; TOKENS] = std::array::from_fn(|t| tokens[t.min(count - 1)].blocks());
        let blocks = (0..x[0].len())
            .map(|i| {
                let a = x.map(|x| &x[i]);
                BatchBlock {
                    act: std::array::from_fn(|chunk| {
                        std::array::from_fn(|pair| {
                            let mut both = [0; 16];
                            both[..8].copy_from_slice(&a[2 * pair].values[8 * chunk..][..8]);
                            both[8..].copy_from_slice(&a[2 * pair + 1].values[8 * chunk..][..8]);
                            both
                        })
                    }),
                    bias: std::array::from_fn(|s| {
                        std::array::from_fn(|pair| {
                            std::array::from_fn(|j| bias(a[2 * pair + j % 2].halves[s]))
                        })
                    }),
                    scale: a.map(|a| a.scale),
                }
            })
            .collect();
        Ok(Self {
            form: Form::Batch(blocks),
            count,
        })
    }

    /// One token made with `PackedK::new`, for `Q6kMatrix::dot_one`.
    pub fn single(token: &PackedK) -> Result<Self, &'static str> {
        Self::check(std::slice::from_ref(token))?;
        let blocks = token
            .blocks()
            .iter()
            .map(|a| OneBlock {
                act: std::array::from_fn(|chunk| {
                    std::array::from_fn(|j| a.values[8 * chunk + j % 8])
                }),
                bias: a.halves.map(|h| [bias(h), 0, bias(h), 0]),
                scale: a.scale,
            })
            .collect();
        Ok(Self {
            form: Form::One(blocks),
            count: 1,
        })
    }

    fn blocks(&self) -> usize {
        match &self.form {
            Form::Batch(b) => b.len(),
            Form::One(b) => b.len(),
        }
    }
}

/// The six-bit weight of `row` at `col` of a block, from the interleaved copy.
fn weight(w: &Wide6, r: usize, col: usize) -> i32 {
    let (group, pos) = (col / 32, col % 32);
    let (tile, g) = (group / 4, group % 4);
    let (chunk, j) = (pos / 8, pos % 8);
    let low = (w.ql[tile][chunk][g % 2][r][j] >> (4 * (g / 2))) & 15;
    let high = (w.qh[tile][chunk][r][j] >> (2 * g)) & 3;
    i32::from(low | high << 4)
}

/// The eight integer lanes of one row and token over a block. Each product
/// goes to lane `4 * (sub-block % 2) + column / 4`, the centering of
/// sub-block `s` to lane `s / 2`, as in the scalar `PackedK` kernel.
fn lane_sums(
    w: &Wide6,
    r: usize,
    x: impl Fn(usize) -> i32,
    bias: impl Fn(usize) -> i32,
) -> [i32; 8] {
    let mut sums = [0i32; 8];
    for s in 0..16 {
        let scale = i32::from(w.scales[s][r]);
        for j in 0..16 {
            let col = 16 * s + j;
            sums[4 * (s % 2) + j / 4] += scale * weight(w, r, col) * x(col);
        }
        sums[s / 2] += scale * bias(s) / 4;
    }
    sums
}

/// Portable form of the 8x4 kernel over the same two layouts.
fn reference_batch(groups: &[Wide6], x: &[BatchBlock]) -> [[f32; TOKENS]; WIDE] {
    let mut acc = [[[0f32; 8]; TOKENS]; WIDE];
    for (w, a) in groups.iter().zip(x) {
        for r in 0..WIDE {
            for t in 0..TOKENS {
                let value = |col: usize| i32::from(a.act[col / 8][t / 2][8 * (t % 2) + col % 8]);
                let lanes = lane_sums(w, r, value, |s| a.bias[s][t / 2][t % 2]);
                fuse_q6(&mut acc[r][t], lanes, decode_half(w.d[r]) * a.scale[t]);
            }
        }
    }
    acc.map(|row| row.map(|lanes| finish(lanes, 0.)))
}

/// Portable form of the single-token kernel.
fn reference_one(groups: &[Wide6], x: &[OneBlock]) -> [f32; WIDE] {
    let mut acc = [[0f32; 8]; WIDE];
    for (w, a) in groups.iter().zip(x) {
        for r in 0..WIDE {
            let value = |col: usize| i32::from(a.act[col / 8][col % 8]);
            let lanes = lane_sums(w, r, value, |s| a.bias[s][0]);
            fuse_q6(&mut acc[r], lanes, decode_half(w.d[r]) * a.scale);
        }
    }
    acc.map(|lanes| finish(lanes, 0.))
}

/// The batch kernel for `N` token groups, [group][row][token].
fn kernel_batch<const N: usize>(
    groups: &[Wide6],
    x: [&[BatchBlock]; N],
) -> [[[f32; TOKENS]; WIDE]; N] {
    #[cfg(all(target_arch = "aarch64", target_endian = "little"))]
    if i8mm() {
        // SAFETY: NEON and I8MM were detected. All loads cover whole arrays.
        return unsafe { super::arm::q6_repack::q6_8xn(groups, x) };
    }
    #[cfg(all(target_arch = "aarch64", target_endian = "little"))]
    if dotprod() {
        // SAFETY: NEON and DOTPROD were detected. All loads cover whole arrays.
        return unsafe { x.map(|x| super::arm::sdot::q6_8x4(groups, x)) };
    }
    x.map(|x| reference_batch(groups, x))
}

/// The blocks of a token group made for the batch kernel.
fn batch_blocks(x: &Q6kTokens) -> &[BatchBlock] {
    let Form::Batch(blocks) = &x.form else {
        unreachable!()
    };
    blocks
}

fn kernel_one(groups: &[Wide6], x: &[OneBlock]) -> [f32; WIDE] {
    #[cfg(all(target_arch = "aarch64", target_endian = "little"))]
    if i8mm() {
        // SAFETY: NEON and I8MM were detected. All loads cover whole arrays.
        return unsafe { super::arm::q6_repack::q6_8x1(groups, x) };
    }
    #[cfg(all(target_arch = "aarch64", target_endian = "little"))]
    if dotprod() {
        // SAFETY: NEON and DOTPROD were detected. All loads cover whole arrays.
        return unsafe { super::arm::sdot::q6_8x1(groups, x) };
    }
    reference_one(groups, x)
}

fn i8mm() -> bool {
    cfg!(all(target_arch = "aarch64", target_endian = "little"))
        && crate::arm_isa::capabilities().neon
        && crate::arm_isa::capabilities().i8mm
}

/// A resident interleaved copy of one Q6_K matrix.
pub struct Q6kMatrix {
    groups: Vec<Wide6>,
    rows: usize,
    blocks: usize,
}

impl Q6kMatrix {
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
            .checked_mul(size_of::<Wide6>())?;
        (bytes <= isize::MAX as usize).then_some(bytes)
    }

    pub fn new(data: &[u8], stride: usize) -> Result<Self, String> {
        Self::new_with(data, stride, &mut super::fill::Serial)
    }

    /// `new` with the packing spread by `fill`. The bytes do not depend on it.
    pub fn new_with(data: &[u8], stride: usize, fill: &mut impl Fill) -> Result<Self, String> {
        if stride == 0 || !data.len().is_multiple_of(stride) {
            return Err("invalid Q6_K matrix length".into());
        }
        let rows = data.len() / stride;
        let bytes = Self::required(rows, stride).ok_or("invalid Q6_K matrix dimensions")?;
        let blocks = stride / BLOCK;
        let pack = |first: usize, i: usize| {
            Wide6::checked(std::array::from_fn(|r| {
                if first + r < rows {
                    data[(first + r) * stride + i * BLOCK..]
                        .first_chunk()
                        .unwrap()
                } else {
                    &[0u8; BLOCK]
                }
            }))
        };
        let groups = super::fill::collect(bytes / size_of::<Wide6>(), blocks, fill, |at| {
            pack(at / blocks * WIDE, at % blocks)
        })?;
        Ok(Self {
            groups,
            rows,
            blocks,
        })
    }

    pub fn view(&self) -> Q6kRef<'_> {
        Q6kRef {
            groups: &self.groups,
            rows: self.rows,
            blocks: self.blocks,
        }
    }

    /// Repack `data`, whole rows of `stride` bytes, without a copy. The number
    /// of rows must be a multiple of `ROWS`. After an error the content is lost.
    pub fn place(data: &mut [u8], stride: usize, fill: &mut impl Fill) -> Result<(), String> {
        super::fill::place::<BLOCK, WIDE_BYTES, _>(data, stride, fill, Wide6::checked)
    }
}

#[cfg(test)]
impl Q6kMatrix {
    fn dot_one(
        &self,
        x: &Q6kTokens,
        first: usize,
        count: usize,
        consume: impl FnMut(usize, f32),
    ) -> Result<(), &'static str> {
        self.view().dot_one(x, first, count, consume)
    }

    fn dot_rows(
        &self,
        tokens: &[Q6kTokens],
        first: usize,
        count: usize,
        consume: impl FnMut(usize, usize, &[f32]),
    ) -> Result<(), &'static str> {
        self.view().dot_rows(tokens, first, count, consume)
    }
}

/// Eight-row groups of a Q6_K matrix, in a `Q6kMatrix` or repacked in place.
#[derive(Clone, Copy)]
pub struct Q6kRef<'a> {
    groups: &'a [Wide6],
    rows: usize,
    blocks: usize,
}

impl<'a> Q6kRef<'a> {
    /// The bytes `Q6kMatrix::place` left behind.
    pub fn placed(data: &'a [u8], stride: usize) -> Option<Self> {
        let whole = stride != 0 && stride.is_multiple_of(BLOCK) && !data.is_empty();
        (whole && data.len().is_multiple_of(WIDE * stride)).then(|| Self {
            groups: Wide6::slice(data),
            rows: data.len() / stride,
            blocks: stride / BLOCK,
        })
    }

    /// Single-token GEMV over rows `first..first + count`. `x` was made with
    /// `Q6kTokens::single`; `consume` gets the row relative to `first` and
    /// its score, with the bits of `PackedK::dot`.
    pub fn dot_one(
        &self,
        x: &Q6kTokens,
        first: usize,
        count: usize,
        mut consume: impl FnMut(usize, f32),
    ) -> Result<(), &'static str> {
        let Form::One(x) = &x.form else {
            return Err("single-token repacked projection needs one token");
        };
        if x.len() != self.blocks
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
            "i8mm_usdot_repack_q6"
        } else if dotprod() {
            "dotprod_sdot_repack_q6"
        } else {
            "scalar_repack_q6"
        };
        for index in first / WIDE..end.div_ceil(WIDE) {
            let base = index * WIDE;
            crate::dispatch::record(crate::gguf::Kind::Q6K, path, WIDE, 1, self.blocks * BLOCK);
            let groups = &self.groups[index * self.blocks..][..self.blocks];
            for (r, score) in kernel_one(groups, x).into_iter().enumerate() {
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

    /// Score rows `first..first + count` for every token group made with
    /// `Q6kTokens::new`. `consume` gets the row relative to `first`, the group
    /// index and that group's scores. Without I8MM this runs the slow
    /// portable kernel.
    pub fn dot_rows(
        &self,
        tokens: &[Q6kTokens],
        first: usize,
        count: usize,
        mut consume: impl FnMut(usize, usize, &[f32]),
    ) -> Result<(), &'static str> {
        if tokens.is_empty()
            || tokens
                .iter()
                .any(|t| t.blocks() != self.blocks || !matches!(t.form, Form::Batch(_)))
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
            "i8mm_smmla_repack_q6"
        } else if dotprod() {
            "dotprod_sdot_repack_q6"
        } else {
            "scalar_repack_q6"
        };
        #[cfg(all(target_arch = "aarch64", target_endian = "little"))]
        let mut shared = (tokens.len() >= super::arm::shared::GROUPS && i8mm())
            .then(|| super::arm::shared::Shared::<super::arm::shared::Split6>::new(tokens.len()));
        // Row groups outside so one stays cached for every token group.
        for index in first / WIDE..end.div_ceil(WIDE) {
            let base = index * WIDE;
            let groups = &self.groups[index * self.blocks..][..self.blocks];
            let mut emit = |g: usize, count: usize, rows: &[[f32; TOKENS]; WIDE]| {
                for (r, row) in rows.iter().enumerate() {
                    if base + r < first || base + r >= end {
                        continue;
                    }
                    if !row[..count].iter().all(|v| v.is_finite()) {
                        return Err("nonfinite K dot");
                    }
                    consume(base + r - first, g, &row[..count]);
                }
                Ok(())
            };
            for x in tokens {
                crate::dispatch::record(
                    crate::gguf::Kind::Q6K,
                    path,
                    WIDE,
                    x.count,
                    self.blocks * BLOCK,
                );
            }
            #[cfg(all(target_arch = "aarch64", target_endian = "little"))]
            if let Some(shared) = &mut shared {
                // SAFETY: `shared` exists only when NEON and I8MM were detected.
                unsafe {
                    shared.score(groups, tokens, batch_blocks, |g, rows| {
                        emit(g, tokens[g].count, rows)
                    })
                }?;
                continue;
            }
            // Token groups two at a time, a last odd one alone.
            for (p, pair) in tokens.chunks(2).enumerate() {
                match pair {
                    [a, b] => {
                        let out = kernel_batch(groups, [batch_blocks(a), batch_blocks(b)]);
                        for (i, rows) in out.iter().enumerate() {
                            emit(2 * p + i, pair[i].count, rows)?;
                        }
                    }
                    [a] => {
                        let out = kernel_batch(groups, [batch_blocks(a)]);
                        emit(2 * p, a.count, &out[0])?;
                    }
                    _ => unreachable!(),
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

    // Every activation at plus or minus 127, the signed extreme of Q8.
    fn extreme_tokens(blocks: usize) -> [PackedK; TOKENS] {
        std::array::from_fn(|t| {
            let x: Vec<_> = (0..256 * blocks)
                .map(|i| {
                    if (i * 7 + t * 3 + i / 5) % 3 == 0 {
                        -1.5
                    } else {
                        1.5
                    }
                })
                .collect();
            PackedK::new(&x).unwrap()
        })
    }

    // Arbitrary bits, so scales cover -128..=127 and quants 0..=63, with
    // finite, signed half block scales.
    fn weights(rows: usize, blocks: usize) -> Vec<u8> {
        let mut data: Vec<u8> = (0..rows * blocks * BLOCK)
            .map(|i| (i as u32).wrapping_mul(2654435761).to_le_bytes()[3])
            .collect();
        for (i, b) in data.as_chunks_mut::<BLOCK>().0.iter_mut().enumerate() {
            let scale = [0x1753u16, 0x9321, 0x03ff, 0x8001, 0, 0x3c00, 0xb76a][i % 7];
            b[208..].copy_from_slice(&scale.to_le_bytes());
        }
        data
    }

    // All quants and scales at one extreme.
    fn saturated(rows: usize, blocks: usize, fill: u8, scale: i8) -> Vec<u8> {
        let mut data = weights(rows, blocks);
        for b in data.as_chunks_mut::<BLOCK>().0 {
            b[..192].fill(fill);
            b[192..208].fill(scale as u8);
        }
        data
    }

    fn expected(x: &[PackedK], data: &[u8], stride: usize) -> Vec<Vec<u32>> {
        data.chunks_exact(stride)
            .map(|row| {
                x.iter()
                    .map(|x| x.dot_inner(Kind::Q6K, row, false).unwrap().to_bits())
                    .collect()
            })
            .collect()
    }

    fn matrices(blocks: usize) -> Vec<Vec<u8>> {
        let mut all = vec![weights(1, blocks), weights(9, blocks), weights(17, blocks)];
        for (fill, scale) in [(0xff, 127), (0, -128), (0xff, -128), (0, 127)] {
            all.push(saturated(9, blocks, fill, scale));
        }
        all
    }

    #[test]
    fn placed_rows_equal_a_copy_and_odd_shapes_are_refused() {
        let mut fill = super::super::fill::Serial;
        for (rows, blocks) in [(8, 1), (24, 3), (256, 2)] {
            let mut data = weights(rows, blocks);
            let copy = Q6kMatrix::new(&data, blocks * BLOCK).unwrap();
            Q6kMatrix::place(&mut data, blocks * BLOCK, &mut fill).unwrap();
            assert!(data == Wide6::bytes(&copy.groups));
            let placed = Q6kRef::placed(&data, blocks * BLOCK).unwrap();
            assert_eq!((placed.rows, placed.blocks), (rows, blocks));
        }
        let mut data = weights(9, 1);
        assert!(Q6kMatrix::place(&mut data, BLOCK, &mut fill).is_err());
        assert!(Q6kRef::placed(&data, BLOCK).is_none());
    }

    #[test]
    fn layout_is_a_lossless_permutation_of_the_gguf_block() {
        let data = weights(8, 2);
        let m = Q6kMatrix::new(&data, 2 * BLOCK).unwrap();
        for (i, w) in m.groups.iter().enumerate() {
            for r in 0..WIDE {
                let b = &data[r * 2 * BLOCK + i * BLOCK..][..BLOCK];
                assert_eq!(w.d[r], [b[208], b[209]]);
                for s in 0..16 {
                    assert_eq!(w.scales[s][r], b[192 + s] as i8);
                }
                // Rebuild every quant from the scalar kernel's indexing.
                for group in 0..16 {
                    let g = group / 2 % 4;
                    let lane = group % 2 * 16;
                    let lo = group / 8 * 64 + 32 * (g % 2) + lane;
                    let hi = 128 + group / 8 * 32 + lane;
                    for j in 0..16 {
                        let q = ((b[lo + j] >> (4 * (g / 2))) & 15)
                            | (((b[hi + j] >> (2 * g)) & 3) << 4);
                        assert_eq!(weight(w, r, group * 16 + j), i32::from(q));
                    }
                }
            }
        }
        assert_eq!(
            Q6kMatrix::required(9, 2 * BLOCK),
            Some(2 * 2 * size_of::<Wide6>())
        );
        // Whole groups cost 1680 bytes per eight blocks of 210.
        assert_eq!(Q6kMatrix::required(8, BLOCK), Some(1680));
    }

    #[test]
    fn batch_matches_scalar_bits_for_odd_shapes_extremes_and_ranges() {
        // The reference mode rejects repacked kernels by design.
        if arm_reference() {
            return;
        }
        for blocks in [1, 3] {
            for x in [tokens(blocks), extreme_tokens(blocks)] {
                let stride = blocks * BLOCK;
                for data in matrices(blocks) {
                    let rows = data.len() / stride;
                    let want = expected(&x, &data, stride);
                    let m = Q6kMatrix::new(&data, stride).unwrap();
                    for n in 1..=TOKENS {
                        let a = [Q6kTokens::new(&x[..n]).unwrap()];
                        let Form::Batch(blocks_x) = &a[0].form else {
                            unreachable!()
                        };
                        // The portable kernel, whatever this host would dispatch.
                        let got: Vec<Vec<u32>> = m
                            .groups
                            .chunks_exact(blocks)
                            .flat_map(|g| reference_batch(g, blocks_x))
                            .take(rows)
                            .map(|r| r[..n].iter().map(|v| v.to_bits()).collect())
                            .collect();
                        assert!(got.iter().zip(&want).all(|(g, w)| g[..] == w[..n]));
                        for (first, count) in [(0, rows), (rows / 2, rows - rows / 2), (rows, 0)] {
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
                    // Several token groups, the last one short. Each entry is the
                    // (first token, count) of a group.
                    let spans = [
                        vec![(1, 2)],
                        vec![(0, 4), (1, 2)],
                        vec![(0, 4), (0, 4), (1, 2)],
                    ];
                    for spans in spans {
                        let groups: Vec<_> = spans
                            .iter()
                            .map(|&(s, c)| Q6kTokens::new(&x[s..s + c]).unwrap())
                            .collect();
                        let mut seen = vec![vec![0; spans.len()]; rows];
                        m.dot_rows(&groups, 0, rows, |i, g, scores| {
                            let (s, c) = spans[g];
                            assert_eq!(scores.len(), c);
                            for (t, v) in scores.iter().enumerate() {
                                assert_eq!(v.to_bits(), want[i][s + t]);
                            }
                            seen[i][g] += 1;
                        })
                        .unwrap();
                        assert!(seen.iter().all(|row| row.iter().all(|&k| k == 1)));
                    }
                }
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
            let m = Q6kMatrix::new(&data, stride).unwrap();
            // (first token, count) of each group.
            let spans = [(0, 4), (1, 3), (0, 1), (2, 2), (0, 4), (3, 1)];
            for n in 1..=spans.len() {
                let groups: Vec<_> = spans[..n]
                    .iter()
                    .map(|&(s, c)| Q6kTokens::new(&x[s..s + c]).unwrap())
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
    fn every_row_range_matches_for_a_ragged_matrix() {
        // The reference mode rejects repacked kernels by design.
        if arm_reference() {
            return;
        }
        let (blocks, rows) = (2, 11);
        let x = tokens(blocks);
        let stride = blocks * BLOCK;
        let data = weights(rows, blocks);
        let want = expected(&x, &data, stride);
        let m = Q6kMatrix::new(&data, stride).unwrap();
        let a = [Q6kTokens::new(&x).unwrap()];
        for first in 0..=rows {
            for count in 0..=rows - first {
                let mut seen = 0;
                m.dot_rows(&a, first, count, |i, g, scores| {
                    assert_eq!((i, g), (seen, 0));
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

    #[test]
    fn one_token_gemv_matches_scalar_bits_for_odd_shapes_extremes_and_ranges() {
        // The reference mode rejects repacked kernels by design.
        if arm_reference() {
            return;
        }
        for blocks in [1, 3] {
            for x in [tokens(blocks), extreme_tokens(blocks)] {
                let stride = blocks * BLOCK;
                for data in matrices(blocks) {
                    let rows = data.len() / stride;
                    let want: Vec<u32> = expected(&x[..1], &data, stride)
                        .into_iter()
                        .map(|r| r[0])
                        .collect();
                    let m = Q6kMatrix::new(&data, stride).unwrap();
                    let one = Q6kTokens::single(&x[0]).unwrap();
                    let Form::One(blocks_x) = &one.form else {
                        unreachable!()
                    };
                    let got: Vec<u32> = m
                        .groups
                        .chunks_exact(blocks)
                        .flat_map(|g| reference_one(g, blocks_x))
                        .take(rows)
                        .map(f32::to_bits)
                        .collect();
                    assert_eq!(got, want);
                    for first in 0..=rows {
                        for count in 0..=rows - first {
                            let mut got = Vec::new();
                            m.dot_one(&one, first, count, |i, v| {
                                assert_eq!(i, got.len());
                                got.push(v.to_bits());
                            })
                            .unwrap();
                            assert_eq!(got, want[first..first + count]);
                        }
                    }
                    // The batch form is a caller error for the GEMV entry point
                    // and the single form for the batch one.
                    let batch = Q6kTokens::new(&x[..1]).unwrap();
                    assert!(m.dot_one(&batch, 0, rows, |_, _| panic!()).is_err());
                    assert!(
                        m.dot_rows(std::slice::from_ref(&one), 0, rows, |_, _, _| panic!())
                            .is_err()
                    );
                }
            }
        }
    }

    #[cfg(all(target_arch = "aarch64", target_endian = "little"))]
    #[test]
    fn smmla_8x4_matches_reference_and_the_current_kernels() {
        if !(i8mm() || dotprod()) || arm_reference() {
            return;
        }
        for blocks in [1, 3, 7] {
            let sets = [tokens(blocks), extreme_tokens(blocks)];
            for x in &sets {
                let a = Q6kTokens::new(x).unwrap();
                let Form::Batch(blocks_x) = &a.form else {
                    unreachable!()
                };
                // Two different token groups, one kernel call each way.
                for y in &sets {
                    let b = Q6kTokens::new(y).unwrap();
                    let blocks_y = batch_blocks(&b);
                    let stride = blocks * BLOCK;
                    for data in matrices(blocks) {
                        let m = Q6kMatrix::new(&data, stride).unwrap();
                        for g in m.groups.chunks_exact(blocks) {
                            let want = [blocks_x, blocks_y]
                                .map(|x| reference_batch(g, x).map(|r| r.map(f32::to_bits)));
                            let got = kernel_batch(g, [blocks_x, blocks_y])
                                .map(|o| o.map(|r| r.map(f32::to_bits)));
                            assert_eq!(got, want);
                            assert_eq!(
                                kernel_batch(g, [blocks_x])[0].map(|r| r.map(f32::to_bits)),
                                want[0]
                            );
                        }
                    }
                }
                let stride = blocks * BLOCK;
                for data in matrices(blocks) {
                    let m = Q6kMatrix::new(&data, stride).unwrap();
                    for (r, row) in data.chunks_exact(stride).enumerate() {
                        let group = &m.groups[r / 8 * blocks..][..blocks];
                        let got = kernel_batch(group, [blocks_x])[0];
                        for (t, x) in x.iter().enumerate() {
                            // The accelerated single-token decode path.
                            assert_eq!(
                                got[r % 8][t].to_bits(),
                                x.dot(Kind::Q6K, row).unwrap().to_bits()
                            );
                        }
                    }
                }
            }
        }
    }

    #[cfg(all(target_arch = "aarch64", target_endian = "little"))]
    #[test]
    fn usdot_8x1_matches_reference_and_the_current_decode_path() {
        if !(i8mm() || dotprod()) || arm_reference() {
            return;
        }
        for blocks in [1, 3, 7] {
            for x in [tokens(blocks), extreme_tokens(blocks)] {
                let one = Q6kTokens::single(&x[0]).unwrap();
                let Form::One(blocks_x) = &one.form else {
                    unreachable!()
                };
                let stride = blocks * BLOCK;
                for data in matrices(blocks) {
                    let m = Q6kMatrix::new(&data, stride).unwrap();
                    for g in m.groups.chunks_exact(blocks) {
                        assert_eq!(
                            kernel_one(g, blocks_x).map(f32::to_bits),
                            reference_one(g, blocks_x).map(f32::to_bits)
                        );
                    }
                    let rows = data.len() / stride;
                    let mut got = vec![0u32; rows];
                    m.dot_one(&one, 0, rows, |i, v| got[i] = v.to_bits())
                        .unwrap();
                    for (row, bits) in data.chunks_exact(stride).zip(got) {
                        assert_eq!(x[0].dot(Kind::Q6K, row).unwrap().to_bits(), bits);
                    }
                }
            }
        }
    }

    #[test]
    fn rejects_bad_shapes_scales_and_tokens() {
        assert_eq!(Q6kMatrix::required(usize::MAX, BLOCK), None);
        assert_eq!(Q6kMatrix::required(0, BLOCK), None);
        assert_eq!(Q6kMatrix::required(1, 209), None);
        assert!(Q6kMatrix::new(&[0; 209], BLOCK).is_err());
        let mut data = [0; BLOCK];
        data[208..].copy_from_slice(&0x7c00u16.to_le_bytes());
        assert!(Q6kMatrix::new(&data, BLOCK).is_err());
        let m = Q6kMatrix::new(&[0; BLOCK], BLOCK).unwrap();
        let x = tokens(1);
        let a = [Q6kTokens::new(&x).unwrap()];
        for (first, count) in [(1, 1), (usize::MAX, 1), (0, usize::MAX)] {
            assert!(m.dot_rows(&a, first, count, |_, _, _| panic!()).is_err());
        }
        assert!(m.dot_rows(&[], 0, 1, |_, _, _| panic!()).is_err());
        let wide = [Q6kTokens::new(&tokens(2)).unwrap()];
        assert!(m.dot_rows(&wide, 0, 1, |_, _, _| panic!()).is_err());
        assert!(Q6kTokens::new(&x[..0]).is_err());
        assert!(Q6kTokens::new(&[PackedK::new_gemm(&[1.; 256]).unwrap()]).is_err());
        assert!(Q6kTokens::single(&PackedK::new_gemm(&[1.; 256]).unwrap()).is_err());
        let five: Vec<_> = (0..5).map(|_| PackedK::new(&[1.; 256]).unwrap()).collect();
        assert!(Q6kTokens::new(&five).is_err());
        let [one, ..] = x;
        let [two, ..] = tokens(2);
        assert!(Q6kTokens::new(&[one, two]).is_err());
    }
}
