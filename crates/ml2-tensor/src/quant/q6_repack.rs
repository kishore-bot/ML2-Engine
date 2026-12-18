//! Q6_K rows interleaved eight at a time for SMMLA and SDOT kernels.
//!
//! Opt in with `ML2_ARM_REPACK=1`, the switch of the Q4_K copies in
//! `q4_repack`, which shares its budget and `ML2_REPACK_ONCE`. A `Wide6` is
//! one 256-column block of eight rows: sixteen int8 sub-block scales and an
//! f32 block scale per row, the 128 low and 64 high bytes of each GGUF block
//! split into eight-column chunks and interleaved by row. Every matrix row
//! pair then fills one 16-byte register per chunk. It costs 1696 bytes per
//! eight blocks, 100.95% of the original 1680 bytes (the block scale grows
//! from f16 to f32), plus zero rows padding the last group. With
//! `ML2_REPACK_ONCE=1` the decoder releases the original bytes.
//!
//! The current Q6_K kernels keep eight integer lanes per block: lane
//! `4 * (sub-block % 2) + column / 4` of 16-column sub-blocks, each scaled by
//! its int8 scale, minus 32 times the scaled sub-block sums on lane
//! `sub-block / 2`. Every lane is converted and fused into its own f32
//! accumulator before the fixed pairwise reduction of `finish`. SMMLA would
//! merge two adjacent four-column lanes, so the batch kernel multiplies
//! activations that are masked to four of every eight columns: each SMMLA
//! still produces the exact four-product lane sums. The single-token kernel
//! uses SDOT, whose lanes are four columns wide. Integer sums are exact and
//! the float steps are those of `PackedK::dot`, so scores match it to the bit.
use super::packed::{Block, PackedK, arm_reference, finish};
use crate::cpu::decode_half;

const WIDE: usize = 8;
const TOKENS: usize = 4;
const BLOCK: usize = 210;

/// One 256-column block of eight resident rows.
#[repr(C)]
pub(super) struct Wide6 {
    pub(super) d: [f32; WIDE],
    /// [row pair][sub-block][row of the pair]: signed int8 scales.
    pub(super) scales: [[[i8; 2]; 16]; WIDE / 2],
    /// [128-column tile][eight-column chunk][low-nibble file][row]: the
    /// 32-byte file of the GGUF block holds columns of groups 0 and 2, the
    /// next one groups 1 and 3, as in the GGUF block. Two adjacent rows fill
    /// one register.
    pub(super) ql: [[[[[u8; 8]; WIDE]; 2]; 4]; 2],
    /// [128-column tile][eight-column chunk][row]: two bits of each group.
    pub(super) qh: [[[[u8; 8]; WIDE]; 4]; 2],
}

const _: () = assert!(size_of::<Wide6>() == 1696);

impl Wide6 {
    fn pack(rows: [&[u8; BLOCK]; WIDE]) -> Self {
        let mut out = Self {
            d: [0.; WIDE],
            scales: [[[0; 2]; 16]; WIDE / 2],
            ql: [[[[[0; 8]; WIDE]; 2]; 4]; 2],
            qh: [[[[0; 8]; WIDE]; 4]; 2],
        };
        for (r, b) in rows.into_iter().enumerate() {
            out.d[r] = decode_half([b[208], b[209]]);
            for s in 0..16 {
                out.scales[r / 2][s][r % 2] = b[192 + s] as i8;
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
}

/// One activation block of up to four tokens for the SMMLA kernel.
#[repr(C)]
pub(super) struct BatchBlock {
    /// [eight-column chunk][token pair][mask]: eight values of the first
    /// token, then eight of the second. Mask 0 keeps the first four columns
    /// of each eight and zeroes the rest, mask 1 the last four.
    pub(super) act: [[[[i8; 16]; 2]; 2]; 32],
    /// Sums of 16 adjacent values, for the centering.
    pub(super) halves: [[i16; 16]; TOKENS],
    pub(super) scale: [f32; TOKENS],
}

/// One activation block of a single token for the SDOT kernel.
#[repr(C)]
pub(super) struct OneBlock {
    /// [eight-column chunk]: the eight values twice.
    pub(super) act: [[i8; 16]; 32],
    pub(super) halves: [i16; 16],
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
                            std::array::from_fn(|mask| {
                                std::array::from_fn(|j| {
                                    let (token, k) = (2 * pair + j / 8, j % 8);
                                    if k / 4 == mask {
                                        a[token].values[8 * chunk + k]
                                    } else {
                                        0
                                    }
                                })
                            })
                        })
                    }),
                    halves: a.map(|a| a.halves),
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
                halves: a.halves,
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
fn lane_sums(w: &Wide6, r: usize, x: impl Fn(usize) -> i32, halves: &[i16; 16]) -> [i32; 8] {
    let mut sums = [0i32; 8];
    for s in 0..16 {
        let scale = i32::from(w.scales[r / 2][s][r % 2]);
        for j in 0..16 {
            let col = 16 * s + j;
            sums[4 * (s % 2) + j / 4] += scale * weight(w, r, col) * x(col);
        }
        sums[s / 2] -= 32 * scale * i32::from(halves[s]);
    }
    sums
}

/// Portable form of the 8x4 kernel over the same two layouts.
fn reference_batch(groups: &[Wide6], x: &[BatchBlock]) -> [[f32; TOKENS]; WIDE] {
    let mut acc = [[[0f32; 8]; TOKENS]; WIDE];
    for (w, a) in groups.iter().zip(x) {
        for r in 0..WIDE {
            for t in 0..TOKENS {
                let value = |col: usize| {
                    i32::from(a.act[col / 8][t / 2][col % 8 / 4][8 * (t % 2) + col % 8])
                };
                let lanes = lane_sums(w, r, value, &a.halves[t]);
                let scale = w.d[r] * a.scale[t];
                for (acc, lane) in acc[r][t].iter_mut().zip(lanes) {
                    *acc = scale.mul_add(lane as f32, *acc);
                }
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
            let lanes = lane_sums(w, r, |col| i32::from(a.act[col / 8][col % 8]), &a.halves);
            let scale = w.d[r] * a.scale;
            for (acc, lane) in acc[r].iter_mut().zip(lanes) {
                *acc = scale.mul_add(lane as f32, *acc);
            }
        }
    }
    acc.map(|lanes| finish(lanes, 0.))
}

fn kernel_batch(groups: &[Wide6], x: &[BatchBlock]) -> [[f32; TOKENS]; WIDE] {
    #[cfg(all(target_arch = "aarch64", target_endian = "little"))]
    if i8mm() {
        // SAFETY: NEON and I8MM were detected. All loads cover whole arrays.
        return unsafe { super::arm::q6_repack::q6_8x4(groups, x) };
    }
    reference_batch(groups, x)
}

fn kernel_one(groups: &[Wide6], x: &[OneBlock]) -> [f32; WIDE] {
    #[cfg(all(target_arch = "aarch64", target_endian = "little"))]
    if dotprod() {
        // SAFETY: NEON and DOTPROD were detected. All loads cover whole arrays.
        return unsafe { super::arm::q6_repack::q6_8x1(groups, x) };
    }
    reference_one(groups, x)
}

fn i8mm() -> bool {
    cfg!(all(target_arch = "aarch64", target_endian = "little"))
        && crate::arm_isa::capabilities().neon
        && crate::arm_isa::capabilities().i8mm
}

fn dotprod() -> bool {
    cfg!(all(target_arch = "aarch64", target_endian = "little"))
        && crate::arm_isa::capabilities().neon
        && crate::arm_isa::capabilities().dotprod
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

    pub fn new(data: &[u8], stride: usize) -> Result<Self, &'static str> {
        if stride == 0 || !data.len().is_multiple_of(stride) {
            return Err("invalid Q6_K matrix length");
        }
        let rows = data.len() / stride;
        let bytes = Self::required(rows, stride).ok_or("invalid Q6_K matrix dimensions")?;
        let blocks = stride / BLOCK;
        let mut groups = Vec::new();
        groups
            .try_reserve_exact(bytes / size_of::<Wide6>())
            .map_err(|_| "Q6_K repack allocation failed")?;
        let zero = [0u8; BLOCK];
        for first in (0..rows).step_by(WIDE) {
            for i in 0..blocks {
                let group = Wide6::pack(std::array::from_fn(|r| {
                    if first + r < rows {
                        data[(first + r) * stride + i * BLOCK..]
                            .first_chunk()
                            .unwrap()
                    } else {
                        &zero
                    }
                }));
                if !group.d.iter().all(|v| v.is_finite()) {
                    return Err("nonfinite Q6_K scale");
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
        let path = if dotprod() {
            "sdot_repack_q6"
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
        } else {
            "scalar_repack_q6"
        };
        // Row groups outside so one stays cached for every token group.
        for index in first / WIDE..end.div_ceil(WIDE) {
            let base = index * WIDE;
            let groups = &self.groups[index * self.blocks..][..self.blocks];
            for (g, x) in tokens.iter().enumerate() {
                let Form::Batch(blocks) = &x.form else {
                    unreachable!()
                };
                crate::dispatch::record(
                    crate::gguf::Kind::Q6K,
                    path,
                    WIDE,
                    x.count,
                    self.blocks * BLOCK,
                );
                for (r, row) in kernel_batch(groups, blocks).iter().enumerate() {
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
    fn layout_is_a_lossless_permutation_of_the_gguf_block() {
        let data = weights(8, 2);
        let m = Q6kMatrix::new(&data, 2 * BLOCK).unwrap();
        for (i, w) in m.groups.iter().enumerate() {
            for r in 0..WIDE {
                let b = &data[r * 2 * BLOCK + i * BLOCK..][..BLOCK];
                assert_eq!(w.d[r], decode_half([b[208], b[209]]));
                for s in 0..16 {
                    assert_eq!(w.scales[r / 2][s][r % 2], b[192 + s] as i8);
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
        assert_eq!(size_of::<Wide6>(), 1696);
        assert_eq!(
            Q6kMatrix::required(9, 2 * BLOCK),
            Some(2 * 2 * size_of::<Wide6>())
        );
        // Whole groups cost 1696 bytes per eight blocks of 210.
        assert_eq!(Q6kMatrix::required(8, BLOCK), Some(1696));
    }

    #[test]
    fn batch_matches_scalar_bits_for_odd_shapes_extremes_and_ranges() {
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
                    // Several token groups, the last one short.
                    let groups = [&x[..], &x[1..3]].map(|x| Q6kTokens::new(x).unwrap());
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
    }

    #[test]
    fn every_row_range_matches_for_a_ragged_matrix() {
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
        if !i8mm() || arm_reference() {
            return;
        }
        for blocks in [1, 3, 7] {
            for x in [tokens(blocks), extreme_tokens(blocks)] {
                let a = Q6kTokens::new(&x).unwrap();
                let Form::Batch(blocks_x) = &a.form else {
                    unreachable!()
                };
                let stride = blocks * BLOCK;
                for data in matrices(blocks) {
                    let m = Q6kMatrix::new(&data, stride).unwrap();
                    for g in m.groups.chunks_exact(blocks) {
                        assert_eq!(
                            kernel_batch(g, blocks_x).map(|r| r.map(f32::to_bits)),
                            reference_batch(g, blocks_x).map(|r| r.map(f32::to_bits))
                        );
                    }
                    for (r, row) in data.chunks_exact(stride).enumerate() {
                        let got = kernel_batch(&m.groups[r / 8 * blocks..][..blocks], blocks_x);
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
    fn sdot_8x1_matches_reference_and_the_current_decode_path() {
        if !dotprod() || arm_reference() {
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
