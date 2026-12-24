//! Q8_0 rows interleaved for SMMLA kernels on four tokens.
//!
//! Pairing rows and pairing tokens each depend on one operand only, so both
//! happen once, outside the product: rows when the model opens, in the bytes
//! they already take, and tokens once per group of four. The kernels are then
//! left with loads, integer products and one FMA per block, row and token.
//!
//! That FMA adds the exact i32 sum of the block, scaled by `x_scale * w_scale`,
//! as in every other Q8_0 path, so scores match `Packed32::dot` to the bit.
use super::fill::Fill;
use super::{Packed32, arm_reference};
use crate::cpu::decode_half;

const WIDE: usize = 8;
const TOKENS: usize = 4;
const BLOCK: usize = 34;

/// One 32-column block of eight rows, in the bytes it takes in the file.
#[repr(C)]
pub(super) struct Wide8 {
    /// Block scale of each row, half precision.
    pub(super) d: [[u8; 2]; WIDE],
    /// [eight-column chunk][row]. Two adjacent rows fill one register.
    pub(super) w: [[[u8; 8]; WIDE]; 4],
}

const WIDE_BYTES: usize = size_of::<Wide8>();
const _: () = assert!(WIDE_BYTES == WIDE * BLOCK && align_of::<Wide8>() == 1);

impl Wide8 {
    fn checked(rows: [&[u8; BLOCK]; WIDE]) -> Result<Self, String> {
        let d = rows.map(|b| [b[0], b[1]]);
        if !d.iter().all(|&v| decode_half(v).is_finite()) {
            return Err("nonfinite Q8_0 scale".into());
        }
        let mut w = [[[0; 8]; WIDE]; 4];
        for (r, b) in rows.into_iter().enumerate() {
            for (chunk, eight) in w.iter_mut().zip(b[2..].as_chunks::<8>().0) {
                chunk[r] = *eight;
            }
        }
        Ok(Self { d, w })
    }

    fn slice(data: &[u8]) -> &[Self] {
        // SAFETY: the struct consists of byte arrays, so it has no padding, any
        // content is valid and no alignment is needed.
        unsafe { std::slice::from_raw_parts(data.as_ptr().cast(), data.len() / WIDE_BYTES) }
    }
}

/// One activation block of four tokens.
#[repr(C)]
pub(super) struct TokenBlock {
    /// [eight-column chunk][token pair]: eight values of the first token, then
    /// eight of the second.
    pub(super) values: [[[u8; 16]; 2]; 4],
    pub(super) scale: [f32; TOKENS],
}

/// One activation block of a single token.
pub(super) struct OneBlock {
    pub(super) values: [u8; 32],
    pub(super) scale: f32,
}

enum Form {
    Batch(Vec<TokenBlock>),
    One(Vec<OneBlock>),
}

/// Activations arranged for `Q8Ref`. Build once, share between all rows and
/// threads.
pub struct Q8Tokens {
    form: Form,
    count: usize,
}

impl Q8Tokens {
    /// Takes one to four tokens. Short groups repeat the last token, whose
    /// copies are not reported.
    pub fn new(tokens: &[Packed32]) -> Result<Self, &'static str> {
        let count = tokens.len();
        if !(1..=TOKENS).contains(&count) || tokens.iter().any(|t| t.0.len() != tokens[0].0.len()) {
            return Err("invalid repacked activation");
        }
        let x: [&[[u8; BLOCK]]; TOKENS] =
            std::array::from_fn(|t| tokens[t.min(count - 1)].0.as_chunks().0);
        let blocks = (0..x[0].len())
            .map(|i| {
                let mut block = TokenBlock {
                    values: [[[0; 16]; 2]; 4],
                    scale: x.map(|x| decode_half([x[i][0], x[i][1]])),
                };
                for (t, x) in x.iter().enumerate() {
                    for (chunk, eight) in block.values.iter_mut().zip(x[i][2..].as_chunks::<8>().0)
                    {
                        chunk[t / 2][8 * (t % 2)..][..8].copy_from_slice(eight);
                    }
                }
                block
            })
            .collect();
        Ok(Self {
            form: Form::Batch(blocks),
            count,
        })
    }

    /// One token, for `Q8Ref::dot_one`.
    pub fn single(token: &Packed32) -> Result<Self, &'static str> {
        let blocks = token.0.as_chunks::<BLOCK>().0.iter().map(|b| OneBlock {
            values: *b[2..].first_chunk().unwrap(),
            scale: decode_half([b[0], b[1]]),
        });
        Ok(Self {
            form: Form::One(blocks.collect()),
            count: 1,
        })
    }

    fn batch(&self) -> &[TokenBlock] {
        match &self.form {
            Form::Batch(b) => b,
            Form::One(_) => &[],
        }
    }
}

/// Portable form of the 8x4 kernel.
fn reference_batch(groups: &[Wide8], x: &[TokenBlock]) -> [[f32; TOKENS]; WIDE] {
    let mut acc = [[0f32; TOKENS]; WIDE];
    for (group, a) in groups.iter().zip(x) {
        for (r, acc) in acc.iter_mut().enumerate() {
            let d = decode_half(group.d[r]);
            for (t, acc) in acc.iter_mut().enumerate() {
                let mut total = 0i32;
                for (w, x) in group.w.iter().zip(&a.values) {
                    let x = &x[t / 2][8 * (t % 2)..][..8];
                    for (&w, &x) in w[r].iter().zip(x) {
                        total += i32::from(w as i8) * i32::from(x as i8);
                    }
                }
                *acc = (a.scale[t] * d).mul_add(total as f32, *acc);
            }
        }
    }
    acc
}

/// Portable form of the 8x1 kernel.
fn reference_one(groups: &[Wide8], x: &[OneBlock]) -> [f32; WIDE] {
    let mut acc = [0f32; WIDE];
    for (group, a) in groups.iter().zip(x) {
        for (r, acc) in acc.iter_mut().enumerate() {
            let mut total = 0i32;
            for (w, x) in group.w.iter().zip(a.values.as_chunks::<8>().0) {
                for (&w, &x) in w[r].iter().zip(x) {
                    total += i32::from(w as i8) * i32::from(x as i8);
                }
            }
            *acc = (a.scale * decode_half(group.d[r])).mul_add(total as f32, *acc);
        }
    }
    acc
}

fn i8mm() -> bool {
    let isa = crate::arm_isa::capabilities();
    cfg!(all(target_arch = "aarch64", target_endian = "little"))
        && isa.neon
        && isa.dotprod
        && isa.i8mm
}

fn kernel_batch(groups: &[Wide8], x: &[TokenBlock]) -> [[f32; TOKENS]; WIDE] {
    #[cfg(all(target_arch = "aarch64", target_endian = "little"))]
    if i8mm() {
        // SAFETY: NEON and I8MM were detected. All loads cover whole arrays.
        return unsafe { super::arm::q8::wide_batch(groups, x) };
    }
    reference_batch(groups, x)
}

fn kernel_one(groups: &[Wide8], x: &[OneBlock]) -> [f32; WIDE] {
    #[cfg(all(target_arch = "aarch64", target_endian = "little"))]
    if i8mm() {
        // SAFETY: NEON and DOTPROD were detected. All loads cover whole arrays.
        return unsafe { super::arm::q8::wide_one(groups, x) };
    }
    reference_one(groups, x)
}

/// Eight-row groups of a Q8_0 matrix, repacked where it lies.
#[derive(Clone, Copy)]
pub struct Q8Ref<'a> {
    groups: &'a [Wide8],
    rows: usize,
    blocks: usize,
}

impl<'a> Q8Ref<'a> {
    /// Rows scored together. Ranges starting and ending on it waste no work.
    pub const ROWS: usize = WIDE;

    /// Repack `data`, whole rows of `stride` bytes, without a copy. The number
    /// of rows must be a multiple of `ROWS`. After an error the content is lost.
    pub fn place(data: &mut [u8], stride: usize, fill: &mut impl Fill) -> Result<(), String> {
        super::fill::place::<BLOCK, WIDE_BYTES, _>(data, stride, fill, Wide8::checked)
    }

    /// The bytes `place` left behind.
    pub fn placed(data: &'a [u8], stride: usize) -> Option<Self> {
        let whole = stride != 0 && stride.is_multiple_of(BLOCK) && !data.is_empty();
        let group = WIDE.checked_mul(stride)?;
        (whole && data.len().is_multiple_of(group)).then(|| Self {
            groups: Wide8::slice(data),
            rows: data.len() / stride,
            blocks: stride / BLOCK,
        })
    }

    fn check(&self, first: usize, count: usize) -> Result<(), &'static str> {
        if first > self.rows || count > self.rows - first || arm_reference() {
            return Err("invalid repacked projection");
        }
        Ok(())
    }

    /// Score rows `first..first + count` for a token made with
    /// `Q8Tokens::single`. `consume` gets the row relative to `first`.
    pub fn dot_one(
        &self,
        x: &Q8Tokens,
        first: usize,
        count: usize,
        mut consume: impl FnMut(usize, f32),
    ) -> Result<(), &'static str> {
        self.check(first, count)?;
        let Form::One(x) = &x.form else {
            return Err("single-token repacked projection needs one token");
        };
        if x.len() != self.blocks {
            return Err("invalid repacked projection");
        }
        if count == 0 {
            return Ok(());
        }
        let path = if i8mm() {
            "dotprod_sdot_repack"
        } else {
            "scalar_repack"
        };
        let end = first + count;
        for index in first / WIDE..end.div_ceil(WIDE) {
            let base = index * WIDE;
            crate::dispatch::record(crate::gguf::Kind::Q8_0, path, WIDE, 1, self.blocks * BLOCK);
            let groups = &self.groups[index * self.blocks..][..self.blocks];
            for (r, score) in kernel_one(groups, x).into_iter().enumerate() {
                if base + r < first || base + r >= end {
                    continue;
                }
                if !score.is_finite() {
                    return Err("nonfinite projection");
                }
                consume(base + r - first, score);
            }
        }
        Ok(())
    }

    /// Score rows `first..first + count` for every token group made with
    /// `Q8Tokens::new`. `consume` gets the row relative to `first`, the group
    /// index and that group's scores.
    pub fn dot_rows(
        &self,
        tokens: &[Q8Tokens],
        first: usize,
        count: usize,
        mut consume: impl FnMut(usize, usize, &[f32]),
    ) -> Result<(), &'static str> {
        self.check(first, count)?;
        if tokens.is_empty() || tokens.iter().any(|t| t.batch().len() != self.blocks) {
            return Err("invalid repacked projection");
        }
        if count == 0 {
            return Ok(());
        }
        let path = if i8mm() {
            "i8mm_smmla_repack"
        } else {
            "scalar_repack"
        };
        let end = first + count;
        // Row groups outside so one stays cached for every token group.
        for index in first / WIDE..end.div_ceil(WIDE) {
            let base = index * WIDE;
            let groups = &self.groups[index * self.blocks..][..self.blocks];
            for (g, x) in tokens.iter().enumerate() {
                crate::dispatch::record(
                    crate::gguf::Kind::Q8_0,
                    path,
                    WIDE,
                    x.count,
                    self.blocks * BLOCK,
                );
                for (r, row) in kernel_batch(groups, x.batch()).iter().enumerate() {
                    if base + r < first || base + r >= end {
                        continue;
                    }
                    let row = &row[..x.count];
                    if !row.iter().all(|v| v.is_finite()) {
                        return Err("nonfinite projection");
                    }
                    consume(base + r - first, g, row);
                }
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::super::fill::Serial;
    use super::*;
    use crate::gguf::Kind;

    fn bytes(seed: u32) -> impl FnMut() -> u8 {
        let mut state = seed;
        move || {
            state = state.wrapping_mul(1664525).wrapping_add(1013904223);
            (state >> 24) as u8
        }
    }

    fn weights(rows: usize, blocks: usize) -> Vec<u8> {
        let mut data = vec![0u8; rows * blocks * BLOCK];
        data.fill_with(bytes(0x51f0a3c9));
        let scales = [0x3555u16, 0xb7af, 0x8001, 0x0000, 0x03ff, 0x0400, 0xa289];
        for (i, b) in data.as_chunks_mut::<BLOCK>().0.iter_mut().enumerate() {
            b[..2].copy_from_slice(&scales[i % scales.len()].to_le_bytes());
            if i % 5 == 0 {
                b[2..].fill(0x80);
            }
        }
        data
    }

    fn tokens(count: usize, blocks: usize) -> Vec<Packed32> {
        let mut next = bytes(0x971e7c6f);
        (0..count)
            .map(|t| {
                // Constant blocks quantize to plus or minus 127 everywhere.
                let x: Vec<f32> = (0..blocks * 32)
                    .map(|i| match (i / 32) % 3 {
                        0 => [-3., 3.][t % 2],
                        _ => (f32::from(next()) - 128.) * (t + 1) as f32 / 113.,
                    })
                    .collect();
                Packed32::new(&x).unwrap()
            })
            .collect()
    }

    #[test]
    fn placed_rows_match_the_file_layout_to_the_bit() {
        if arm_reference() {
            return;
        }
        for (rows, blocks) in [(8, 1), (24, 3), (16, 48)] {
            let stride = blocks * BLOCK;
            let data = weights(rows, blocks);
            let mut placed = data.clone();
            Q8Ref::place(&mut placed, stride, &mut Serial).unwrap();
            let matrix = Q8Ref::placed(&placed, stride).unwrap();
            let xs = tokens(7, blocks);
            let want: Vec<Vec<u32>> = data
                .chunks_exact(stride)
                .map(|w| {
                    let dot = |x: &Packed32| x.dot(Kind::Q8_0, w).unwrap().to_bits();
                    xs.iter().map(dot).collect()
                })
                .collect();
            for (first, count) in [(0, rows), (0, 0), (3, rows - 3), (5, 2), (rows, 0)] {
                for n in 1..=xs.len() {
                    let groups: Vec<_> = xs[..n]
                        .chunks(TOKENS)
                        .map(|g| Q8Tokens::new(g).unwrap())
                        .collect();
                    let mut seen = 0;
                    matrix
                        .dot_rows(&groups, first, count, |r, g, scores| {
                            for (t, v) in scores.iter().enumerate() {
                                assert_eq!(v.to_bits(), want[first + r][g * TOKENS + t]);
                                seen += 1;
                            }
                        })
                        .unwrap();
                    assert_eq!(seen, count * n);
                }
                for (t, x) in xs.iter().enumerate() {
                    let mut seen = 0;
                    matrix
                        .dot_one(&Q8Tokens::single(x).unwrap(), first, count, |r, v| {
                            assert_eq!((r, v.to_bits()), (seen, want[first + r][t]));
                            seen += 1;
                        })
                        .unwrap();
                    assert_eq!(seen, count);
                }
            }
            // The portable kernels, whatever this CPU runs above.
            let four = Q8Tokens::new(&xs[..4]).unwrap();
            let got = reference_batch(&matrix.groups[..blocks], four.batch());
            for (row, want) in got.iter().zip(&want) {
                assert_eq!(row.map(f32::to_bits), want[..4]);
            }
            let Form::One(one) = Q8Tokens::single(&xs[1]).unwrap().form else {
                panic!()
            };
            let got = reference_one(&matrix.groups[..blocks], &one);
            for (v, want) in got.iter().zip(&want) {
                assert_eq!(v.to_bits(), want[1]);
            }
        }
    }

    #[test]
    fn bad_shapes_and_scales_are_refused() {
        let mut data = weights(9, 1);
        assert!(Q8Ref::place(&mut data, BLOCK, &mut Serial).is_err());
        assert!(Q8Ref::placed(&data, BLOCK).is_none());
        let mut data = weights(8, 2);
        data[3 * 2 * BLOCK + BLOCK..][..2].copy_from_slice(&0x7c00u16.to_le_bytes());
        assert!(Q8Ref::place(&mut data, 2 * BLOCK, &mut Serial).is_err());
        let mut data = weights(8, 2);
        Q8Ref::place(&mut data, 2 * BLOCK, &mut Serial).unwrap();
        let matrix = Q8Ref::placed(&data, 2 * BLOCK).unwrap();
        let narrow = tokens(1, 1);
        let group = [Q8Tokens::new(&narrow).unwrap()];
        assert!(matrix.dot_rows(&group, 0, 8, |_, _, _| {}).is_err());
        assert!(matrix.dot_rows(&[], 0, 8, |_, _, _| {}).is_err());
        let one = Q8Tokens::single(&tokens(1, 2)[0]).unwrap();
        assert!(matrix.dot_one(&one, 1, 8, |_, _| {}).is_err());
        assert!(Q8Tokens::new(&[]).is_err());
    }
}
