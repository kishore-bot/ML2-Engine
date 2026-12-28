//! Q8_0 and Q4_0 rows interleaved for SMMLA kernels on four tokens.
//!
//! Pairing rows and pairing tokens each depend on one operand only, so both
//! happen once, outside the product: rows when the model opens, in the bytes
//! they already take, and tokens once per group of four. The kernels are then
//! left with loads, integer products and one FMA per block, row and token.
//!
//! That FMA adds the exact i32 sum of the block, scaled by `x_scale * w_scale`,
//! as in every other path of the two formats, so scores match `Packed32::dot`
//! to the bit.
//!
//! Q4_0 rows stay packed in memory and are unpacked in registers with exact
//! `×16` integer scaling (matching `Packed32::dot` after `vcvtq_n_f32_s32::<4>`).
//! Prompts score pairs of token groups simultaneously as `4×8` tiles so each
//! weight load (and Q4_0 nibble unpack) is reused across four token pairs.
use super::fill::Fill;
use super::{Packed32, arm_reference};
use crate::cpu::decode_half;
use crate::gguf::Kind;

const WIDE: usize = 8;
const TOKENS: usize = 4;
const BLOCK: usize = 34;
const BLOCK4: usize = 18;

/// One 32-column block of eight Q8_0 rows, in the bytes it takes in the file.
#[derive(Clone, Copy)]
#[repr(C)]
pub(super) struct Wide8 {
    /// Block scale of each row, half precision.
    pub(super) d: [[u8; 2]; WIDE],
    /// [eight-column chunk][row]. Two adjacent rows fill one register.
    pub(super) w: [[[u8; 8]; WIDE]; 4],
}

const WIDE_BYTES: usize = size_of::<Wide8>();
const _: () = assert!(WIDE_BYTES == WIDE * BLOCK && align_of::<Wide8>() == 1);

/// One 32-column block of eight Q4_0 rows, in the bytes it takes in the file.
#[repr(C)]
pub(super) struct Wide4 {
    /// Block scale of each row, half precision.
    pub(super) d: [[u8; 2]; WIDE],
    /// [half][row]. The low nibbles of half `h` are the eight-column chunk `h`
    /// and the high ones chunk `h + 2`, each in two's complement.
    pub(super) w: [[[u8; 8]; WIDE]; 2],
}

const WIDE4_BYTES: usize = size_of::<Wide4>();
const _: () = assert!(WIDE4_BYTES == WIDE * BLOCK4 && align_of::<Wide4>() == 1);

/// The block scales of eight rows, which must be finite.
fn row_scales<const B: usize>(rows: [&[u8; B]; WIDE]) -> Result<[[u8; 2]; WIDE], String> {
    let d = rows.map(|b| [b[0], b[1]]);
    if !d.iter().all(|&v| decode_half(v).is_finite()) {
        return Err("nonfinite block scale".into());
    }
    Ok(d)
}

/// The two values of a byte of `Wide4::w`.
fn nibbles(b: u8) -> [i8; 2] {
    [((b << 4) as i8) >> 4, (b as i8) >> 4]
}

impl Wide4 {
    fn checked(rows: [&[u8; BLOCK4]; WIDE]) -> Result<Self, String> {
        let d = row_scales(rows)?;
        let mut w = [[[0; 8]; WIDE]; 2];
        for (r, b) in rows.into_iter().enumerate() {
            for (half, eight) in w.iter_mut().zip(b[2..].as_chunks::<8>().0) {
                // The file stores value + 8. Flipping the top bit of a nibble
                // subtracts 8 modulo 16.
                half[r] = eight.map(|b| b ^ 0x88);
            }
        }
        Ok(Self { d, w })
    }

    fn slice(data: &[u8]) -> &[Self] {
        // SAFETY: as for `Wide8::slice`.
        unsafe { std::slice::from_raw_parts(data.as_ptr().cast(), data.len() / WIDE4_BYTES) }
    }

    /// The same rows as Q8_0 blocks.
    #[cfg(test)]
    fn expand(&self) -> Wide8 {
        let mut w = [[[0; 8]; WIDE]; 4];
        for (h, half) in self.w.iter().enumerate() {
            for (r, eight) in half.iter().enumerate() {
                for (i, &b) in eight.iter().enumerate() {
                    let [low, high] = nibbles(b);
                    w[h][r][i] = low as u8;
                    w[h + 2][r][i] = high as u8;
                }
            }
        }
        Wide8 { d: self.d, w }
    }
}

impl Wide8 {
    #[cfg(test)]
    const ZERO: Self = Self {
        d: [[0; 2]; WIDE],
        w: [[[0; 8]; WIDE]; 4],
    };

    fn checked(rows: [&[u8; BLOCK]; WIDE]) -> Result<Self, String> {
        let d = row_scales(rows)?;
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

/// Activations arranged for `Ref32`. Build once, share between all rows and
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

    /// One token, for `Ref32::dot_one`.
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

    /// Values and scale of each 32-column block of a single token, for a
    /// device that computes part of the rows. Empty for a group.
    pub fn blocks(&self) -> impl ExactSizeIterator<Item = (&[u8; 32], f32)> {
        let blocks: &[OneBlock] = match &self.form {
            Form::One(b) => b,
            Form::Batch(_) => &[],
        };
        blocks.iter().map(|b| (&b.values, b.scale))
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

/// Portable form of the 8x4 kernel for Q4_0.
fn reference_batch4(groups: &[Wide4], x: &[TokenBlock]) -> [[f32; TOKENS]; WIDE] {
    let mut acc = [[0f32; TOKENS]; WIDE];
    for (group, a) in groups.iter().zip(x) {
        for (r, acc) in acc.iter_mut().enumerate() {
            let d = decode_half(group.d[r]);
            for (t, acc) in acc.iter_mut().enumerate() {
                let mut total = 0i32;
                for (h, half) in group.w.iter().enumerate() {
                    let xl = &a.values[h][t / 2][8 * (t % 2)..][..8];
                    let xh = &a.values[h + 2][t / 2][8 * (t % 2)..][..8];
                    for (i, &b) in half[r].iter().enumerate() {
                        let [low, high] = nibbles(b).map(i32::from);
                        total += low * i32::from(xl[i] as i8) + high * i32::from(xh[i] as i8);
                    }
                }
                *acc = (a.scale[t] * d).mul_add(total as f32, *acc);
            }
        }
    }
    acc
}

/// Portable form of the 4x8 kernel for Q8_0.
fn reference_batch_4x8<const UPPER: bool>(
    groups: &[Wide8],
    x0: &[TokenBlock],
    x1: &[TokenBlock],
) -> [[f32; TOKENS * 2]; WIDE / 2] {
    let row_base = if UPPER { WIDE / 2 } else { 0 };
    let mut acc = [[0f32; TOKENS * 2]; WIDE / 2];
    for ((group, a0), a1) in groups.iter().zip(x0).zip(x1) {
        for (r, acc) in acc.iter_mut().enumerate() {
            let row = row_base + r;
            let d = decode_half(group.d[row]);
            for (pair, a) in [a0, a1].into_iter().enumerate() {
                for t in 0..TOKENS {
                    let mut total = 0i32;
                    for (w, x) in group.w.iter().zip(&a.values) {
                        let x = &x[t / 2][8 * (t % 2)..][..8];
                        for (&w, &x) in w[row].iter().zip(x) {
                            total += i32::from(w as i8) * i32::from(x as i8);
                        }
                    }
                    let dst = &mut acc[pair * TOKENS + t];
                    *dst = (a.scale[t] * d).mul_add(total as f32, *dst);
                }
            }
        }
    }
    acc
}

/// Portable form of the 4x8 kernel for Q4_0.
fn reference_batch4_4x8<const UPPER: bool>(
    groups: &[Wide4],
    x0: &[TokenBlock],
    x1: &[TokenBlock],
) -> [[f32; TOKENS * 2]; WIDE / 2] {
    let row_base = if UPPER { WIDE / 2 } else { 0 };
    let mut acc = [[0f32; TOKENS * 2]; WIDE / 2];
    for ((group, a0), a1) in groups.iter().zip(x0).zip(x1) {
        for (r, acc) in acc.iter_mut().enumerate() {
            let row = row_base + r;
            let d = decode_half(group.d[row]);
            for (pair, a) in [a0, a1].into_iter().enumerate() {
                for t in 0..TOKENS {
                    let mut total = 0i32;
                    for (h, half) in group.w.iter().enumerate() {
                        let xl = &a.values[h][t / 2][8 * (t % 2)..][..8];
                        let xh = &a.values[h + 2][t / 2][8 * (t % 2)..][..8];
                        for (i, &b) in half[row].iter().enumerate() {
                            let [low, high] = nibbles(b).map(i32::from);
                            total += low * i32::from(xl[i] as i8) + high * i32::from(xh[i] as i8);
                        }
                    }
                    let dst = &mut acc[pair * TOKENS + t];
                    *dst = (a.scale[t] * d).mul_add(total as f32, *dst);
                }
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

/// Portable form of the 8x1 kernel for Q4_0.
fn reference_one4(groups: &[Wide4], x: &[OneBlock]) -> [f32; WIDE] {
    let mut acc = [0f32; WIDE];
    for (group, a) in groups.iter().zip(x) {
        for (r, acc) in acc.iter_mut().enumerate() {
            let mut total = 0i32;
            for (h, half) in group.w.iter().enumerate() {
                for (i, &b) in half[r].iter().enumerate() {
                    let [low, high] = nibbles(b).map(i32::from);
                    let x = |chunk: usize| i32::from(a.values[8 * chunk + i] as i8);
                    total += low * x(h) + high * x(h + 2);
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

fn kernel_batch4(groups: &[Wide4], x: &[TokenBlock]) -> [[f32; TOKENS]; WIDE] {
    #[cfg(all(target_arch = "aarch64", target_endian = "little"))]
    if i8mm() {
        // SAFETY: NEON and I8MM were detected. All loads cover whole arrays.
        return unsafe { super::arm::q8::wide_batch4(groups, x) };
    }
    reference_batch4(groups, x)
}

fn kernel_batch_4x8<const UPPER: bool>(
    groups: &[Wide8],
    x0: &[TokenBlock],
    x1: &[TokenBlock],
) -> [[f32; TOKENS * 2]; WIDE / 2] {
    #[cfg(all(target_arch = "aarch64", target_endian = "little"))]
    if i8mm() {
        // SAFETY: NEON and I8MM were detected. All loads cover whole arrays.
        return unsafe { super::arm::q8::wide_batch_4x8::<UPPER>(groups, x0, x1) };
    }
    reference_batch_4x8::<UPPER>(groups, x0, x1)
}

fn kernel_batch4_4x8<const UPPER: bool>(
    groups: &[Wide4],
    x0: &[TokenBlock],
    x1: &[TokenBlock],
) -> [[f32; TOKENS * 2]; WIDE / 2] {
    #[cfg(all(target_arch = "aarch64", target_endian = "little"))]
    if i8mm() {
        // SAFETY: NEON and I8MM were detected. All loads cover whole arrays.
        return unsafe { super::arm::q8::wide_batch4_4x8::<UPPER>(groups, x0, x1) };
    }
    reference_batch4_4x8::<UPPER>(groups, x0, x1)
}

fn kernel_one(groups: &[Wide8], x: &[OneBlock]) -> [f32; WIDE] {
    #[cfg(all(target_arch = "aarch64", target_endian = "little"))]
    if i8mm() {
        // SAFETY: NEON and DOTPROD were detected. All loads cover whole arrays.
        return unsafe { super::arm::q8::wide_one(groups, x) };
    }
    reference_one(groups, x)
}

fn kernel_one4(groups: &[Wide4], x: &[OneBlock]) -> [f32; WIDE] {
    #[cfg(all(target_arch = "aarch64", target_endian = "little"))]
    if i8mm() {
        // SAFETY: NEON and DOTPROD were detected. All loads cover whole arrays.
        return unsafe { super::arm::q8::wide_one4(groups, x) };
    }
    reference_one4(groups, x)
}

#[cfg(test)]
fn expand(groups: &[Wide4], out: &mut [Wide8]) {
    #[cfg(all(target_arch = "aarch64", target_endian = "little"))]
    if i8mm() {
        // SAFETY: NEON was detected. All loads and stores cover whole arrays.
        return unsafe { super::arm::q8::expand(groups, out) };
    }
    for (group, out) in groups.iter().zip(out) {
        *out = group.expand();
    }
}

#[derive(Clone, Copy)]
enum Groups<'a> {
    Eight(&'a [Wide8]),
    Four(&'a [Wide4]),
}

impl<'a> Groups<'a> {
    fn slice(self, range: std::ops::Range<usize>) -> Self {
        match self {
            Self::Eight(g) => Self::Eight(&g[range]),
            Self::Four(g) => Self::Four(&g[range]),
        }
    }
}

/// Eight-row groups of a Q8_0 or Q4_0 matrix, repacked where it lies.
#[derive(Clone, Copy)]
pub struct Ref32<'a> {
    groups: Groups<'a>,
    rows: usize,
    blocks: usize,
    /// Bytes of a row, for the dispatch record.
    stride: usize,
}

impl<'a> Ref32<'a> {
    /// Rows scored together. Ranges starting and ending on it waste no work.
    pub const ROWS: usize = WIDE;

    /// Repack `data`, whole rows of `stride` bytes, without a copy. The number
    /// of rows must be a multiple of `ROWS`. After an error the content is lost.
    pub fn place(
        kind: Kind,
        data: &mut [u8],
        stride: usize,
        fill: &mut impl Fill,
    ) -> Result<(), String> {
        use super::fill::place;
        match kind {
            Kind::Q8_0 => place::<BLOCK, WIDE_BYTES, _>(data, stride, fill, Wide8::checked),
            Kind::Q4_0 => place::<BLOCK4, WIDE4_BYTES, _>(data, stride, fill, Wide4::checked),
            _ => Err("not a Q8_0 or Q4_0 matrix".into()),
        }
    }

    /// The bytes `place` left behind.
    pub fn placed(kind: Kind, data: &'a [u8], stride: usize) -> Option<Self> {
        let block = match kind {
            Kind::Q8_0 => BLOCK,
            Kind::Q4_0 => BLOCK4,
            _ => return None,
        };
        let whole = stride != 0 && stride.is_multiple_of(block) && !data.is_empty();
        let group = WIDE.checked_mul(stride)?;
        (whole && data.len().is_multiple_of(group)).then(|| Self {
            groups: match kind {
                Kind::Q4_0 => Groups::Four(Wide4::slice(data)),
                _ => Groups::Eight(Wide8::slice(data)),
            },
            rows: data.len() / stride,
            blocks: stride / block,
            stride,
        })
    }

    fn kind(&self) -> Kind {
        match self.groups {
            Groups::Eight(_) => Kind::Q8_0,
            Groups::Four(_) => Kind::Q4_0,
        }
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
            crate::dispatch::record(self.kind(), path, WIDE, 1, self.stride);
            let blocks = index * self.blocks..(index + 1) * self.blocks;
            let scores = match self.groups {
                Groups::Eight(groups) => kernel_one(&groups[blocks], x),
                Groups::Four(groups) => kernel_one4(&groups[blocks], x),
            };
            for (r, score) in scores.into_iter().enumerate() {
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
        let half = WIDE / 2;
        let emit_pair = |consume: &mut dyn FnMut(usize, usize, &[f32]),
                         g0: usize,
                         x0: &Q8Tokens,
                         g1: usize,
                         x1: &Q8Tokens,
                         row_base: usize,
                         scores: &[[f32; TOKENS * 2]; WIDE / 2]|
         -> Result<(), &'static str> {
            for (r, row) in scores.iter().enumerate() {
                let abs_row = row_base + r;
                if abs_row < first || abs_row >= end {
                    continue;
                }
                let s0 = &row[..x0.count];
                if !s0.iter().all(|v| v.is_finite()) {
                    return Err("nonfinite projection");
                }
                consume(abs_row - first, g0, s0);
                let s1 = &row[TOKENS..TOKENS + x1.count];
                if !s1.iter().all(|v| v.is_finite()) {
                    return Err("nonfinite projection");
                }
                consume(abs_row - first, g1, s1);
            }
            Ok(())
        };
        // Row groups outside so one stays cached for every token group.
        for index in first / WIDE..end.div_ceil(WIDE) {
            let base = index * WIDE;
            let blocks = index * self.blocks..(index + 1) * self.blocks;
            let groups = self.groups.slice(blocks);
            let need_lo = first < base + half;
            let need_hi = end > base + half;
            let (pairs, rem) = tokens.as_chunks::<2>();
            for (p, [x0, x1]) in pairs.iter().enumerate() {
                let (g0, g1) = (2 * p, 2 * p + 1);
                crate::dispatch::record(self.kind(), path, WIDE, x0.count, self.stride);
                crate::dispatch::record(self.kind(), path, WIDE, x1.count, self.stride);
                if need_lo {
                    let scores = match groups {
                        Groups::Eight(g) => kernel_batch_4x8::<false>(g, x0.batch(), x1.batch()),
                        Groups::Four(g) => kernel_batch4_4x8::<false>(g, x0.batch(), x1.batch()),
                    };
                    emit_pair(&mut consume, g0, x0, g1, x1, base, &scores)?;
                }
                if need_hi {
                    let scores = match groups {
                        Groups::Eight(g) => kernel_batch_4x8::<true>(g, x0.batch(), x1.batch()),
                        Groups::Four(g) => kernel_batch4_4x8::<true>(g, x0.batch(), x1.batch()),
                    };
                    emit_pair(&mut consume, g0, x0, g1, x1, base + half, &scores)?;
                }
            }
            if let Some(x) = rem.first() {
                let g = tokens.len() - 1;
                crate::dispatch::record(self.kind(), path, WIDE, x.count, self.stride);
                let scores = match groups {
                    Groups::Eight(g) => kernel_batch(g, x.batch()),
                    Groups::Four(g) => kernel_batch4(g, x.batch()),
                };
                for (r, row) in scores.iter().enumerate() {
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

    fn bytes(seed: u32) -> impl FnMut() -> u8 {
        let mut state = seed;
        move || {
            state = state.wrapping_mul(1664525).wrapping_add(1013904223);
            (state >> 24) as u8
        }
    }

    const KINDS: [(Kind, usize); 2] = [(Kind::Q8_0, BLOCK), (Kind::Q4_0, BLOCK4)];

    fn weights(rows: usize, blocks: usize, width: usize) -> Vec<u8> {
        let mut data = vec![0u8; rows * blocks * width];
        data.fill_with(bytes(0x51f0a3c9));
        let scales = [0x3555u16, 0xb7af, 0x8001, 0x0000, 0x03ff, 0x0400, 0xa289];
        // The most negative weight of either format.
        let least = if width == BLOCK { 0x80 } else { 0 };
        for (i, b) in data.chunks_exact_mut(width).enumerate() {
            b[..2].copy_from_slice(&scales[i % scales.len()].to_le_bytes());
            if i % 5 == 0 {
                b[2..].fill(least);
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
        let shapes = [(8, 1), (24, 3), (16, 48)];
        for ((rows, blocks), (kind, width)) in
            shapes.into_iter().flat_map(|s| KINDS.map(|k| (s, k)))
        {
            let stride = blocks * width;
            let data = weights(rows, blocks, width);
            let mut placed = data.clone();
            Ref32::place(kind, &mut placed, stride, &mut Serial).unwrap();
            let matrix = Ref32::placed(kind, &placed, stride).unwrap();
            let xs = tokens(12, blocks);
            let want: Vec<Vec<u32>> = data
                .chunks_exact(stride)
                .map(|w| {
                    let dot = |x: &Packed32| x.dot(kind, w).unwrap().to_bits();
                    xs.iter().map(dot).collect()
                })
                .collect();
            for (first, count) in [(0, rows), (0, 0), (0, 3), (3, rows - 3), (5, 2), (rows, 0)] {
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
            let next_four = Q8Tokens::new(&xs[4..8]).unwrap();
            let groups: Vec<Wide8> = match matrix.groups {
                Groups::Eight(groups) => groups[..blocks].to_vec(),
                Groups::Four(groups) => groups[..blocks].iter().map(Wide4::expand).collect(),
            };
            let got = reference_batch(&groups, four.batch());
            for (row, want) in got.iter().zip(&want) {
                assert_eq!(row.map(f32::to_bits), want[..4]);
            }
            let lo8 = reference_batch_4x8::<false>(&groups, four.batch(), next_four.batch());
            let hi8 = reference_batch_4x8::<true>(&groups, four.batch(), next_four.batch());
            for (row, want) in lo8.iter().chain(&hi8).zip(&want) {
                assert_eq!(row.map(f32::to_bits), want[..8]);
            }
            if let Groups::Four(groups4) = matrix.groups {
                let g4 = &groups4[..blocks];
                let got4 = reference_batch4(g4, four.batch());
                for (row, want) in got4.iter().zip(&want) {
                    assert_eq!(row.map(f32::to_bits), want[..4]);
                }
                let lo4 = reference_batch4_4x8::<false>(g4, four.batch(), next_four.batch());
                let hi4 = reference_batch4_4x8::<true>(g4, four.batch(), next_four.batch());
                for (row, want) in lo4.iter().chain(&hi4).zip(&want) {
                    assert_eq!(row.map(f32::to_bits), want[..8]);
                }
            }
            let Form::One(one) = Q8Tokens::single(&xs[1]).unwrap().form else {
                panic!()
            };
            let mut got = vec![reference_one(&groups, &one)];
            if let Groups::Four(groups) = matrix.groups {
                got.push(reference_one4(&groups[..blocks], &one));
                let mut fast = vec![Wide8::ZERO; blocks];
                expand(&groups[..blocks], &mut fast);
                for (a, b) in fast.iter().zip(groups) {
                    assert!((a.d, a.w) == (b.expand().d, b.expand().w));
                }
            }
            for got in got {
                for (v, want) in got.iter().zip(&want) {
                    assert_eq!(v.to_bits(), want[1]);
                }
            }
        }
    }

    #[test]
    fn bad_shapes_and_scales_are_refused() {
        for (kind, width) in KINDS {
            let mut data = weights(9, 1, width);
            assert!(Ref32::place(kind, &mut data, width, &mut Serial).is_err());
            assert!(Ref32::placed(kind, &data, width).is_none());
            let mut data = weights(8, 2, width);
            data[3 * 2 * width + width..][..2].copy_from_slice(&0x7c00u16.to_le_bytes());
            assert!(Ref32::place(kind, &mut data, 2 * width, &mut Serial).is_err());
            let mut data = weights(8, 2, width);
            assert!(Ref32::place(Kind::Q5_0, &mut data, 2 * width, &mut Serial).is_err());
            assert!(Ref32::placed(Kind::Q5_0, &data, 2 * width).is_none());
            Ref32::place(kind, &mut data, 2 * width, &mut Serial).unwrap();
            let matrix = Ref32::placed(kind, &data, 2 * width).unwrap();
            let narrow = tokens(1, 1);
            let group = [Q8Tokens::new(&narrow).unwrap()];
            assert!(matrix.dot_rows(&group, 0, 8, |_, _, _| {}).is_err());
            assert!(matrix.dot_rows(&[], 0, 8, |_, _, _| {}).is_err());
            let one = Q8Tokens::single(&tokens(1, 2)[0]).unwrap();
            assert!(matrix.dot_one(&one, 1, 8, |_, _| {}).is_err());
        }
        assert!(Q8Tokens::new(&[]).is_err());
    }
}
