//! A cheap first pass over a Q6_K or Q8_0 output matrix for greedy decoding.
//!
//! Scoring every vocabulary row reads the whole output matrix per token, a
//! fifth of a small model. A [`HeadScreen`] holds only the top four bits of
//! each weight with the scales, 70% of the bytes of Q6_K and 53% of Q8_0. One pass
//! over it gives every row an estimate, and a row whose estimate lies too far
//! below a known score cannot win. The caller scores the few rows that are
//! left from the original bytes, so the winner and its score are those of a
//! full pass.
//!
//! The limit is proven, not statistical. Let `x` be the quantized activation
//! that every kernel reads, `|.|` the Euclidean norm and `u = 2^-24`.
//! - Write a weight as `c + e`, where `c` is the center of the values that
//!   share its top four bits, four in Q6_K and sixteen in Q8_0. The true score is `c * x + e * x`, and
//!   `|e * x| <= |e| |x|` by Cauchy-Schwarz.
//! - The full pass and the estimate both round. Each sums `n` blocks in at
//!   most `n + 8` rounded steps, so each is off by at most
//!   `g = (n + 8) u / (1 - (n + 8) u)` times the sum of the magnitudes it
//!   adds. A lane adds six-bit values up to 63 and a centering of at most 32
//!   times the activations, so that sum is at most `95 * |s| |x|` with `s` the
//!   scale of each column, again by Cauchy-Schwarz. A Q8_0 block sums exactly
//!   in integers of at most 128 times the activations, so there it is at most
//!   `128 * |s| |x|`.
//!
//! The rounded score is therefore at most the estimate plus
//! `(|e| + 2 * 128 * g * |s|) |x|`. `margins` holds the factor of `|x|` per row,
//! rounded up. `TINY` covers products too small for a normal float, and
//! `token` refuses activations with which a sum could overflow.
//!
//! The states of some models keep most of `|x|` in a few columns, always the
//! same ones, and the limit then lets thousands of rows through. `refine` adds
//! the products `e * x` of [`LEAD`] such columns to the estimate, so only the
//! other columns `x'` need Cauchy-Schwarz. A dropped part is never less than
//! half a step, so `|s| <= 2 |e|`, and with `r = 2 * 128 * g` the score is at
//! most the refined estimate plus `|e| (|x'| + 2 r |x|)`.
use super::Packed32;
use super::fill::Fill;
use super::packed::{Block, PackedK, arm_reference};
use super::screen8::{self, Block8, Coarse8};
use crate::cpu::decode_half;
use crate::gguf::Kind;
use std::sync::OnceLock;
use std::sync::atomic::{AtomicU32, Ordering::Relaxed};

pub(super) const WIDE: usize = 8;
const BLOCK: usize = 210;
/// More than `2 * 128`, for the products of the small terms.
const ROUNDING: f64 = 260.;
/// Factor above one that covers rounding a margin and applying it.
const UP: f64 = 1. + 1e-6;
/// Underflow adds at most `2^-118` per block.
const TINY: f32 = 1e-30;
const MAX_BLOCKS: usize = 4096;
/// Columns that `refine` scores exactly.
const LEAD: usize = 16;
/// Limit of the activation scales and of every margin. The magnitudes a row
/// adds stay below a million times its margin.
const LARGE: f32 = 1e30;

/// One 256-column block of eight rows.
#[repr(C)]
pub(super) struct Coarse {
    pub(super) d: [f32; WIDE],
    /// [sub-block][row]
    pub(super) scales: [[i8; WIDE]; 16],
    /// [sub-block pair][four columns][four rows]: four rows of four columns.
    /// The low nibbles belong to the even sub-block, the high ones to the odd.
    pub(super) top: [[[[u8; 16]; 2]; 4]; 8],
}

const _: () = assert!(size_of::<Coarse>() == 1184);

impl Coarse {
    fn pack(rows: [&[u8; BLOCK]; WIDE]) -> Self {
        let mut out = Self {
            d: [0.; WIDE],
            scales: [[0; WIDE]; 16],
            top: [[[[0; 16]; 2]; 4]; 8],
        };
        for (r, b) in rows.into_iter().enumerate() {
            out.d[r] = decode_half([b[208], b[209]]);
            for s in 0..16 {
                out.scales[s][r] = b[192 + s] as i8;
            }
            for (g, quads) in out.top.iter_mut().enumerate() {
                let (tile, g4) = (g / 4, g % 4);
                let low: &[u8; 32] = b[tile * 64 + 32 * (g4 % 2)..].first_chunk().unwrap();
                let high: &[u8; 32] = b[128 + tile * 32..].first_chunk().unwrap();
                let (down, field) = (4 * (g4 / 2) + 2, 2 * g4);
                let top: [u8; 32] =
                    std::array::from_fn(|i| (low[i] >> down) & 3 | ((high[i] >> field) & 3) << 2);
                let both: [u8; 16] = std::array::from_fn(|i| top[i] | top[16 + i] << 4);
                for (quad, columns) in quads.iter_mut().zip(both.as_chunks::<4>().0) {
                    quad[r / 4][4 * (r % 4)..][..4].copy_from_slice(columns);
                }
            }
        }
        out
    }
}

/// `4 |e|^2` and `|s|^2` of one GGUF block.
fn energies(b: &[u8; BLOCK]) -> (f64, f64) {
    let (mut dropped, mut scales) = (0u64, 0u64);
    for s in 0..16 {
        let (g, half) = (s / 2, s % 2);
        let low: &[u8; 16] = b[g / 4 * 64 + 32 * (g % 2) + 16 * half..]
            .first_chunk()
            .unwrap();
        let down = 4 * (g % 4 / 2);
        // Twice the distance to the center of four values: 3, 1, 1 or 3.
        let sum: u32 = low
            .iter()
            .map(|v| {
                let e = 2 * i32::from((v >> down) & 3) - 3;
                (e * e) as u32
            })
            .sum();
        let scale = i64::from(b[192 + s] as i8);
        let square = (scale * scale) as u64;
        dropped += square * u64::from(sum);
        scales += 16 * square;
    }
    let d = f64::from(decode_half([b[208], b[209]]));
    (d * d * dropped as f64, d * d * scales as f64)
}

/// What the first pass drops from column `col` of a row, exact as a float.
fn dropped(row: &[u8], col: usize) -> f32 {
    let b = &row[col / 256 * BLOCK..][..BLOCK];
    let (group, col) = (col % 256 / 32, col % 256);
    let low = b[group / 4 * 64 + 32 * (group % 2) + col % 32] >> (4 * (group % 4 / 2)) & 3;
    let scale = decode_half([b[208], b[209]]) * f32::from(b[192 + col / 16] as i8);
    scale * (f32::from(low) - 1.5)
}

/// One token's activation as the full pass reads it.
pub enum HeadActivation {
    K(PackedK),
    Eight(Packed32),
}

impl HeadActivation {
    pub fn new(kind: Kind, x: &[f32]) -> Result<Self, &'static str> {
        match kind {
            Kind::Q6K => PackedK::new(x).map(Self::K),
            Kind::Q8_0 => Packed32::new(x).map(Self::Eight),
            _ => Err("no first pass for this format"),
        }
    }

    /// Values and scale of each 32-column block, for a device that computes
    /// part of the estimates. Empty for Q6_K.
    pub fn blocks(&self) -> impl ExactSizeIterator<Item = (&[u8; 32], f32)> {
        let bytes: &[u8] = match self {
            Self::K(_) => &[],
            Self::Eight(x) => &x.0,
        };
        let blocks = bytes.as_chunks::<{ screen8::BLOCK }>().0.iter();
        blocks.map(|b| (b.last_chunk().unwrap(), decode_half([b[0], b[1]])))
    }

    /// The score that a full pass gives `row`.
    pub fn score(&self, row: &[u8]) -> Result<f32, &'static str> {
        let mut score = f32::NAN;
        match self {
            Self::K(x) => x.dot_rows(Kind::Q6K, row, row.len(), |_, v| score = v),
            Self::Eight(x) => x.dot_rows(Kind::Q8_0, row, row.len(), |_, v| score = v),
        }?;
        Ok(score)
    }
}

enum Blocks<'a> {
    Q6(&'a [Block]),
    Q8(Vec<Block8>),
}

impl Blocks<'_> {
    fn len(&self) -> usize {
        match self {
            Self::Q6(b) => b.len(),
            Self::Q8(b) => b.len(),
        }
    }

    fn columns(&self) -> usize {
        match self {
            Self::Q6(b) => 256 * b.len(),
            Self::Q8(b) => 32 * b.len(),
        }
    }

    /// The activation of one column, exact.
    fn value(&self, col: usize) -> f64 {
        let (scale, value) = match self {
            Self::Q6(b) => (b[col / 256].scale, b[col / 256].values[col % 256]),
            Self::Q8(b) => (2. * b[col / 32].half, b[col / 32].values[col % 32]),
        };
        f64::from(scale) * f64::from(value)
    }
}

/// One token's activation in the form the first pass reads.
pub struct ScreenToken<'a> {
    blocks: Blocks<'a>,
    /// `|x|`, rounded up.
    norm: f32,
}

/// Estimates of eight rows.
fn reference(groups: &[Coarse], x: &[Block]) -> [f32; WIDE] {
    let mut out = [0f32; WIDE];
    for (w, a) in groups.iter().zip(x) {
        for (r, out) in out.iter_mut().enumerate() {
            let (mut sum, mut offset) = (0i32, 0i32);
            for s in 0..16 {
                let mut dot = 0i32;
                for i in 0..16 {
                    let both = w.top[s / 2][i / 4][r / 4][4 * (r % 4) + i % 4];
                    dot += i32::from(both >> (4 * (s % 2)) & 15) * i32::from(a.values[16 * s + i]);
                }
                let scale = i32::from(w.scales[s][r]);
                sum += scale * dot;
                offset += scale * i32::from(a.halves[s]);
            }
            // Twice the centered weight is 8 * top - 61. At most 8 * 2^26 and
            // 61 * 2^22, so the difference stays below 2^31.
            let total = 8 * sum - 61 * offset;
            *out = (w.d[r] * (a.scale * 0.5)).mul_add(total as f32, *out);
        }
    }
    out
}

fn kernel(groups: &[Coarse], x: &[Block]) -> [f32; WIDE] {
    #[cfg(all(target_arch = "aarch64", target_endian = "little"))]
    if dotprod() {
        // SAFETY: NEON and DOTPROD were detected. All loads cover whole arrays.
        return unsafe { super::arm::screen::coarse_8x1(groups, x) };
    }
    reference(groups, x)
}

pub(super) fn dotprod() -> bool {
    cfg!(all(target_arch = "aarch64", target_endian = "little"))
        && crate::arm_isa::capabilities().neon
        && crate::arm_isa::capabilities().dotprod
}

/// Whether greedy decoding uses the first pass: on Android with its kernel.
/// `ML2_HEAD_SCREEN=0` or `1` overrides it.
pub fn head_screen_enabled() -> bool {
    static FLAG: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *FLAG.get_or_init(|| {
        !arm_reference()
            && match std::env::var_os("ML2_HEAD_SCREEN") {
                Some(v) => v == "1",
                None => cfg!(target_os = "android") && dotprod(),
            }
    })
}

enum Groups {
    Q6(Vec<Coarse>),
    Q8(Vec<Coarse8>),
}

/// The dropped parts of a few columns, for `refine`.
struct Lead {
    columns: [usize; LEAD],
    /// [row]
    parts: Vec<[f32; LEAD]>,
}

/// The top bits of every row of a Q6_K or Q8_0 matrix.
pub struct HeadScreen {
    groups: Groups,
    /// Per row, what the full score can exceed the estimate by, over `|x|`.
    margins: Vec<f32>,
    /// The largest margin.
    widest: f32,
    blocks: usize,
    /// Made when a token first needs it.
    lead: OnceLock<Lead>,
}

/// `2 * 128 * g` of the module text, rounded up.
fn rounding(blocks: usize) -> f64 {
    let steps = (blocks + 8) as f64 * f64::from(f32::EPSILON) / 2.;
    ROUNDING * steps / (1. - steps)
}

/// Groups of eight rows of `B`-byte blocks and the margin of every row.
fn build<const B: usize, G: Send>(
    data: &[u8],
    stride: usize,
    fill: &mut impl Fill,
    pack: impl Fn([&[u8; B]; WIDE]) -> G + Sync,
    energies: impl Fn(&[u8; B]) -> (f64, f64) + Sync,
) -> Result<(Vec<G>, Vec<f32>), String> {
    let (rows, blocks) = (data.len() / stride, stride / B);
    let block = |row: usize, i: usize| -> &[u8; B] {
        if row < rows {
            data[row * stride + i * B..].first_chunk().unwrap()
        } else {
            &[0u8; B]
        }
    };
    let rounding = rounding(blocks);
    let margin = |row: usize| -> Result<f32, String> {
        let (mut dropped, mut scales) = (0f64, 0f64);
        for i in 0..blocks {
            let (e, s) = energies(block(row, i));
            dropped += e;
            scales += s;
        }
        let margin = ((dropped.sqrt() / 2. + rounding * scales.sqrt()) * UP) as f32;
        if margin.is_finite() {
            Ok(margin)
        } else {
            Err("nonfinite output scale".into())
        }
    };
    let groups = rows.div_ceil(WIDE);
    let margins: Vec<AtomicU32> = (0..groups * WIDE).map(|_| AtomicU32::new(0)).collect();
    let groups = super::fill::collect(groups * blocks, blocks, fill, |at| {
        let (first, i) = (at / blocks * WIDE, at % blocks);
        if i == 0 {
            // Also brings the rows into the cache for the blocks to come.
            for (r, slot) in margins[first..][..WIDE].iter().enumerate() {
                slot.store(margin(first + r)?.to_bits(), Relaxed);
            }
        }
        Ok(pack(std::array::from_fn(|r| block(first + r, i))))
    })?;
    let margins = margins
        .into_iter()
        .map(|v| f32::from_bits(v.into_inner()))
        .collect();
    Ok((groups, margins))
}

impl HeadScreen {
    /// Rows estimated together.
    pub const ROWS: usize = WIDE;

    /// Bytes of a file block and of a group of eight, if `kind` has a first pass.
    fn sizes(kind: Kind) -> Option<(usize, usize)> {
        match kind {
            Kind::Q6K => Some((BLOCK, size_of::<Coarse>())),
            Kind::Q8_0 => Some((screen8::BLOCK, size_of::<Coarse8>())),
            _ => None,
        }
    }

    /// The most heap bytes in use, including zero rows that pad the last group.
    pub fn required(kind: Kind, rows: usize, stride: usize) -> Option<usize> {
        let (block, group) = Self::sizes(kind)?;
        if rows == 0 || stride == 0 || !stride.is_multiple_of(block) {
            return None;
        }
        let groups = rows.div_ceil(WIDE);
        let bytes = groups
            .checked_mul(stride / block)?
            .checked_mul(group)?
            .checked_add(groups.checked_mul(WIDE * size_of::<f32>())?)?
            .checked_add(rows.checked_mul(size_of::<[f32; LEAD]>())?)?;
        (bytes <= isize::MAX as usize).then_some(bytes)
    }

    pub fn bytes(&self) -> usize {
        let groups = match &self.groups {
            Groups::Q6(g) => size_of_val(&**g),
            Groups::Q8(g) => size_of_val(&**g),
        };
        let lead = self.lead.get().map_or(0, |l| size_of_val(&*l.parts));
        groups + size_of_val(&*self.margins) + lead
    }

    /// The format of the matrix and its groups of eight rows, as `Coarse` or
    /// `Coarse8` hold them.
    pub fn groups(&self) -> (Kind, &[u8]) {
        let (kind, first, bytes): (_, *const u8, _) = match &self.groups {
            Groups::Q6(g) => (Kind::Q6K, g.as_ptr().cast(), size_of_val(&**g)),
            Groups::Q8(g) => (Kind::Q8_0, g.as_ptr().cast(), size_of_val(&**g)),
        };
        // SAFETY: Both consist of plain numbers, without padding.
        (kind, unsafe { std::slice::from_raw_parts(first, bytes) })
    }

    /// Fails for rows the proof does not cover, such as nonfinite scales.
    pub fn new_with(
        kind: Kind,
        data: &[u8],
        stride: usize,
        fill: &mut impl Fill,
    ) -> Result<Self, String> {
        if stride == 0 || !data.len().is_multiple_of(stride) {
            return Err("invalid output matrix length".into());
        }
        let (block, _) = Self::sizes(kind).ok_or("no first pass for this format")?;
        Self::required(kind, data.len() / stride, stride)
            .ok_or("invalid output matrix dimensions")?;
        let blocks = stride / block;
        if blocks > MAX_BLOCKS {
            return Err("output rows too long for a first pass".into());
        }
        let (groups, margins) = if kind == Kind::Q6K {
            let (g, m) = build(data, stride, fill, Coarse::pack, energies)?;
            (Groups::Q6(g), m)
        } else {
            let (g, m) = build(data, stride, fill, Coarse8::pack, screen8::energies)?;
            (Groups::Q8(g), m)
        };
        Ok(Self {
            groups,
            widest: margins.iter().copied().fold(0., f32::max),
            margins,
            blocks,
            lead: OnceLock::new(),
        })
    }

    /// `None` when the proof does not cover the activation.
    pub fn token<'a>(&self, x: &'a HeadActivation) -> Option<ScreenToken<'a>> {
        let (blocks, square) = match (&self.groups, x) {
            (Groups::Q6(_), HeadActivation::K(x)) => {
                let blocks = x.blocks();
                // Written so that NaN is refused as well.
                if !blocks.iter().all(|b| b.scale.abs() < LARGE) {
                    return None;
                }
                let square = blocks.iter().map(|b| {
                    let sum: i32 = b.values.iter().map(|&v| i32::from(v) * i32::from(v)).sum();
                    f64::from(b.scale) * f64::from(b.scale) * f64::from(sum)
                });
                (Blocks::Q6(blocks), square.sum())
            }
            // These scales are finite halves.
            (Groups::Q8(_), HeadActivation::Eight(x)) => {
                let (blocks, square) = screen8::token(x);
                (Blocks::Q8(blocks), square)
            }
            _ => return None,
        };
        let norm = (square.sqrt() * UP) as f32;
        let covered = blocks.len() == self.blocks && self.widest * norm < LARGE;
        covered.then_some(ScreenToken { blocks, norm })
    }

    /// Writes the estimates of the rows from `first`, a multiple of `ROWS`.
    pub fn estimate(
        &self,
        x: &ScreenToken,
        first: usize,
        out: &mut [f32],
    ) -> Result<(), &'static str> {
        if x.blocks.len() != self.blocks
            || !first.is_multiple_of(WIDE)
            || first > self.margins.len()
            || out.len() > self.margins.len() - first
        {
            return Err("invalid first pass");
        }
        let record = |kind, sdot, scalar, group: usize| {
            let path = if dotprod() { sdot } else { scalar };
            crate::dispatch::record(kind, path, WIDE, 1, self.blocks * group / WIDE);
        };
        for (i, part) in out.chunks_mut(WIDE).enumerate() {
            let at = (first / WIDE + i) * self.blocks;
            let scores = match (&self.groups, &x.blocks) {
                (Groups::Q6(g), Blocks::Q6(x)) => {
                    record(
                        Kind::Q6K,
                        "sdot_screen_q6",
                        "scalar_screen_q6",
                        size_of::<Coarse>(),
                    );
                    kernel(&g[at..][..self.blocks], x)
                }
                (Groups::Q8(g), Blocks::Q8(x)) => {
                    record(
                        Kind::Q8_0,
                        "sdot_screen_q8",
                        "scalar_screen_q8",
                        size_of::<Coarse8>(),
                    );
                    screen8::kernel(&g[at..][..self.blocks], x)
                }
                _ => return Err("invalid first pass"),
            };
            part.copy_from_slice(&scores[..part.len()]);
        }
        Ok(())
    }

    /// The rows whose full score can reach `least`, in order. `estimates` are
    /// those of all rows from the first one.
    pub fn reaching<'a>(
        &'a self,
        x: &ScreenToken,
        estimates: &'a [f32],
        least: f32,
    ) -> impl Iterator<Item = usize> + 'a {
        let norm = x.norm;
        estimates
            .iter()
            .zip(&self.margins)
            .enumerate()
            .filter(move |&(_, (&estimate, &margin))| {
                // `UP` in both factors exceeds the rounding of these steps.
                margin * norm + TINY >= least - estimate
            })
            .map(|(row, _)| row)
    }

    /// The columns that weigh most in `x`, with their dropped parts.
    fn lead(
        &self,
        data: &[u8],
        stride: usize,
        x: &Blocks,
        fill: &mut impl Fill,
    ) -> Result<Lead, String> {
        let mut order: Vec<usize> = (0..x.columns()).collect();
        order.select_nth_unstable_by(LEAD - 1, |&a, &b| {
            x.value(b).abs().total_cmp(&x.value(a).abs())
        });
        let mut columns = *order.first_chunk::<LEAD>().unwrap();
        columns.sort_unstable();
        let part = match &self.groups {
            Groups::Q6(_) => dropped,
            Groups::Q8(_) => screen8::dropped,
        };
        let parts = super::fill::collect(data.len() / stride, 1, fill, |row| {
            let row = &data[row * stride..][..stride];
            Ok(columns.map(|col| part(row, col)))
        })?;
        Ok(Lead { columns, parts })
    }

    /// Keeps the rows of `left` that can still reach `least` under the tighter
    /// limit. `data` is the matrix given to `new_with`, `left` holds rows of
    /// `reaching` and `estimates` belong to all rows.
    pub fn refine(
        &self,
        data: &[u8],
        x: &ScreenToken,
        estimates: &[f32],
        least: f32,
        fill: &mut impl Fill,
        left: &mut Vec<(u32, f32)>,
    ) -> Result<(), String> {
        let rows = estimates.len();
        if rows == 0
            || !data.len().is_multiple_of(rows)
            || rows.next_multiple_of(WIDE) != self.margins.len()
            || x.blocks.len() != self.blocks
        {
            return Err("invalid first pass".into());
        }
        let lead = match self.lead.get() {
            Some(lead) => lead,
            None => {
                let lead = self.lead(data, data.len() / rows, &x.blocks, fill)?;
                self.lead.get_or_init(|| lead)
            }
        };
        let values = lead.columns.map(|col| x.blocks.value(col));
        let (mut rest, mut all) = (0f64, 0f64);
        for col in 0..x.blocks.columns() {
            let square = x.blocks.value(col) * x.blocks.value(col);
            all += square;
            if lead.columns.binary_search(&col).is_err() {
                rest += square;
            }
        }
        let norm = (rest.sqrt() + 2. * rounding(self.blocks) * all.sqrt()) * UP;
        left.retain(|&(row, _)| {
            let row = row as usize;
            // Every product is exact, and the sum rounds far below `UP`.
            let parts = lead.parts[row].iter().zip(&values);
            let known: f64 = parts.map(|(&e, x)| f64::from(e) * x).sum();
            let short = f64::from(least) - f64::from(estimates[row]) - known;
            f64::from(self.margins[row]) * norm + f64::from(TINY) >= short
        });
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::super::fill::Serial;
    use super::*;

    fn noise(seed: &mut u64) -> u64 {
        *seed ^= *seed << 13;
        *seed ^= *seed >> 7;
        *seed ^= *seed << 17;
        *seed
    }

    fn set(b: &mut [u8; BLOCK], col: usize, q: u8) {
        let (group, pos) = (col / 32, col % 32);
        let (tile, g) = (group / 4, group % 4);
        b[tile * 64 + 32 * (g % 2) + pos] |= (q & 15) << (4 * (g / 2));
        b[128 + tile * 32 + pos] |= (q >> 4) << (2 * g);
    }

    /// Bell-shaped columns as a quantizer makes them, or `wild`: every value,
    /// scales of both signs and very different block scales.
    fn matrix(rows: usize, blocks: usize, wild: bool, seed: &mut u64) -> Vec<u8> {
        let mut out = vec![0u8; rows * blocks * BLOCK];
        for b in out.as_chunks_mut::<BLOCK>().0 {
            for col in 0..256 {
                let sum: i32 = (0..4).map(|_| (noise(seed) % 17) as i32 - 8).sum();
                let q = if wild {
                    noise(seed) % 64
                } else {
                    (32 + sum) as u64
                };
                set(b, col, q as u8);
            }
            for s in 0..16 {
                b[192 + s] = if wild {
                    noise(seed)
                } else {
                    60 + noise(seed) % 60
                } as u8;
            }
            // 2^-10, or a random finite half of either sign.
            let d = if wild {
                ((noise(seed) % 0x7c00) | ((noise(seed) % 2) << 15)) as u16
            } else {
                0x1400
            };
            b[208..].copy_from_slice(&d.to_le_bytes());
        }
        out
    }

    /// The Q8_0 counterpart of `matrix`, with rows of `blocks * 32` columns.
    fn matrix8(rows: usize, blocks: usize, wild: bool, seed: &mut u64) -> Vec<u8> {
        let mut out = vec![0u8; rows * blocks * screen8::BLOCK];
        for b in out.as_chunks_mut::<{ screen8::BLOCK }>().0 {
            for v in &mut b[2..] {
                let sum: i32 = (0..4).map(|_| (noise(seed) % 61) as i32 - 30).sum();
                *v = if wild {
                    noise(seed) as u8
                } else {
                    sum as i8 as u8
                };
            }
            let d = if wild {
                ((noise(seed) % 0x7c00) | ((noise(seed) % 2) << 15)) as u16
            } else {
                0x1400 + (noise(seed) % 512) as u16
            };
            b[..2].copy_from_slice(&d.to_le_bytes());
        }
        out
    }

    fn hidden(blocks: usize, seed: &mut u64) -> Vec<f32> {
        (0..blocks * 256)
            .map(|_| (noise(seed) % 2001) as f32 / 1000. - 1.)
            .collect()
    }

    /// Checks the bound of every row, and that the kernel is the reference.
    /// Returns the smallest part of a margin that a row left unused.
    fn check(kind: Kind, data: &[u8], stride: usize, x: &[f32]) -> f64 {
        let screen = HeadScreen::new_with(kind, data, stride, &mut Serial).unwrap();
        let packed = HeadActivation::new(kind, x).unwrap();
        let token = screen.token(&packed).unwrap();
        let mut out = vec![0.; data.len() / stride];
        screen.estimate(&token, 0, &mut out).unwrap();
        for index in 0..out.len().div_ceil(WIDE) {
            let at = index * screen.blocks;
            let (got, want) = match (&screen.groups, &token.blocks) {
                (Groups::Q6(g), Blocks::Q6(x)) => {
                    let g = &g[at..][..screen.blocks];
                    (kernel(g, x), reference(g, x))
                }
                (Groups::Q8(g), Blocks::Q8(x)) => {
                    let g = &g[at..][..screen.blocks];
                    (screen8::kernel(g, x), screen8::reference(g, x))
                }
                _ => panic!("mixed formats"),
            };
            let want = want.map(f32::to_bits);
            assert_eq!(got.map(f32::to_bits), want);
            for (got, want) in out[index * WIDE..].iter().zip(want) {
                assert_eq!(got.to_bits(), want);
            }
        }
        let mut spare = f64::INFINITY;
        for (r, row) in data.chunks_exact(stride).enumerate() {
            let exact = packed.score(row).unwrap();
            let kept = screen.reaching(&token, &out, exact).any(|i| i == r);
            assert!(kept, "row {r}: {exact} above {}", out[r]);
            let mut left = vec![(r as u32, 0.)];
            screen
                .refine(data, &token, &out, exact, &mut Serial, &mut left)
                .unwrap();
            assert_eq!(left.len(), 1, "refined row {r}: {exact} above {}", out[r]);
            let room = f64::from(screen.margins[r]) * f64::from(token.norm);
            if room > 0. {
                spare = spare.min(1. - (f64::from(exact) - f64::from(out[r])) / room);
            }
        }
        spare
    }

    #[test]
    fn no_score_exceeds_its_bound() {
        let seed = &mut 0x9e37_79b9_7f4a_7c15;
        for wild in [false, true] {
            for (rows, blocks) in [(8, 1), (13, 2), (257, 6), (64, 16)] {
                let data = matrix(rows, blocks, wild, seed);
                for size in [1f32, 1e-20, 1e15] {
                    let mut x = hidden(blocks, seed);
                    x[5] = 40.; // An outlier column, as real hidden states have.
                    x.iter_mut().for_each(|v| *v *= size);
                    check(Kind::Q6K, &data, blocks * BLOCK, &x);
                }
                let data = matrix8(rows, 8 * blocks, wild, seed);
                // The scales of a Q8_0 activation are halves.
                for size in [1f32, 1e-6, 1e4] {
                    let mut x = hidden(blocks, seed);
                    x[5] = 40.;
                    x.iter_mut().for_each(|v| *v *= size);
                    check(Kind::Q8_0, &data, 8 * blocks * screen8::BLOCK, &x);
                }
            }
        }
    }

    /// Cauchy-Schwarz is an equality for a state along the dropped bits, so
    /// a limit even slightly too small fails here.
    #[test]
    fn a_state_along_the_dropped_bits_reaches_the_bound() {
        let seed = &mut 0x1234_5678_9abc_def1;
        let (rows, blocks) = (16, 6);
        let stride = blocks * BLOCK;
        let mut tightest = f64::INFINITY;
        for wild in [false, true] {
            let data = matrix(rows, blocks, wild, seed);
            for row in data.chunks_exact(stride) {
                let mut w = vec![0.; blocks * 256];
                super::super::decode(Kind::Q6K, row, &mut w).unwrap();
                let mut e = vec![0.; blocks * 256];
                for (b, e) in row
                    .as_chunks::<BLOCK>()
                    .0
                    .iter()
                    .zip(e.as_chunks_mut::<256>().0)
                {
                    let d = decode_half([b[208], b[209]]);
                    for (col, e) in e.iter_mut().enumerate() {
                        let g = col / 32;
                        let low = b[g / 4 * 64 + 32 * (g % 2) + col % 32] >> (4 * (g % 4 / 2));
                        *e = d * f32::from(b[192 + col / 16] as i8) * (f32::from(low & 3) - 1.5);
                    }
                }
                tightest = tightest.min(check(Kind::Q6K, &data, stride, &e));
                // Along the row itself, as after training.
                check(Kind::Q6K, &data, stride, &w);
            }
        }
        assert!((0. ..0.05).contains(&tightest), "{tightest}");
    }

    #[test]
    fn a_state_along_the_dropped_q8_bits_reaches_the_bound() {
        let seed = &mut 0x0fed_cba9_8765_4321;
        let (rows, blocks) = (16, 48);
        let stride = blocks * screen8::BLOCK;
        let mut tightest = f64::INFINITY;
        for wild in [false, true] {
            let data = matrix8(rows, blocks, wild, seed);
            for row in data.chunks_exact(stride) {
                let mut along = [Vec::new(), Vec::new()];
                for b in row.as_chunks::<{ screen8::BLOCK }>().0 {
                    let d = decode_half([b[0], b[1]]);
                    for &v in &b[2..] {
                        along[0].push(d * (f32::from(v & 15) - 7.5));
                        along[1].push(d * f32::from(v as i8));
                    }
                }
                // Block scales of an activation must fit a half.
                for x in &mut along {
                    let peak = x.iter().fold(0f32, |a, b| a.max(b.abs()));
                    x.iter_mut().for_each(|v| *v *= 1000. / peak);
                }
                // Along the dropped bits, against them, and along the row.
                tightest = tightest.min(check(Kind::Q8_0, &data, stride, &along[0]));
                let against: Vec<f32> = along[0].iter().map(|v| -v).collect();
                check(Kind::Q8_0, &data, stride, &against);
                check(Kind::Q8_0, &data, stride, &along[1]);
            }
        }
        assert!((0. ..0.05).contains(&tightest), "{tightest}");
    }

    /// Both roundings at their largest: long rows whose terms cancel.
    #[test]
    fn cancelling_q8_rows_stay_within_the_bound() {
        let blocks = 256;
        let stride = blocks * screen8::BLOCK;
        // Every weight sits at the center but for half a step, so the margin
        // is as small as it gets for these scales.
        let mut data = vec![0u8; 8 * stride];
        for (i, b) in data
            .as_chunks_mut::<{ screen8::BLOCK }>()
            .0
            .iter_mut()
            .enumerate()
        {
            let sign = if i % 2 == 0 { 0 } else { 0x8000 };
            b[..2].copy_from_slice(&((0x7bff - (i % 7) as u16) | sign).to_le_bytes());
            b[2..].fill(if i % 3 == 0 { 0x78 } else { 0x87 });
        }
        for value in [1f32, -1., 0.3333] {
            check(Kind::Q8_0, &data, stride, &vec![value; blocks * 32]);
        }
    }

    /// The refined limit is tight as well: a state along the dropped bits
    /// passes, and one percent more than its best score does not.
    #[test]
    fn the_refined_limit_is_tight_and_drops_rows() {
        let seed = &mut 0x0bad_cafe_1234_5678;
        for kind in [Kind::Q6K, Kind::Q8_0] {
            let (rows, columns) = (64, 1536);
            let (data, part): (_, fn(&[u8], usize) -> f32) = if kind == Kind::Q6K {
                (matrix(rows, 6, false, seed), dropped)
            } else {
                (matrix8(rows, 48, false, seed), screen8::dropped)
            };
            let stride = data.len() / rows;
            let screen = HeadScreen::new_with(kind, &data, stride, &mut Serial).unwrap();
            let plain = screen.bytes();
            let row = &data[9 * stride..][..stride];
            let along: Vec<f32> = (0..columns).map(|c| 50. * part(row, c)).collect();
            let mut heavy = along.clone();
            for c in 0..LEAD {
                heavy[c * 90 + 7] = 400. * (along[3] + 0.1);
            }
            // The first state chooses the columns.
            for (x, few) in [(&heavy, true), (&along, false)] {
                let packed = HeadActivation::new(kind, x).unwrap();
                let token = screen.token(&packed).unwrap();
                let mut out = vec![0.; rows];
                screen.estimate(&token, 0, &mut out).unwrap();
                let count = |least: f32| {
                    let all: Vec<_> = screen.reaching(&token, &out, least).collect();
                    let mut left: Vec<_> = all.iter().map(|&r| (r as u32, 0.)).collect();
                    screen
                        .refine(&data, &token, &out, least, &mut Serial, &mut left)
                        .unwrap();
                    (all.len(), left.iter().any(|&(r, _)| r == 9), left.len())
                };
                let exact = packed.score(row).unwrap();
                assert!(count(exact).1);
                let room = f64::from(screen.margins[9]) * f64::from(token.norm);
                if few {
                    // Within the plain limit, but not within the refined one.
                    let (all, own, left) = count(exact + 0.6 * room as f32);
                    assert!(all > 0 && !own && left < all, "{kind:?} {all} {left}");
                } else {
                    assert!(!count(exact + 0.06 * room as f32).1, "{kind:?}");
                }
            }
            assert_eq!(screen.bytes(), plain + rows * 4 * LEAD);
            assert_eq!(
                Some(screen.bytes()),
                HeadScreen::required(kind, rows, stride)
            );
            let packed = HeadActivation::new(kind, &along).unwrap();
            let token = screen.token(&packed).unwrap();
            let refine = |data: &[u8], estimates: &[f32]| {
                screen.refine(data, &token, estimates, 0., &mut Serial, &mut Vec::new())
            };
            assert!(refine(&data, &[]).is_err());
            assert!(refine(&data, &[0.; 8]).is_err());
            assert!(refine(&data[1..], &[0.; 64]).is_err());
        }
    }

    #[test]
    fn extreme_scales_and_inputs_do_not_overflow() {
        for fill in [0u8, 0xff] {
            for scale in [0x80u8, 0x7f] {
                let mut data = vec![fill; 8 * BLOCK];
                for b in data.as_chunks_mut::<BLOCK>().0 {
                    b[192..208].fill(scale);
                    b[208..].copy_from_slice(&0x7bffu16.to_le_bytes());
                }
                for value in [1f32, -1.] {
                    check(Kind::Q6K, &data, BLOCK, &[value; 256]);
                }
            }
        }
        for fill in [0x80u8, 0x7f, 0x0f, 0xf0] {
            for scale in [0x7bffu16, 0xfbff, 0x0001, 0] {
                let mut data = vec![fill; 8 * 8 * screen8::BLOCK];
                for b in data.as_chunks_mut::<{ screen8::BLOCK }>().0 {
                    b[..2].copy_from_slice(&scale.to_le_bytes());
                }
                for value in [8e6f32, -8e6, 1e-5, 0.] {
                    check(Kind::Q8_0, &data, 8 * screen8::BLOCK, &[value; 256]);
                }
            }
        }
    }

    #[test]
    fn rejects_what_the_proof_does_not_cover() {
        let mut data = matrix(8, 1, false, &mut 77);
        assert!(HeadScreen::new_with(Kind::Q6K, &data[1..], BLOCK, &mut Serial).is_err());
        assert!(HeadScreen::required(Kind::Q6K, 0, BLOCK).is_none());
        let screen = HeadScreen::new_with(Kind::Q6K, &data, BLOCK, &mut Serial).unwrap();
        assert_eq!(
            Some(screen.bytes() + 8 * 4 * LEAD),
            HeadScreen::required(Kind::Q6K, 8, BLOCK)
        );
        let packed = HeadActivation::new(Kind::Q6K, &[1.; 256]).unwrap();
        let token = screen.token(&packed).unwrap();
        assert!(screen.estimate(&token, 1, &mut [0.; 1]).is_err());
        assert!(screen.estimate(&token, 8, &mut [0.; 1]).is_err());
        let packed = HeadActivation::new(Kind::Q6K, &[1.; 512]).unwrap();
        assert!(screen.token(&packed).is_none());
        let packed = HeadActivation::new(Kind::Q6K, &[1e35; 256]).unwrap();
        assert!(screen.token(&packed).is_none());
        data[208..210].copy_from_slice(&0x7c00u16.to_le_bytes());
        assert!(HeadScreen::new_with(Kind::Q6K, &data, BLOCK, &mut Serial).is_err());

        let mut data = matrix8(9, 8, false, &mut 78);
        let stride = 8 * screen8::BLOCK;
        let screen = HeadScreen::new_with(Kind::Q8_0, &data, stride, &mut Serial).unwrap();
        assert_eq!(
            Some(screen.bytes() + 9 * 4 * LEAD),
            HeadScreen::required(Kind::Q8_0, 9, stride)
        );
        // An activation of the other format, or of another width.
        assert!(screen.token(&packed).is_none());
        let narrow = HeadActivation::new(Kind::Q8_0, &[1.; 32]).unwrap();
        assert!(screen.token(&narrow).is_none());
        assert!(HeadScreen::required(Kind::Q4K, 8, 144).is_none());
        assert!(HeadScreen::new_with(Kind::Q4K, &[0; 1152], 144, &mut Serial).is_err());
        data[..2].copy_from_slice(&0x7e00u16.to_le_bytes());
        assert!(HeadScreen::new_with(Kind::Q8_0, &data, stride, &mut Serial).is_err());
    }
}
