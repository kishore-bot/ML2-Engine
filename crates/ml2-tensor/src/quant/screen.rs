//! A cheap first pass over a Q6_K output matrix for greedy decoding.
//!
//! Scoring every vocabulary row reads the whole output matrix per token, a
//! fifth of a small model. A [`Q6kScreen`] holds only the top four bits of
//! each weight with the block and sub-block scales, 70% of the bytes. One pass
//! over it gives every row an estimate, and a row whose estimate lies too far
//! below a known score cannot win. The caller scores the few rows that are
//! left from the original bytes, so the winner and its score are those of a
//! full pass.
//!
//! The limit is proven, not statistical. Let `x` be the quantized activation
//! that every kernel reads, `|.|` the Euclidean norm and `u = 2^-24`.
//! - Write a weight as `c + e`, where `c` is the center of the four values
//!   that share its top four bits. The true score is `c * x + e * x`, and
//!   `|e * x| <= |e| |x|` by Cauchy-Schwarz.
//! - The full pass and the estimate both round. Each sums `n` blocks in at
//!   most `n + 8` rounded steps, so each is off by at most
//!   `g = (n + 8) u / (1 - (n + 8) u)` times the sum of the magnitudes it
//!   adds. A lane adds six-bit values up to 63 and a centering of at most 32
//!   times the activations, so that sum is at most `95 * |s| |x|` with `s` the
//!   scale of each column, again by Cauchy-Schwarz.
//!
//! The rounded score is therefore at most the estimate plus
//! `(|e| + 2 * 95 * g * |s|) |x|`. `margins` holds the factor of `|x|` per row,
//! rounded up. `TINY` covers products too small for a normal float, and
//! `token` refuses activations with which a sum could overflow.
use super::fill::Fill;
use super::packed::{Block, PackedK, arm_reference};
use crate::cpu::decode_half;
use std::sync::atomic::{AtomicU32, Ordering::Relaxed};

const WIDE: usize = 8;
const BLOCK: usize = 210;
/// More than `2 * 95`, for the products of the small terms.
const ROUNDING: f64 = 200.;
/// Factor above one that covers rounding a margin and applying it.
const UP: f64 = 1. + 1e-6;
/// Underflow adds at most `2^-118` per block.
const TINY: f32 = 1e-30;
const MAX_BLOCKS: usize = 4096;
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

/// `4 |e|^2` and `|s|^2` of one GGUF block, without its block scale.
fn energies(b: &[u8; BLOCK]) -> (u64, u64) {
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
    (dropped, scales)
}

/// One token's activation in the form the first pass reads.
pub struct ScreenToken<'a> {
    blocks: &'a [Block],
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

fn dotprod() -> bool {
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

/// The top bits of every row of a Q6_K matrix.
pub struct Q6kScreen {
    groups: Vec<Coarse>,
    /// Per row, what the full score can exceed the estimate by, over `|x|`.
    margins: Vec<f32>,
    /// The largest margin.
    widest: f32,
    blocks: usize,
}

impl Q6kScreen {
    /// Rows estimated together.
    pub const ROWS: usize = WIDE;

    /// Heap bytes, including zero rows that pad the last group.
    pub fn required(rows: usize, stride: usize) -> Option<usize> {
        if rows == 0 || stride == 0 || !stride.is_multiple_of(BLOCK) {
            return None;
        }
        let groups = rows.div_ceil(WIDE);
        let bytes = groups
            .checked_mul(stride / BLOCK)?
            .checked_mul(size_of::<Coarse>())?
            .checked_add(groups.checked_mul(WIDE * size_of::<f32>())?)?;
        (bytes <= isize::MAX as usize).then_some(bytes)
    }

    pub fn bytes(&self) -> usize {
        self.groups.len() * size_of::<Coarse>() + self.margins.len() * size_of::<f32>()
    }

    /// Fails for rows the proof does not cover, such as nonfinite scales.
    pub fn new_with(data: &[u8], stride: usize, fill: &mut impl Fill) -> Result<Self, String> {
        if stride == 0 || !data.len().is_multiple_of(stride) {
            return Err("invalid Q6_K matrix length".into());
        }
        let rows = data.len() / stride;
        Self::required(rows, stride).ok_or("invalid Q6_K matrix dimensions")?;
        let blocks = stride / BLOCK;
        if blocks > MAX_BLOCKS {
            return Err("Q6_K rows too long for a first pass".into());
        }
        let block = |row: usize, i: usize| -> &[u8; BLOCK] {
            if row < rows {
                data[row * stride + i * BLOCK..].first_chunk().unwrap()
            } else {
                &[0u8; BLOCK]
            }
        };
        let steps = (blocks + 8) as f64 * f64::from(f32::EPSILON) / 2.;
        let rounding = ROUNDING * steps / (1. - steps);
        let margin = |row: usize| -> Result<f32, String> {
            let (mut dropped, mut scales) = (0f64, 0f64);
            for i in 0..blocks {
                let b = block(row, i);
                let d = f64::from(decode_half([b[208], b[209]]));
                let (e, s) = energies(b);
                dropped += d * d * e as f64;
                scales += d * d * s as f64;
            }
            let margin = ((dropped.sqrt() / 2. + rounding * scales.sqrt()) * UP) as f32;
            if margin.is_finite() {
                Ok(margin)
            } else {
                Err("nonfinite Q6_K scale".into())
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
            Ok(Coarse::pack(std::array::from_fn(|r| block(first + r, i))))
        })?;
        let margins: Vec<f32> = margins
            .into_iter()
            .map(|v| f32::from_bits(v.into_inner()))
            .collect();
        Ok(Self {
            groups,
            widest: margins.iter().copied().fold(0., f32::max),
            margins,
            blocks,
        })
    }

    /// `None` when the proof does not cover the activation.
    pub fn token<'a>(&self, x: &'a PackedK) -> Option<ScreenToken<'a>> {
        let blocks = x.blocks();
        let square: f64 = blocks
            .iter()
            .map(|b| {
                let sum: i32 = b.values.iter().map(|&v| i32::from(v) * i32::from(v)).sum();
                f64::from(b.scale) * f64::from(b.scale) * f64::from(sum)
            })
            .sum();
        let norm = (square.sqrt() * UP) as f32;
        // Written so that NaN is refused as well.
        let covered = blocks.len() == self.blocks
            && blocks.iter().all(|b| b.scale.abs() < LARGE)
            && self.widest * norm < LARGE;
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
        for (i, part) in out.chunks_mut(WIDE).enumerate() {
            crate::dispatch::record(
                crate::gguf::Kind::Q6K,
                if dotprod() {
                    "sdot_screen_q6"
                } else {
                    "scalar_screen_q6"
                },
                WIDE,
                1,
                self.blocks * size_of::<Coarse>() / WIDE,
            );
            let index = first / WIDE + i;
            let scores = kernel(&self.groups[index * self.blocks..][..self.blocks], x.blocks);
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
}

#[cfg(test)]
mod tests {
    use super::super::fill::Serial;
    use super::*;
    use crate::gguf::Kind;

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

    fn hidden(blocks: usize, seed: &mut u64) -> Vec<f32> {
        (0..blocks * 256)
            .map(|_| (noise(seed) % 2001) as f32 / 1000. - 1.)
            .collect()
    }

    /// Checks the bound of every row, and that the kernel is the reference.
    /// Returns the smallest part of a margin that a row left unused.
    fn check(data: &[u8], stride: usize, x: &[f32]) -> f64 {
        let screen = Q6kScreen::new_with(data, stride, &mut Serial).unwrap();
        let packed = PackedK::new(x).unwrap();
        let token = screen.token(&packed).unwrap();
        let mut out = vec![0.; data.len() / stride];
        screen.estimate(&token, 0, &mut out).unwrap();
        for (index, groups) in screen.groups.chunks(screen.blocks).enumerate() {
            let want = reference(groups, token.blocks).map(f32::to_bits);
            assert_eq!(kernel(groups, token.blocks).map(f32::to_bits), want);
            for (got, want) in out[index * WIDE..].iter().zip(want) {
                assert_eq!(got.to_bits(), want);
            }
        }
        let mut spare = f64::INFINITY;
        for (r, row) in data.chunks_exact(stride).enumerate() {
            let exact = packed.dot(Kind::Q6K, row).unwrap();
            let kept = screen.reaching(&token, &out, exact).any(|i| i == r);
            assert!(kept, "row {r}: {exact} above {}", out[r]);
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
                    check(&data, blocks * BLOCK, &x);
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
                tightest = tightest.min(check(&data, stride, &e));
                // Along the row itself, as after training.
                check(&data, stride, &w);
            }
        }
        assert!((0. ..0.05).contains(&tightest), "{tightest}");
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
                    check(&data, BLOCK, &[value; 256]);
                }
            }
        }
    }

    #[test]
    fn rejects_what_the_proof_does_not_cover() {
        let mut data = matrix(8, 1, false, &mut 77);
        assert!(Q6kScreen::new_with(&data[1..], BLOCK, &mut Serial).is_err());
        assert!(Q6kScreen::required(0, BLOCK).is_none());
        let screen = Q6kScreen::new_with(&data, BLOCK, &mut Serial).unwrap();
        assert_eq!(Some(screen.bytes()), Q6kScreen::required(8, BLOCK));
        let packed = PackedK::new(&[1.; 256]).unwrap();
        let token = screen.token(&packed).unwrap();
        assert!(screen.estimate(&token, 1, &mut [0.; 1]).is_err());
        assert!(screen.estimate(&token, 8, &mut [0.; 1]).is_err());
        let packed = PackedK::new(&[1.; 512]).unwrap();
        assert!(screen.token(&packed).is_none());
        let packed = PackedK::new(&[1e35; 256]).unwrap();
        assert!(screen.token(&packed).is_none());
        data[208..210].copy_from_slice(&0x7c00u16.to_le_bytes());
        assert!(Q6kScreen::new_with(&data, BLOCK, &mut Serial).is_err());
    }
}
