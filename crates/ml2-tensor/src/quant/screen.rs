//! A cheap first pass over a Q6_K output matrix for greedy decoding.
//!
//! Scoring every vocabulary row reads the whole output matrix per token, a
//! fifth of a small model. A [`Q6kScreen`] holds only the top two bits of each
//! weight with the block and sub-block scales, 40% of the bytes. One pass over
//! it gives every row an estimate and an upper bound. Only rows whose bound
//! reaches the exact score of the best estimate need exact scoring, normally a
//! handful, and the caller does that from the original bytes. The winner and
//! its score are then those of a full pass.
//!
//! The bound is statistical, not a proof. Write a weight as `c + e` with the
//! coarse level `c` and the dropped low bits `e`:
//! - `e` is close to uniform over 16 levels (variance 21.25) and independent
//!   between columns, so `e * x` has a standard deviation known from the scales
//!   and the energy of `x` per sub-block. The bound allows [`SIGMAS`] of them.
//! - Rows that score high do so because `x` points along the row, and it then
//!   points along `e` too. The score grows by the factor `|w|^2 / (w * c)`,
//!   kept per row. The bound allows twice that growth.
//!
//! Over 1190 hidden states of Qwen3 1.7B and LFM2 the winner never exceeded its
//! corrected estimate by more than 1.6 deviations.
use super::fill::Fill;
use super::packed::{PackedK, arm_reference};
use crate::cpu::decode_half;
use std::sync::atomic::{AtomicU32, Ordering::Relaxed};

const WIDE: usize = 8;
const BLOCK: usize = 210;
/// Deviations of the dropped bits a row may gain.
const SIGMAS: f32 = 8.;
/// Variance of a uniform integer in `-8..8`, times the unit of `energy`.
const VARIANCE: f32 = 21.25 * ENERGY as f32;
const ENERGY: i32 = 64;

/// One 256-column block of eight rows, in the order of `q6_repack::Wide6`.
#[repr(C)]
pub(super) struct Coarse {
    pub(super) d: [f32; WIDE],
    /// [sub-block][row]
    pub(super) scales: [[i8; WIDE]; 16],
    /// [128-column tile][eight-column chunk][row]: two bits of each group.
    pub(super) qh: [[[[u8; 8]; WIDE]; 4]; 2],
}

const _: () = assert!(size_of::<Coarse>() == 672);

impl Coarse {
    fn pack(rows: [&[u8; BLOCK]; WIDE]) -> Self {
        let mut out = Self {
            d: [0.; WIDE],
            scales: [[0; WIDE]; 16],
            qh: [[[[0; 8]; WIDE]; 4]; 2],
        };
        for (r, b) in rows.into_iter().enumerate() {
            out.d[r] = decode_half([b[208], b[209]]);
            for s in 0..16 {
                out.scales[s][r] = b[192 + s] as i8;
            }
            for tile in 0..2 {
                for chunk in 0..4 {
                    out.qh[tile][chunk][r].copy_from_slice(&b[128 + tile * 32 + 8 * chunk..][..8]);
                }
            }
        }
        out
    }
}

/// `|w|^2` and `w * c` of one GGUF block, without its block scale.
fn energies(b: &[u8; BLOCK]) -> (f32, f32) {
    let (mut ww, mut wc) = (0f32, 0f32);
    for g in 0..8 {
        let (tile, g4) = (g / 4, g % 4);
        let low: &[u8; 32] = b[tile * 64 + 32 * (g4 % 2)..].first_chunk().unwrap();
        let high: &[u8; 32] = b[128 + tile * 32..].first_chunk().unwrap();
        let mut w = [0i32; 32];
        let mut c = [0i32; 32];
        for i in 0..32 {
            let h = i32::from((high[i] >> (2 * g4)) & 3) * 16;
            w[i] = i32::from((low[i] >> (4 * (g4 / 2))) & 15) + h - 32;
            c[i] = h - 24;
        }
        for half in 0..2 {
            let s = f32::from(b[192 + 2 * g + half] as i8);
            let range = 16 * half..16 * half + 16;
            let (mut a, mut p) = (0i32, 0i32);
            for (w, c) in w[range.clone()].iter().zip(&c[range]) {
                a += w * w;
                p += w * c;
            }
            ww += s * s * a as f32;
            wc += s * s * p as f32;
        }
    }
    (ww, wc)
}

/// One activation block for the SDOT kernel.
#[repr(C)]
pub(super) struct Probe {
    /// [eight-column chunk]: the eight values twice.
    pub(super) act: [[i8; 16]; 32],
    pub(super) halves: [i16; 16],
    /// [sub-block]: the sum of squares over 64, rounded up.
    pub(super) energy: [u16; 16],
    pub(super) scale: f32,
}

/// One token's activation in the form the first pass reads.
pub struct ScreenToken(Vec<Probe>);

impl ScreenToken {
    pub fn new(x: &PackedK) -> Self {
        Self(
            x.blocks()
                .iter()
                .map(|a| Probe {
                    act: std::array::from_fn(|chunk| {
                        std::array::from_fn(|j| a.values[8 * chunk + j % 8])
                    }),
                    halves: a.halves,
                    energy: std::array::from_fn(|s| {
                        let sum: i32 = a.values[16 * s..][..16]
                            .iter()
                            .map(|&v| i32::from(v) * i32::from(v))
                            .sum();
                        // At most 16 * 128^2 / 64 = 4096, so 16 sub-blocks
                        // times a squared scale of 2^14 stay below 2^31.
                        ((sum + ENERGY - 1) / ENERGY) as u16
                    }),
                    scale: a.scale,
                })
                .collect(),
        )
    }
}

/// Estimate and variance, in units of `VARIANCE`, of eight rows.
fn reference(groups: &[Coarse], x: &[Probe]) -> [[f32; WIDE]; 2] {
    let mut out = [[0f32; WIDE]; 2];
    for (w, a) in groups.iter().zip(x) {
        for r in 0..WIDE {
            let (mut sum, mut spread) = (0i32, 0u32);
            for s in 0..16 {
                let scale = i32::from(w.scales[s][r]);
                let mut dot = 0i32;
                for col in 16 * s..16 * s + 16 {
                    let (group, pos) = (col / 32, col % 32);
                    let bits = w.qh[group / 4][pos / 8][r][pos % 8] >> (2 * (group % 4)) & 3;
                    dot += i32::from(bits) * i32::from(a.act[col / 8][col % 8]);
                }
                sum += scale * (16 * dot - 24 * i32::from(a.halves[s]));
                spread += (scale * scale) as u32 * u32::from(a.energy[s]);
            }
            let d = w.d[r] * a.scale;
            out[0][r] = d.mul_add(sum as f32, out[0][r]);
            out[1][r] = (d * d).mul_add(spread as f32, out[1][r]);
        }
    }
    out
}

fn kernel(groups: &[Coarse], x: &[Probe]) -> [[f32; WIDE]; 2] {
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
    /// Per row, the part of a positive estimate its bound adds.
    gains: Vec<f32>,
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
            .checked_add(groups * WIDE * size_of::<f32>())?;
        (bytes <= isize::MAX as usize).then_some(bytes)
    }

    pub fn bytes(&self) -> usize {
        self.groups.len() * size_of::<Coarse>() + self.gains.len() * size_of::<f32>()
    }

    /// Fails for rows the bound does not describe, such as nonfinite scales.
    pub fn new_with(data: &[u8], stride: usize, fill: &mut impl Fill) -> Result<Self, String> {
        if stride == 0 || !data.len().is_multiple_of(stride) {
            return Err("invalid Q6_K matrix length".into());
        }
        let rows = data.len() / stride;
        Self::required(rows, stride).ok_or("invalid Q6_K matrix dimensions")?;
        let blocks = stride / BLOCK;
        let block = |row: usize, i: usize| -> &[u8; BLOCK] {
            if row < rows {
                data[row * stride + i * BLOCK..].first_chunk().unwrap()
            } else {
                &[0u8; BLOCK]
            }
        };
        let gain = |row: usize| -> Result<f32, String> {
            let (mut ww, mut wc) = (0f32, 0f32);
            for i in 0..blocks {
                let b = block(row, i);
                let d = decode_half([b[208], b[209]]);
                let (a, p) = energies(b);
                ww += d * d * a;
                wc += d * d * p;
            }
            if ww == 0. {
                return Ok(0.);
            }
            let growth = ww / wc - 1.;
            // Rows of trained models lie between 0.05 and 0.16.
            if ww.is_finite() && wc > 0. && growth < 2. {
                Ok(2. * growth.max(0.))
            } else {
                Err("Q6_K row without a useful first pass".into())
            }
        };
        let groups = rows.div_ceil(WIDE);
        let gains: Vec<AtomicU32> = (0..groups * WIDE).map(|_| AtomicU32::new(0)).collect();
        let groups = super::fill::collect(groups * blocks, blocks, fill, |at| {
            let (first, i) = (at / blocks * WIDE, at % blocks);
            if i == 0 {
                // Also brings the rows into the cache for the blocks to come.
                for (r, slot) in gains[first..][..WIDE].iter().enumerate() {
                    slot.store(gain(first + r)?.to_bits(), Relaxed);
                }
            }
            Ok(Coarse::pack(std::array::from_fn(|r| block(first + r, i))))
        })?;
        Ok(Self {
            groups,
            gains: gains
                .into_iter()
                .map(|g| f32::from_bits(g.into_inner()))
                .collect(),
            blocks,
        })
    }

    /// Writes `[estimate, upper bound]` for the rows from `first`, which must
    /// be a multiple of `ROWS`. Returns an error for values out of range.
    pub fn estimate(
        &self,
        x: &ScreenToken,
        first: usize,
        out: &mut [[f32; 2]],
    ) -> Result<(), &'static str> {
        if x.0.len() != self.blocks
            || !first.is_multiple_of(WIDE)
            || first > self.gains.len()
            || out.len() > self.gains.len() - first
        {
            return Err("invalid first pass");
        }
        for (i, part) in out.chunks_mut(WIDE).enumerate() {
            let index = first / WIDE + i;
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
            let [scores, spreads] =
                kernel(&self.groups[index * self.blocks..][..self.blocks], &x.0);
            for (r, pair) in part.iter_mut().enumerate() {
                let score = scores[r];
                let bound = score
                    + self.gains[index * WIDE + r] * score.max(0.)
                    + SIGMAS * (VARIANCE * spreads[r]).sqrt();
                if !bound.is_finite() {
                    return Err("nonfinite first pass");
                }
                *pair = [score, bound];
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

    fn noise(seed: &mut u64) -> u64 {
        *seed ^= *seed << 13;
        *seed ^= *seed >> 7;
        *seed ^= *seed << 17;
        *seed
    }

    /// Rows with the shape a quantizer makes: bell-shaped columns scaled so
    /// the largest of each sub-block is near 31.
    fn matrix(rows: usize, blocks: usize, seed: &mut u64) -> Vec<u8> {
        let mut out = vec![0u8; rows * blocks * BLOCK];
        for b in out.as_chunks_mut::<BLOCK>().0 {
            for col in 0..256 {
                let sum: i32 = (0..4).map(|_| (noise(seed) % 17) as i32 - 8).sum();
                let q = (32 + sum) as u8;
                let (group, pos) = (col / 32, col % 32);
                let (tile, g) = (group / 4, group % 4);
                b[tile * 64 + 32 * (g % 2) + pos] |= (q & 15) << (4 * (g / 2));
                b[128 + tile * 32 + pos] |= (q >> 4) << (2 * g);
            }
            for s in 0..16 {
                b[192 + s] = (60 + noise(seed) % 60) as u8;
            }
            // 2^-10, a normal half.
            b[208..].copy_from_slice(&0x1400u16.to_le_bytes());
        }
        out
    }

    fn hidden(blocks: usize, seed: &mut u64) -> Vec<f32> {
        (0..blocks * 256)
            .map(|_| (noise(seed) % 2001) as f32 / 1000. - 1.)
            .collect()
    }

    #[test]
    fn estimates_match_the_scalar_definition_and_bound_every_row() {
        let seed = &mut 0x9e37_79b9_7f4a_7c15;
        for (rows, blocks) in [(8, 1), (13, 2), (257, 4)] {
            let data = matrix(rows, blocks, seed);
            let stride = blocks * BLOCK;
            let screen = Q6kScreen::new_with(&data, stride, &mut Serial).unwrap();
            assert_eq!(Some(screen.bytes()), Q6kScreen::required(rows, stride));
            let mut x = hidden(blocks, seed);
            x[5] = 40.; // An outlier column, as real hidden states have.
            let packed = PackedK::new(&x).unwrap();
            let token = ScreenToken::new(&packed);
            let mut out = vec![[0.; 2]; rows];
            screen.estimate(&token, 0, &mut out).unwrap();
            for (index, groups) in screen.groups.chunks(blocks).enumerate() {
                let want = reference(groups, &token.0);
                let got = kernel(groups, &token.0);
                assert_eq!(
                    got.map(|v| v.map(f32::to_bits)),
                    want.map(|v| v.map(f32::to_bits))
                );
                if index * WIDE < rows {
                    assert_eq!(out[index * WIDE][0].to_bits(), want[0][0].to_bits());
                }
            }
            for (r, row) in data.chunks_exact(stride).enumerate() {
                let exact = packed.dot(Kind::Q6K, row).unwrap();
                assert!(out[r][1] >= exact, "row {r}: {} < {exact}", out[r][1]);
                assert!(out[r][1] >= out[r][0]);
            }
            // Any aligned range gives the same values.
            if rows > 8 {
                let mut part = vec![[0.; 2]; rows - 8];
                screen.estimate(&token, 8, &mut part).unwrap();
                assert_eq!(part, out[8..]);
            }
        }
    }

    /// The case the gain exists for: a hidden state along the winning row.
    #[test]
    fn a_row_parallel_to_the_input_stays_inside_its_bound() {
        let seed = &mut 0x1234_5678_9abc_def1;
        let (rows, blocks) = (64, 8);
        let stride = blocks * BLOCK;
        let data = matrix(rows, blocks, seed);
        let screen = Q6kScreen::new_with(&data, stride, &mut Serial).unwrap();
        for winner in 0..rows {
            let mut x = vec![0.; blocks * 256];
            super::super::decode(Kind::Q6K, &data[winner * stride..][..stride], &mut x).unwrap();
            for share in [0., 0.5, 3.] {
                let x: Vec<f32> = x
                    .iter()
                    .zip(hidden(blocks, seed))
                    .map(|(w, n)| w + share * n)
                    .collect();
                let packed = PackedK::new(&x).unwrap();
                let mut out = vec![[0.; 2]; rows];
                screen
                    .estimate(&ScreenToken::new(&packed), 0, &mut out)
                    .unwrap();
                let exact = packed
                    .dot(Kind::Q6K, &data[winner * stride..][..stride])
                    .unwrap();
                assert!(out[winner][1] >= exact, "{} < {exact}", out[winner][1]);
            }
        }
    }

    #[test]
    fn extreme_scales_and_inputs_do_not_overflow() {
        let mut data = vec![0xffu8; 8 * BLOCK];
        for (r, b) in data.as_chunks_mut::<BLOCK>().0.iter_mut().enumerate() {
            if r % 2 == 0 {
                b[..192].fill(0);
            }
            b[192..208].fill(0x80);
            b[208..].copy_from_slice(&0x1400u16.to_le_bytes());
        }
        let screen = Q6kScreen::new_with(&data, BLOCK, &mut Serial).unwrap();
        for value in [1f32, -1.] {
            let token = ScreenToken::new(&PackedK::new(&[value; 256]).unwrap());
            let want = reference(&screen.groups, &token.0);
            assert_eq!(kernel(&screen.groups, &token.0), want);
            let mut out = [[0.; 2]; 8];
            screen.estimate(&token, 0, &mut out).unwrap();
            assert!(want[1].iter().all(|v| *v > 0.));
        }
    }

    #[test]
    fn rejects_bad_shapes_and_scales() {
        let mut data = matrix(8, 1, &mut 77);
        assert!(Q6kScreen::new_with(&data[1..], BLOCK, &mut Serial).is_err());
        assert!(Q6kScreen::required(0, BLOCK).is_none());
        let screen = Q6kScreen::new_with(&data, BLOCK, &mut Serial).unwrap();
        let token = ScreenToken::new(&PackedK::new(&[1.; 256]).unwrap());
        assert!(screen.estimate(&token, 1, &mut [[0.; 2]; 1]).is_err());
        assert!(screen.estimate(&token, 8, &mut [[0.; 2]; 1]).is_err());
        let wide = ScreenToken::new(&PackedK::new(&[1.; 512]).unwrap());
        assert!(screen.estimate(&wide, 0, &mut [[0.; 2]; 8]).is_err());
        data[208..210].copy_from_slice(&0x7c00u16.to_le_bytes());
        assert!(Q6kScreen::new_with(&data, BLOCK, &mut Serial).is_err());
    }
}
