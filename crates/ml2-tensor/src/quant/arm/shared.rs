//! Eight resident rows by many groups of four tokens. The rows are split into
//! registers the matrix instructions take as they are, a few blocks at a time,
//! and every token group reads that copy. What the kernels for a few groups
//! repeat per group, the split of the weights and the widening of the scales,
//! then runs once. The integers and the float steps of a row, token and block
//! stay the same and in the same order, so the scores have the same bits.
//! Q8_0 needs no split, and widening its scales once gained nothing in a prompt.
use super::super::{q4_repack, q6_repack};
use super::q6_repack::{row_scales, unpack};
use super::repack::{PAIRS, halves, minimums, six, usmmla};
use super::tile::mmla;
use std::arch::aarch64::*;

/// Token groups from which the copy pays for itself. Two groups lose a little,
/// four gain on every core tried.
pub(in crate::quant) const GROUPS: usize = 3;

/// Blocks split at a time, so that they stay in the first-level cache next to
/// the activations.
const STRIP: usize = 4;

/// Running sums of eight rows and one token group between two strips:
/// [row pair][token pair], lanes [r0t0, r0t1, r1t0, r1t1].
#[derive(Clone, Copy)]
#[repr(C, align(64))]
pub(in crate::quant) struct Sums {
    acc: [[[f32; 4]; 2]; 4],
    /// What the minimums add. Zero for Q6_K, which has none.
    offset: [[[f32; 4]; 2]; 4],
}

impl Sums {
    const ZERO: Self = Self {
        acc: [[[0.; 4]; 2]; 4],
        offset: [[[0.; 4]; 2]; 4],
    };

    /// Returns [row][token].
    fn finish(&self) -> [[f32; 4]; 8] {
        let mut out = [[0.; 4]; 8];
        let pairs = self.acc.iter().zip(&self.offset);
        for (rows, (acc, offset)) in out.as_chunks_mut::<2>().0.iter_mut().zip(pairs) {
            // SAFETY: every load and store covers one array of four lanes.
            unsafe {
                let of = |t: usize| {
                    let (acc, offset) = (vld1q_f32(acc[t].as_ptr()), vld1q_f32(offset[t].as_ptr()));
                    vreinterpretq_f64_f32(vsubq_f32(acc, offset))
                };
                let (left, right) = (of(0), of(1));
                let even = vreinterpretq_f32_f64(vzip1q_f64(left, right));
                let odd = vreinterpretq_f32_f64(vzip2q_f64(left, right));
                vst1q_f32(rows[0].as_mut_ptr(), even);
                vst1q_f32(rows[1].as_mut_ptr(), odd);
            }
        }
        out
    }
}

/// One block of eight rows, split for the kernel of its format.
pub(in crate::quant) trait Split: Copy {
    type Rows;
    type Tokens;
    const ZERO: Self;

    /// # Safety
    /// The CPU must support NEON and I8MM.
    unsafe fn split(rows: &[Self::Rows], out: &mut [Self]);

    /// Add the blocks of one token group to its sums. Reads the shorter of the
    /// two slices.
    ///
    /// # Safety
    /// The CPU must support NEON and I8MM.
    unsafe fn add(split: &[Self], x: &[Self::Tokens], sums: &mut Sums);
}

/// The working memory of one thread for one call.
pub(in crate::quant) struct Shared<S> {
    split: [S; STRIP],
    sums: Vec<Sums>,
}

impl<S: Split> Shared<S> {
    pub(in crate::quant) fn new(token_groups: usize) -> Self {
        Self {
            split: [S::ZERO; STRIP],
            sums: vec![Sums::ZERO; token_groups],
        }
    }

    /// Score the eight rows of `rows` for all token groups given to `new`.
    /// `blocks` returns the activation blocks of a group, as many as `rows`
    /// has. `emit` gets the group index and [row][token].
    ///
    /// # Safety
    /// The CPU must support NEON and I8MM.
    pub(in crate::quant) unsafe fn score<T>(
        &mut self,
        rows: &[S::Rows],
        tokens: &[T],
        blocks: impl Fn(&T) -> &[S::Tokens],
        mut emit: impl FnMut(usize, &[[f32; 4]; 8]) -> Result<(), &'static str>,
    ) -> Result<(), &'static str> {
        self.sums.fill(Sums::ZERO);
        for (i, rows) in rows.chunks(STRIP).enumerate() {
            // SAFETY: the caller checked the CPU features.
            unsafe { S::split(rows, &mut self.split) };
            for (x, sums) in tokens.iter().zip(&mut self.sums) {
                let x = &blocks(x)[i * STRIP..][..rows.len()];
                // SAFETY: as above.
                unsafe { S::add(&self.split, x, sums) };
            }
        }
        for (g, sums) in self.sums.iter().enumerate() {
            emit(g, &sums.finish())?;
        }
        Ok(())
    }
}

/// Each of the eight values twice, for the lanes of `Sums`.
#[inline(always)]
unsafe fn twice([low, high]: [float32x4_t; 2], out: &mut [[f32; 4]; 4]) {
    // SAFETY: every store covers one array of four lanes.
    unsafe {
        vst1q_f32(out[0].as_mut_ptr(), vzip1q_f32(low, low));
        vst1q_f32(out[1].as_mut_ptr(), vzip2q_f32(low, low));
        vst1q_f32(out[2].as_mut_ptr(), vzip1q_f32(high, high));
        vst1q_f32(out[3].as_mut_ptr(), vzip2q_f32(high, high));
    }
}

/// The scales of the token pairs, repeated for both rows of a pair.
#[inline(always)]
unsafe fn token_scales(scale: &[f32; 4]) -> [float32x4_t; 2] {
    // SAFETY: the load covers the four scales.
    unsafe {
        let v = vreinterpretq_f64_f32(vld1q_f32(scale.as_ptr()));
        [
            vreinterpretq_f32_f64(vzip1q_f64(v, v)),
            vreinterpretq_f32_f64(vzip2q_f64(v, v)),
        ]
    }
}

/// `sum += value * (x * d)`, the float step of `PackedK::dot`.
#[inline(always)]
unsafe fn step(sum: &mut [f32; 4], x: float32x4_t, d: float32x4_t, value: float32x4_t) {
    // SAFETY: the load and the store cover the four lanes.
    unsafe {
        let old = vld1q_f32(sum.as_ptr());
        vst1q_f32(sum.as_mut_ptr(), vfmaq_f32(old, vmulq_f32(x, d), value));
    }
}

/// Q4_K: one byte per weight.
#[derive(Clone, Copy)]
#[repr(C, align(64))]
pub(in crate::quant) struct Split4 {
    /// [group][eight-column chunk][row pair]
    w: [[[[u8; 16]; 4]; 4]; 8],
    /// [group][row pair], each scale twice.
    scales: [[[i32; 4]; 4]; 8],
    /// [row pair]: eight adjacent groups of each row.
    mins: [[u8; 16]; 4],
    /// [row pair], each scale twice.
    d: [[f32; 4]; 4],
    dmin: [[f32; 4]; 4],
}

impl Split for Split4 {
    type Rows = q4_repack::Wide;
    type Tokens = q4_repack::TokenBlock;
    const ZERO: Self = Self {
        w: [[[[0; 16]; 4]; 4]; 8],
        scales: [[[0; 4]; 4]; 8],
        mins: [[0; 16]; 4],
        d: [[0.; 4]; 4],
        dmin: [[0.; 4]; 4],
    };

    #[target_feature(enable = "neon,i8mm")]
    unsafe fn split(rows: &[Self::Rows], out: &mut [Self]) {
        // SAFETY: every load and store covers a whole array of 16 bytes.
        unsafe {
            let index = PAIRS.map(|p| vld1q_u8(p.as_ptr()));
            for (rows, out) in rows.iter().zip(out) {
                for g in 0..8 {
                    for (rows, out) in rows.w[g].iter().zip(&mut out.w[g]) {
                        // The low nibbles are rows 0..4, the high ones 4..8.
                        for (p, two) in rows.as_flattened().as_chunks::<16>().0.iter().enumerate() {
                            let w = vld1q_u8(two.as_ptr());
                            vst1q_u8(out[p].as_mut_ptr(), vandq_u8(w, vdupq_n_u8(15)));
                            vst1q_u8(out[p + 2].as_mut_ptr(), vshrq_n_u8::<4>(w));
                        }
                    }
                    let scales = six(rows, g);
                    for (index, out) in index.iter().zip(&mut out.scales[g]) {
                        let lanes = vreinterpretq_s32_u8(vqtbl1q_u8(scales, *index));
                        vst1q_s32(out.as_mut_ptr(), lanes);
                    }
                }
                for (mins, out) in minimums(rows).into_iter().zip(&mut out.mins) {
                    vst1q_u8(out.as_mut_ptr(), mins);
                }
                twice(halves(&rows.d), &mut out.d);
                twice(halves(&rows.dmin), &mut out.dmin);
            }
        }
    }

    #[target_feature(enable = "neon,i8mm")]
    #[allow(clippy::needless_range_loop)] // The indices address several arrays.
    unsafe fn add(split: &[Self], x: &[Self::Tokens], sums: &mut Sums) {
        // SAFETY: every load covers a whole array of 16 bytes.
        unsafe {
            for (w, a) in split.iter().zip(x) {
                let mut totals = [[vdupq_n_s32(0); 2]; 4];
                for g in 0..8 {
                    let mut group = [[vdupq_n_s32(0); 2]; 4];
                    for (w, a) in w.w[g].iter().zip(&a.values[g]) {
                        let (left, right) = (vld1q_s8(a[0].as_ptr()), vld1q_s8(a[1].as_ptr()));
                        for (z, w) in group.iter_mut().zip(w) {
                            let w = vld1q_u8(w.as_ptr());
                            z[0] = usmmla(z[0], w, left);
                            z[1] = usmmla(z[1], w, right);
                        }
                    }
                    for p in 0..4 {
                        let scale = vld1q_s32(w.scales[g][p].as_ptr());
                        for t in 0..2 {
                            totals[p][t] = vmlaq_s32(totals[p][t], group[p][t], scale);
                        }
                    }
                }
                let xs = token_scales(&a.scale);
                let low = [vld1q_s8(a.low[0].as_ptr()), vld1q_s8(a.low[1].as_ptr())];
                let high = [vld1q_s8(a.high[0].as_ptr()), vld1q_s8(a.high[1].as_ptr())];
                for p in 0..4 {
                    let (d, dmin) = (vld1q_f32(w.d[p].as_ptr()), vld1q_f32(w.dmin[p].as_ptr()));
                    // At most 63, so the sign does not matter.
                    let m = vreinterpretq_s8_u8(vld1q_u8(w.mins[p].as_ptr()));
                    for t in 0..2 {
                        step(&mut sums.acc[p][t], xs[t], d, vcvtq_f32_s32(totals[p][t]));
                        let min = vshlq_n_s32::<7>(mmla(vdupq_n_s32(0), m, high[t]));
                        let min = vcvtq_f32_s32(mmla(min, m, low[t]));
                        step(&mut sums.offset[p][t], xs[t], dmin, min);
                    }
                }
            }
        }
    }
}

/// Q6_K: one byte per weight, four times its value as `unpack` returns it.
#[derive(Clone, Copy)]
#[repr(C, align(64))]
pub(in crate::quant) struct Split6 {
    /// [eight-column chunk][row pair]
    w: [[[u8; 16]; 4]; 32],
    /// [sub-block][row pair], each scale twice.
    scales: [[[i32; 4]; 4]; 16],
    /// [row pair], each scale twice.
    d: [[f32; 4]; 4],
}

impl Split for Split6 {
    type Rows = q6_repack::Wide6;
    type Tokens = q6_repack::BatchBlock;
    const ZERO: Self = Self {
        w: [[[0; 16]; 4]; 32],
        scales: [[[0; 4]; 4]; 16],
        d: [[0.; 4]; 4],
    };

    #[target_feature(enable = "neon,i8mm")]
    unsafe fn split(rows: &[Self::Rows], out: &mut [Self]) {
        // SAFETY: every store covers a whole array, for the loads see the
        // helpers.
        unsafe {
            for (rows, out) in rows.iter().zip(out) {
                for at in 0..32 {
                    // [128-column tile][eight-column chunk][row pair]
                    let (tile, chunk, pair) = (at / 16, at / 4 % 4, at % 4);
                    for (g, w) in unpack(rows, tile, chunk, pair).into_iter().enumerate() {
                        vst1q_u8(out.w[4 * (4 * tile + g) + chunk][pair].as_mut_ptr(), w);
                    }
                }
                for (s, out) in out.scales.iter_mut().enumerate() {
                    let v = row_scales(&rows.scales, s);
                    let (a, b) = (vmovl_s16(vget_low_s16(v)), vmovl_high_s16(v));
                    vst1q_s32(out[0].as_mut_ptr(), vzip1q_s32(a, a));
                    vst1q_s32(out[1].as_mut_ptr(), vzip2q_s32(a, a));
                    vst1q_s32(out[2].as_mut_ptr(), vzip1q_s32(b, b));
                    vst1q_s32(out[3].as_mut_ptr(), vzip2q_s32(b, b));
                }
                twice(halves(&rows.d), &mut out.d);
            }
        }
    }

    #[target_feature(enable = "neon,i8mm")]
    #[allow(clippy::needless_range_loop)] // The indices address several arrays.
    unsafe fn add(split: &[Self], x: &[Self::Tokens], sums: &mut Sums) {
        // SAFETY: every load covers a whole array of 16 bytes.
        unsafe {
            for (w, a) in split.iter().zip(x) {
                let mut totals = [[vdupq_n_s32(0); 2]; 4];
                for s in 0..16 {
                    let act = |chunk: usize, t: usize| vld1q_s8(a.act[2 * s + chunk][t].as_ptr());
                    let act = [[act(0, 0), act(0, 1)], [act(1, 0), act(1, 1)]];
                    for p in 0..4 {
                        let first = vld1q_u8(w.w[2 * s][p].as_ptr());
                        let second = vld1q_u8(w.w[2 * s + 1][p].as_ptr());
                        let scale = vld1q_s32(w.scales[s][p].as_ptr());
                        for t in 0..2 {
                            let dot = vld1q_s32(a.bias[s][t].as_ptr());
                            let dot = usmmla(dot, first, act[0][t]);
                            let dot = usmmla(dot, second, act[1][t]);
                            totals[p][t] = vmlaq_s32(totals[p][t], dot, scale);
                        }
                    }
                }
                let xs = token_scales(&a.scale);
                for p in 0..4 {
                    let d = vld1q_f32(w.d[p].as_ptr());
                    for t in 0..2 {
                        // Four times the sum, divided exactly.
                        let total = vcvtq_n_f32_s32::<2>(totals[p][t]);
                        step(&mut sums.acc[p][t], xs[t], d, total);
                    }
                }
            }
        }
    }
}
