//! The eight interleaved rows of the resident layouts with SDOT, for the many
//! ARM CPUs without I8MM. One SDOT takes eight columns of two rows and one
//! token, where SMMLA takes two tokens. All integer sums of a block are exact
//! and the float steps are those of the I8MM kernels, so scores match to the bit.
use super::super::{q4_repack, q6_repack, repack32};
use super::integer_add as sdot;
use super::q6_repack::{row_scales, unpack};
use super::repack::{halves, lanes, minimums, six};
use std::arch::aarch64::*;

/// One activation block of tokens. A pointer covers eight bytes of one token.
trait Tokens {
    fn values(&self, chunk: usize, token: usize) -> *const i8;
    fn scale(&self, token: usize) -> f32;
}

/// The group sums of a Q4_K activation, eight bytes as `low + 128 * high`.
trait Sums: Tokens {
    fn low(&self, token: usize) -> *const i8;
    fn high(&self, token: usize) -> *const i8;
}

impl Tokens for repack32::TokenBlock {
    #[inline(always)]
    fn values(&self, chunk: usize, token: usize) -> *const i8 {
        self.values[chunk][token / 2][8 * (token % 2)..][..8]
            .as_ptr()
            .cast()
    }
    #[inline(always)]
    fn scale(&self, token: usize) -> f32 {
        self.scale[token]
    }
}

impl Tokens for q4_repack::TokenBlock {
    #[inline(always)]
    fn values(&self, chunk: usize, token: usize) -> *const i8 {
        self.values[chunk / 4][chunk % 4][token / 2][8 * (token % 2)..][..8].as_ptr()
    }
    #[inline(always)]
    fn scale(&self, token: usize) -> f32 {
        self.scale[token]
    }
}

impl Sums for q4_repack::TokenBlock {
    #[inline(always)]
    fn low(&self, token: usize) -> *const i8 {
        self.low[token / 2][8 * (token % 2)..][..8].as_ptr()
    }
    #[inline(always)]
    fn high(&self, token: usize) -> *const i8 {
        self.high[token / 2][8 * (token % 2)..][..8].as_ptr()
    }
}

impl Tokens for q4_repack::OneBlock {
    #[inline(always)]
    fn values(&self, chunk: usize, _: usize) -> *const i8 {
        self.values[8 * chunk..][..8].as_ptr()
    }
    #[inline(always)]
    fn scale(&self, _: usize) -> f32 {
        self.scale
    }
}

impl Sums for q4_repack::OneBlock {
    #[inline(always)]
    fn low(&self, _: usize) -> *const i8 {
        self.low.as_ptr()
    }
    #[inline(always)]
    fn high(&self, _: usize) -> *const i8 {
        self.high.as_ptr()
    }
}

impl Tokens for q6_repack::BatchBlock {
    #[inline(always)]
    fn values(&self, chunk: usize, token: usize) -> *const i8 {
        self.act[chunk][token / 2][8 * (token % 2)..][..8].as_ptr()
    }
    #[inline(always)]
    fn scale(&self, token: usize) -> f32 {
        self.scale[token]
    }
}

impl Tokens for q6_repack::OneBlock {
    #[inline(always)]
    fn values(&self, chunk: usize, _: usize) -> *const i8 {
        self.act[chunk].as_ptr()
    }
    #[inline(always)]
    fn scale(&self, _: usize) -> f32 {
        self.scale
    }
}

/// Eight bytes in both halves of a register.
/// SAFETY: `at` has to cover them.
#[inline(always)]
unsafe fn twice(at: *const i8) -> int8x16_t {
    unsafe { vreinterpretq_s8_s64(vld1q_dup_s64(at.cast())) }
}

/// Scores as [row][token] from [token][rows 0..4, rows 4..8].
/// SAFETY: plain stores into a local array.
#[inline(always)]
unsafe fn by_row<const N: usize>(acc: [[float32x4_t; 2]; N]) -> [[f32; N]; 8] {
    let mut rows = [[0f32; 8]; N];
    for (rows, acc) in rows.iter_mut().zip(acc) {
        let (low, high) = rows.split_at_mut(4);
        unsafe {
            vst1q_f32(low.as_mut_ptr(), acc[0]);
            vst1q_f32(high.as_mut_ptr(), acc[1]);
        }
    }
    std::array::from_fn(|r| std::array::from_fn(|t| rows[t][r]))
}

/// Eight interleaved Q8_0 rows by four tokens, [row][token].
///
/// # Safety
/// The CPU must support NEON and DOTPROD.
#[target_feature(enable = "neon,dotprod")]
pub(in crate::quant) unsafe fn q8_8x4(
    groups: &[repack32::Wide8],
    x: &[repack32::TokenBlock],
) -> [[f32; 4]; 8] {
    // SAFETY: every load covers 8 or 16 bytes of a fixed array.
    unsafe {
        let mut acc = [[vdupq_n_f32(0.); 2]; 4];
        for (group, a) in groups.iter().zip(x) {
            // [token][row pair], lanes [r0, r0, r1, r1].
            let mut z = [[vdupq_n_s32(0); 4]; 4];
            for (chunk, w) in group.w.iter().enumerate() {
                let w = w.as_flattened().as_ptr().cast::<i8>();
                let w = [
                    vld1q_s8(w),
                    vld1q_s8(w.add(16)),
                    vld1q_s8(w.add(32)),
                    vld1q_s8(w.add(48)),
                ];
                for (t, z) in z.iter_mut().enumerate() {
                    let act = twice(a.values(chunk, t));
                    for (z, w) in z.iter_mut().zip(w) {
                        *z = sdot(*z, w, act);
                    }
                }
            }
            let d = halves(&group.d);
            for (t, (acc, z)) in acc.iter_mut().zip(z).enumerate() {
                let sums = [vpaddq_s32(z[0], z[1]), vpaddq_s32(z[2], z[3])];
                for ((acc, sum), d) in acc.iter_mut().zip(sums).zip(d) {
                    *acc = vfmaq_f32(*acc, vcvtq_f32_s32(sum), vmulq_n_f32(d, a.scale(t)));
                }
            }
        }
        by_row(acc)
    }
}

/// Eight interleaved Q4_K rows by `N` tokens, [row][token]. A weight byte holds
/// two rows, which are split here because a whole one does not fit a signed byte.
///
/// SAFETY: the CPU must support NEON and DOTPROD.
#[inline(always)]
#[allow(clippy::needless_range_loop)] // The indices address several arrays.
unsafe fn q4<const N: usize>(groups: &[q4_repack::Wide], x: &[impl Sums]) -> [[f32; N]; 8] {
    const ROWS: [[u8; 16]; 2] = [lanes([0, 1, 2, 3]), lanes([4, 5, 6, 7])];
    // SAFETY: every load covers 8 or 16 bytes of a fixed array.
    unsafe {
        let index = [vld1q_u8(ROWS[0].as_ptr()), vld1q_u8(ROWS[1].as_ptr())];
        let four = vdupq_n_u8(15);
        let mut acc = [[vdupq_n_f32(0.); 2]; N];
        let mut offset = acc;
        for (group, a) in groups.iter().zip(x) {
            // [token][rows 0..4, rows 4..8]
            let mut totals = [[vdupq_n_s32(0); 2]; N];
            for g in 0..8 {
                // [token][row pair], lanes [r0, r0, r1, r1].
                let mut low = [[vdupq_n_s32(0); 2]; N];
                let mut high = low;
                for chunk in 0..4 {
                    let rows = group.w[g][chunk].as_flattened();
                    let w = [
                        vld1q_u8(rows[..16].as_ptr()),
                        vld1q_u8(rows[16..][..16].as_ptr()),
                    ];
                    let l = [
                        vreinterpretq_s8_u8(vandq_u8(w[0], four)),
                        vreinterpretq_s8_u8(vandq_u8(w[1], four)),
                    ];
                    let h = [
                        vreinterpretq_s8_u8(vshrq_n_u8::<4>(w[0])),
                        vreinterpretq_s8_u8(vshrq_n_u8::<4>(w[1])),
                    ];
                    for t in 0..N {
                        let act = twice(a.values(4 * g + chunk, t));
                        for p in 0..2 {
                            low[t][p] = sdot(low[t][p], l[p], act);
                            high[t][p] = sdot(high[t][p], h[p], act);
                        }
                    }
                }
                let scales = six(group, g);
                let scales = [
                    vreinterpretq_s32_u8(vqtbl1q_u8(scales, index[0])),
                    vreinterpretq_s32_u8(vqtbl1q_u8(scales, index[1])),
                ];
                for t in 0..N {
                    let sums = [
                        vpaddq_s32(low[t][0], low[t][1]),
                        vpaddq_s32(high[t][0], high[t][1]),
                    ];
                    for i in 0..2 {
                        totals[t][i] = vmlaq_s32(totals[t][i], sums[i], scales[i]);
                    }
                }
            }
            // At most 63, so they are the same as signed bytes.
            let mins = minimums(group);
            let (d, dmin) = (halves(&group.d), halves(&group.dmin));
            for t in 0..N {
                let (low, high) = (twice(a.low(t)), twice(a.high(t)));
                for i in 0..2 {
                    let scale = vmulq_n_f32(d[i], a.scale(t));
                    acc[t][i] = vfmaq_f32(acc[t][i], scale, vcvtq_f32_s32(totals[t][i]));
                    let m = [
                        vreinterpretq_s8_u8(mins[2 * i]),
                        vreinterpretq_s8_u8(mins[2 * i + 1]),
                    ];
                    let zero = vdupq_n_s32(0);
                    let h = [
                        vshlq_n_s32::<7>(sdot(zero, m[0], high)),
                        vshlq_n_s32::<7>(sdot(zero, m[1], high)),
                    ];
                    let min = vpaddq_s32(sdot(h[0], m[0], low), sdot(h[1], m[1], low));
                    let scale = vmulq_n_f32(dmin[i], a.scale(t));
                    offset[t][i] = vfmaq_f32(offset[t][i], scale, vcvtq_f32_s32(min));
                }
            }
        }
        for t in 0..N {
            for i in 0..2 {
                acc[t][i] = vsubq_f32(acc[t][i], offset[t][i]);
            }
        }
        by_row(acc)
    }
}

/// # Safety
/// The CPU must support NEON and DOTPROD.
#[target_feature(enable = "neon,dotprod")]
pub(in crate::quant) unsafe fn q4_8x4(
    groups: &[q4_repack::Wide],
    x: &[q4_repack::TokenBlock],
) -> [[f32; 4]; 8] {
    // SAFETY: as here.
    unsafe { q4(groups, x) }
}

/// # Safety
/// The CPU must support NEON and DOTPROD.
#[target_feature(enable = "neon,dotprod")]
pub(in crate::quant) unsafe fn q4_8x1(
    groups: &[q4_repack::Wide],
    x: &[q4_repack::OneBlock],
) -> [f32; 8] {
    // SAFETY: as here.
    unsafe { q4::<1>(groups, x) }.map(|[score]| score)
}

/// Eight interleaved Q6_K rows by `N` tokens, [row][token]. `unpack` gives four
/// times the six-bit value. Flipping its top bit subtracts 128, which centers
/// the weight, so the bias of the I8MM kernels is not needed.
///
/// SAFETY: the CPU must support NEON and DOTPROD.
#[inline(always)]
#[allow(clippy::needless_range_loop)] // The indices address several arrays.
unsafe fn q6<const N: usize>(groups: &[q6_repack::Wide6], x: &[impl Tokens]) -> [[f32; N]; 8] {
    // SAFETY: every load covers 8 or 16 bytes of a fixed array, see the helpers.
    unsafe {
        let top = vdupq_n_u8(0x80);
        let mut acc = [[vdupq_n_f32(0.); 2]; N];
        for (w, a) in groups.iter().zip(x) {
            // [sub-block][half]: the scales of all rows, twice each.
            let mut scales = [[vdupq_n_s16(0); 2]; 16];
            for (s, lanes) in scales.iter_mut().enumerate() {
                let v = row_scales(&w.scales, s);
                *lanes = [vzip1q_s16(v, v), vzip2q_s16(v, v)];
            }
            // [token][row pair], lanes [r0, r0, r1, r1].
            let mut sums = [[vdupq_n_s32(0); 4]; N];
            for pair in 0..4 {
                for tile in 0..2 {
                    for half in 0..2 {
                        let q = [
                            unpack(w, tile, 2 * half, pair),
                            unpack(w, tile, 2 * half + 1, pair),
                        ];
                        for g in 0..4 {
                            let centered = [
                                vreinterpretq_s8_u8(veorq_u8(q[0][g], top)),
                                vreinterpretq_s8_u8(veorq_u8(q[1][g], top)),
                            ];
                            let chunk = 4 * (4 * tile + g) + 2 * half;
                            let v = scales[2 * (4 * tile + g) + half][pair / 2];
                            let scale = if pair % 2 == 0 {
                                vmovl_s16(vget_low_s16(v))
                            } else {
                                vmovl_high_s16(v)
                            };
                            for (t, sums) in sums.iter_mut().enumerate() {
                                let dot = vdupq_n_s32(0);
                                let dot = sdot(dot, centered[0], twice(a.values(chunk, t)));
                                let dot = sdot(dot, centered[1], twice(a.values(chunk + 1, t)));
                                sums[pair] = vmlaq_s32(sums[pair], dot, scale);
                            }
                        }
                    }
                }
            }
            let d = halves(&w.d);
            for (t, (acc, z)) in acc.iter_mut().zip(sums).enumerate() {
                let sums = [vpaddq_s32(z[0], z[1]), vpaddq_s32(z[2], z[3])];
                for ((acc, sum), d) in acc.iter_mut().zip(sums).zip(d) {
                    // Four times the sum, divided exactly.
                    let total = vcvtq_n_f32_s32::<2>(sum);
                    *acc = vfmaq_f32(*acc, total, vmulq_n_f32(d, a.scale(t)));
                }
            }
        }
        by_row(acc)
    }
}

/// # Safety
/// The CPU must support NEON and DOTPROD.
#[target_feature(enable = "neon,dotprod")]
pub(in crate::quant) unsafe fn q6_8x4(
    groups: &[q6_repack::Wide6],
    x: &[q6_repack::BatchBlock],
) -> [[f32; 4]; 8] {
    // SAFETY: as here.
    unsafe { q6(groups, x) }
}

/// # Safety
/// The CPU must support NEON and DOTPROD.
#[target_feature(enable = "neon,dotprod")]
pub(in crate::quant) unsafe fn q6_8x1(
    groups: &[q6_repack::Wide6],
    x: &[q6_repack::OneBlock],
) -> [f32; 8] {
    // SAFETY: as here.
    unsafe { q6::<1>(groups, x) }.map(|[score]| score)
}
