//! ARM NEON, DOTPROD and I8MM for GGUF projections, keeping the reference's
//! float operations and their order.
pub(super) mod q5;
pub(super) mod q6_repack;
pub(super) mod repack;
pub(super) mod screen;
use super::packed::{Block, arm_reference, reference_affine};
use crate::cpu::{decode_half, decode_half_pair_hw};
use std::arch::{aarch64::*, asm};
use std::sync::OnceLock;

// Opt-in software prefetch for the single-token Q4_K/Q6_K weight streams.
//   ML2_PREFETCH_BYTES=<n>  distance ahead of the block being read; 0 or unset
//                           selects the unchanged kernels (const-generic off).
//   ML2_PREFETCH_LEVEL=1|2  `prfm pldl1strm` or `pldl2strm` (default 2).
// Read once into a static. Prefetch never changes results.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct Prefetch {
    pub(super) bytes: usize,
    pub(super) level: u8,
}

pub(super) const NO_PF: Prefetch = Prefetch { bytes: 0, level: 2 };

pub(super) fn parse_prefetch(bytes: Option<&str>, level: Option<&str>) -> Option<Prefetch> {
    let bytes = bytes?.trim().parse::<usize>().ok().filter(|&n| n > 0)?;
    let level = if level.map(str::trim) == Some("1") {
        1
    } else {
        2
    };
    Some(Prefetch { bytes, level })
}

pub(super) fn prefetch() -> Option<Prefetch> {
    static CONFIG: OnceLock<Option<Prefetch>> = OnceLock::new();
    *CONFIG.get_or_init(|| {
        parse_prefetch(
            std::env::var("ML2_PREFETCH_BYTES").ok().as_deref(),
            std::env::var("ML2_PREFETCH_LEVEL").ok().as_deref(),
        )
    })
}

/// Prefetch every 64-byte line of a `len`-byte block `p + bytes`. The address
/// is only computed, never dereferenced, so running past the buffer is safe.
#[inline(always)]
pub(super) fn prefetch_lines(p: *const u8, len: usize, c: Prefetch) {
    for off in (0..len).step_by(64) {
        let a = p.wrapping_add(c.bytes + off);
        // SAFETY: PRFM is a hint and cannot fault on any address.
        unsafe {
            if c.level == 1 {
                asm!("prfm pldl1strm, [{a}]", a = in(reg) a,
                     options(nostack, readonly, preserves_flags));
            } else {
                asm!("prfm pldl2strm, [{a}]", a = in(reg) a,
                     options(nostack, readonly, preserves_flags));
            }
        }
    }
}

// Group signed products into the same four lanes with or without SDOT.
// SAFETY: the caller must check NEON and, when SDOT is true, DOTPROD.
#[inline(always)]
pub(super) unsafe fn integer_dot<const SDOT: bool>(w: int8x16_t, x: int8x16_t) -> int32x4_t {
    unsafe {
        if SDOT {
            integer_add(vdupq_n_s32(0), w, x)
        } else {
            let lo = vmull_s8(vget_low_s8(w), vget_low_s8(x));
            let hi = vmull_high_s8(w, x);
            vpaddq_s32(vpaddlq_s16(lo), vpaddlq_s16(hi))
        }
    }
}

// Q5 high bits are stored as a little-endian bitmap, one byte per 8 lanes.
#[inline(always)]
unsafe fn expand(nibbles: uint8x16_t, a: u8, b: u8) -> int8x16_t {
    unsafe {
        let bits = vcombine_u8(vdup_n_u8(a), vdup_n_u8(b));
        let selectors = vdupq_n_u64(0x8040201008040201u64);
        let high = vtstq_u8(bits, vreinterpretq_u8_u64(selectors));
        // q = low + 16*high - 16. Select 0 or 16 to subtract.
        vreinterpretq_s8_u8(vsubq_u8(nibbles, vbicq_u8(vdupq_n_u8(16), high)))
    }
}

#[target_feature(enable = "neon")]
pub(super) unsafe fn dot<const WIDTH: usize>(x: &[u8], w: &[u8]) -> f32 {
    // SAFETY: the caller checked NEON. Check SDOT once per entire row.
    unsafe {
        if crate::arm_isa::capabilities().dotprod {
            dot_sdot::<WIDTH>(x, w)
        } else {
            dot_row::<WIDTH, false>(x, w)
        }
    }
}

#[target_feature(enable = "neon,dotprod")]
unsafe fn dot_sdot<const WIDTH: usize>(x: &[u8], w: &[u8]) -> f32 {
    unsafe { dot_row::<WIDTH, true>(x, w) }
}

#[inline(always)]
unsafe fn dot_row<const WIDTH: usize, const SDOT: bool>(x: &[u8], w: &[u8]) -> f32 {
    const { assert!(WIDTH == 18 || WIDTH == 22 || WIDTH == 34) };
    // SAFETY: the enclosing dispatch requires NEON.
    let mut lo = unsafe { vdupq_n_f32(0.) };
    let mut hi = lo;
    for (a, b) in x.as_chunks::<34>().0.iter().zip(w.as_chunks::<WIDTH>().0) {
        // Both loads stay inside their fixed-width chunks. Keep the original
        // two sets of four integer sums separate until the final reduction.
        unsafe {
            let (l, h) = if WIDTH == 18 {
                let q = vld1q_u8(b.as_ptr().add(2));
                let bias = vdupq_n_u8(8);
                (
                    vreinterpretq_s8_u8(vsubq_u8(vandq_u8(q, vdupq_n_u8(15)), bias)),
                    vreinterpretq_s8_u8(vsubq_u8(vshrq_n_u8::<4>(q), bias)),
                )
            } else if WIDTH == 22 {
                let q = vld1q_u8(b.as_ptr().add(6));
                (
                    expand(vandq_u8(q, vdupq_n_u8(15)), b[2], b[3]),
                    expand(vshrq_n_u8::<4>(q), b[4], b[5]),
                )
            } else {
                (
                    vld1q_s8(b.as_ptr().add(2).cast()),
                    vld1q_s8(b.as_ptr().add(18).cast()),
                )
            };
            let u = vld1q_s8(a.as_ptr().add(2).cast());
            let v = vld1q_s8(a.as_ptr().add(18).cast());
            let scale = decode_half([a[0], a[1]]) * decode_half([b[0], b[1]]);
            lo = vfmaq_n_f32(lo, vcvtq_f32_s32(integer_dot::<SDOT>(l, u)), scale);
            hi = vfmaq_n_f32(hi, vcvtq_f32_s32(integer_dot::<SDOT>(h, v)), scale);
        }
    }
    // SAFETY: both specializations run under NEON.
    unsafe { reduce([lo, hi]) }
}

/// Share the low nibbles, high bitmap and weight scale across four queries.
/// The two four-lane FMA chains per query match a standalone Q5_0 dot.
#[target_feature(enable = "neon")]
pub(super) unsafe fn q5_four(x: [&[[u8; 34]]; 4], rows: &[[u8; 22]]) -> [f32; 4] {
    // SAFETY: the outer dispatch checks NEON and all slices have one block
    // per 32 columns. SDOT is only reached when detected at runtime.
    unsafe {
        if crate::arm_isa::capabilities().dotprod {
            q5_four_sdot(x, rows)
        } else {
            q5_four_inner::<false>(x, rows)
        }
    }
}
#[target_feature(enable = "neon,dotprod")]
unsafe fn q5_four_sdot(x: [&[[u8; 34]]; 4], rows: &[[u8; 22]]) -> [f32; 4] {
    unsafe { q5_four_inner::<true>(x, rows) }
}
#[inline(always)]
unsafe fn q5_four_inner<const SDOT: bool>(x: [&[[u8; 34]]; 4], rows: &[[u8; 22]]) -> [f32; 4] {
    // SAFETY: loads at 6..22 and 2..34 are contained in each typed block.
    unsafe {
        let mut acc = [[vdupq_n_f32(0.); 2]; 4];
        for (i, b) in rows.iter().enumerate() {
            let raw = vld1q_u8(b.as_ptr().add(6));
            let lo = expand(vandq_u8(raw, vdupq_n_u8(15)), b[2], b[3]);
            let hi = expand(vshrq_n_u8::<4>(raw), b[4], b[5]);
            let d = decode_half([b[0], b[1]]);
            for t in 0..4 {
                let a = &x[t][i];
                let scale = decode_half([a[0], a[1]]) * d;
                let u = vld1q_s8(a.as_ptr().add(2).cast());
                let v = vld1q_s8(a.as_ptr().add(18).cast());
                acc[t][0] =
                    vfmaq_n_f32(acc[t][0], vcvtq_f32_s32(integer_dot::<SDOT>(lo, u)), scale);
                acc[t][1] =
                    vfmaq_n_f32(acc[t][1], vcvtq_f32_s32(integer_dot::<SDOT>(hi, v)), scale);
            }
        }
        acc.map(|v| reduce(v))
    }
}

#[inline(always)]
pub(super) unsafe fn reduce([lo, hi]: [float32x4_t; 2]) -> f32 {
    unsafe {
        let sum = vaddq_f32(lo, hi);
        let pair = vadd_f32(vget_low_f32(sum), vget_high_f32(sum));
        vget_lane_f32::<0>(pair) + vget_lane_f32::<1>(pair)
    }
}

// The stable Rust I8MM intrinsics are unavailable on our toolchain.
// Specialize the entire row so each group uses one selected instruction.
// All Q4_K and Q5_K values fit both the signed and unsigned dot formats.
const NEON: u8 = 0;
const DOT: u8 = 1;
const I8MM: u8 = 2;

#[inline(always)]
unsafe fn affine_add<const MODE: u8>(mut z: int32x4_t, q: uint8x16_t, x: int8x16_t) -> int32x4_t {
    // SAFETY: only instantiated under the corresponding target wrapper.
    unsafe {
        if MODE == I8MM {
            asm!("usdot {z:v}.4s, {q:v}.16b, {x:v}.16b",
                 z=inout(vreg) z,q=in(vreg) q,x=in(vreg) x,options(nomem,nostack,pure));
            z
        } else if MODE == DOT {
            integer_add(z, vreinterpretq_s8_u8(q), x)
        } else {
            vaddq_s32(z, integer_dot::<false>(vreinterpretq_s8_u8(q), x))
        }
    }
}

/// All eight (scale, min) pairs of a Q4_K/Q5_K header (`s` is bytes 4..16) in
/// 12 scalar operations. Byte g of each result is what `scale_min(s, g)`
/// returns in `.0` (scales) and `.1` (mins).
#[inline(always)]
pub(super) fn scale_min_all(s: &[u8]) -> (u64, u64) {
    let w = |i: usize| u32::from_le_bytes([s[i], s[i + 1], s[i + 2], s[i + 3]]);
    let (t0, t1, t2) = (w(0), w(4), w(8));
    const LOW6: u32 = 0x3f3f_3f3f;
    const LOW4: u32 = 0x0f0f_0f0f;
    const TOP2: u32 = 0x0303_0303;
    let scales = u64::from(t0 & LOW6) | u64::from((t2 & LOW4) | (((t0 >> 6) & TOP2) << 4)) << 32;
    let mins =
        u64::from(t1 & LOW6) | u64::from(((t2 >> 4) & LOW4) | (((t1 >> 6) & TOP2) << 4)) << 32;
    (scales, mins)
}

/// Sum over the eight groups of min * activation sum, exact in any order.
#[inline(always)]
pub(super) unsafe fn min_dot(mins: u64, sums: &[i32; 8]) -> i32 {
    unsafe {
        let m = vmovl_u8(vcreate_u8(mins));
        let lo = vreinterpretq_s32_u32(vmovl_u16(vget_low_u16(m)));
        let hi = vreinterpretq_s32_u32(vmovl_high_u16(m));
        let low = vmulq_s32(lo, vld1q_s32(sums.as_ptr()));
        vaddvq_s32(vmlaq_s32(low, hi, vld1q_s32(sums.as_ptr().add(4))))
    }
}

#[inline(always)]
unsafe fn affine_row<const WIDTH: usize, const MODE: u8, const PF: bool>(
    row: &[[u8; WIDTH]],
    x: &[Block],
    pf: Prefetch,
) -> f32 {
    const { assert!(WIDTH == 144 || WIDTH == 176) }
    let baseline = arm_reference();
    let (mut acc, mut offset) = (0f32, 0f32);
    for (b, x) in row.iter().zip(x) {
        if PF {
            prefetch_lines(b.as_ptr(), WIDTH, pf);
        }
        // Each plane contains the low nibbles for two groups. Q5_K
        // adds one 32-byte bitmap after the header, one bit per group.
        let (scales, mins) = scale_min_all(&b[4..16]);
        // SAFETY: the low planes occupy the final 128 bytes. Bitmap
        // loads stay in 16..48 and each group consumes 32 activations.
        let total = unsafe {
            let mut total = vdupq_n_s32(0);
            for plane in 0..4 {
                let low = [0, 16].map(|h| vld1q_u8(b.as_ptr().add(WIDTH - 128 + plane * 32 + h)));
                for half in 0..2 {
                    let g = 2 * plane + half;
                    let sc = (scales >> (8 * g)) as u8;
                    let mut lanes = vdupq_n_s32(0);
                    for (j, raw) in low.into_iter().enumerate() {
                        let mut q = if half == 0 {
                            vandq_u8(raw, vdupq_n_u8(15))
                        } else {
                            vshrq_n_u8::<4>(raw)
                        };
                        if WIDTH == 176 {
                            let bitmap = vld1q_u8(b.as_ptr().add(16 + 16 * j));
                            let high =
                                vandq_u8(vshlq_u8(bitmap, vdupq_n_s8(4 - g as i8)), vdupq_n_u8(16));
                            q = vorrq_u8(q, high);
                        }
                        let a = vld1q_s8(x.values.as_ptr().add(32 * g + 16 * j));
                        lanes = affine_add::<MODE>(lanes, q, a);
                    }
                    total = vmlaq_n_s32(total, lanes, i32::from(sc));
                }
            }
            vaddvq_s32(total)
        };
        // SAFETY: sums holds eight integers.
        let min = unsafe { min_dot(mins, &x.sums) };
        let (d, dmin) = decode_half_pair_hw(&b[..4]);
        // Bound: 256*31*127*63 fits i32. Retain the scalar FMA order.
        if baseline {
            acc = reference_affine(WIDTH == 144, acc, d * x.scale, dmin * x.scale, total, min);
            continue;
        }
        offset = (dmin * x.scale).mul_add(min as f32, offset);
        acc = (d * x.scale).mul_add(total as f32, acc);
    }
    acc - offset
}

#[target_feature(enable = "neon,i8mm")]
unsafe fn affine_i8mm<const W: usize>(row: &[[u8; W]], x: &[Block]) -> f32 {
    unsafe {
        match prefetch() {
            None => affine_row::<W, I8MM, false>(row, x, NO_PF),
            Some(pf) => affine_row::<W, I8MM, true>(row, x, pf),
        }
    }
}
#[target_feature(enable = "neon,dotprod")]
unsafe fn affine_sdot<const W: usize>(row: &[[u8; W]], x: &[Block]) -> f32 {
    unsafe {
        match prefetch() {
            None => affine_row::<W, DOT, false>(row, x, NO_PF),
            Some(pf) => affine_row::<W, DOT, true>(row, x, pf),
        }
    }
}
#[target_feature(enable = "neon")]
pub(super) unsafe fn affine<const W: usize>(row: &[[u8; W]], x: &[Block]) -> f32 {
    // SAFETY: select once per row. The baseline needs only NEON.
    unsafe {
        if crate::arm_isa::capabilities().i8mm {
            affine_i8mm(row, x)
        } else if crate::arm_isa::capabilities().dotprod {
            affine_sdot(row, x)
        } else {
            affine_row::<W, NEON, false>(row, x, NO_PF)
        }
    }
}

pub(super) mod pack;
pub(crate) mod q8;
pub(super) mod tile;

#[inline(always)]
unsafe fn integer_add(mut z: int32x4_t, w: int8x16_t, x: int8x16_t) -> int32x4_t {
    unsafe {
        asm!("sdot {z:v}.4s, {w:v}.16b, {x:v}.16b",
             z=inout(vreg) z,w=in(vreg) w,x=in(vreg) x,options(nomem,nostack,pure));
    }
    z
}

// Q4_K for N tokens. Integer sums are exact, so they may be formed in any
// order. Each token then applies the two float steps of the one-token path,
// block by block.
#[target_feature(enable = "dotprod")]
pub(super) unsafe fn q4k_tokens<const N: usize>(
    row: &[[u8; 144]],
    x: [&[Block]; N],
) -> ([[f32; 8]; N], [f32; N]) {
    let baseline = arm_reference();
    let mut acc = [[0f32; 8]; N];
    let mut offset = [0f32; N];
    for (i, b) in row.iter().enumerate() {
        let tokens: [&Block; N] = std::array::from_fn(|t| &x[t][i]);
        let (scales, mins) = scale_min_all(&b[4..16]);
        // Group sums times their scales. At most 256 * 15 * 127 * 63.
        let mut totals = [vdupq_n_s32(0); N];
        for plane in 0..4 {
            // SAFETY: four 32-byte planes follow the 16-byte header, and each
            // holds two groups of 32 activations of a 256-value block.
            unsafe {
                let raw = [0, 16].map(|half| vld1q_u8(b.as_ptr().add(16 + plane * 32 + half)));
                let low = raw.map(|r| vreinterpretq_s8_u8(vandq_u8(r, vdupq_n_u8(15))));
                let high = raw.map(|r| vreinterpretq_s8_u8(vshrq_n_u8::<4>(r)));
                for (total, token) in totals.iter_mut().zip(tokens) {
                    let a = token.values.as_ptr().add(plane * 64);
                    for (g, q) in [low, high].iter().enumerate() {
                        let scale = (scales >> (8 * (2 * plane + g))) as u8;
                        let mut lanes = vdupq_n_s32(0);
                        lanes = integer_add(lanes, q[0], vld1q_s8(a.add(32 * g)));
                        lanes = integer_add(lanes, q[1], vld1q_s8(a.add(32 * g + 16)));
                        *total = vmlaq_n_s32(*total, lanes, i32::from(scale));
                    }
                }
            }
        }
        let (d, dmin) = decode_half_pair_hw(&b[..4]);
        let m = vmovl_u8(vcreate_u8(mins));
        let min = [
            vreinterpretq_s32_u32(vmovl_u16(vget_low_u16(m))),
            vreinterpretq_s32_u32(vmovl_high_u16(m)),
        ];
        for t in 0..N {
            let token = tokens[t];
            let min_sum = unsafe {
                let low = vmulq_s32(min[0], vld1q_s32(token.sums.as_ptr()));
                vaddvq_s32(vmlaq_s32(
                    low,
                    min[1],
                    vld1q_s32(token.sums.as_ptr().add(4)),
                ))
            };
            if baseline {
                acc[t][0] = reference_affine(
                    true,
                    acc[t][0],
                    d * token.scale,
                    dmin * token.scale,
                    vaddvq_s32(totals[t]),
                    min_sum,
                );
                continue;
            }
            offset[t] = (dmin * token.scale).mul_add(min_sum as f32, offset[t]);
            acc[t][0] = (d * token.scale).mul_add(vaddvq_s32(totals[t]) as f32, acc[t][0]);
        }
    }
    (acc, offset)
}

/// Binary16 with ties to even. Fails for values that do not fit, like
/// `encode_half`.
pub(super) fn encode_halves(src: &[[f32; 8]], out: &mut [[u16; 8]]) -> Result<(), &'static str> {
    // SAFETY: loads and stores cover whole arrays. NEON and FCVTN are part of
    // the baseline of this target. The default FPCR rounds ties to even.
    let top = unsafe {
        let mut top = vdupq_n_u16(0);
        for (x, y) in src.iter().zip(out) {
            let (low, high) = (vld1q_f32(x.as_ptr()), vld1q_f32(x.as_ptr().add(4)));
            let bits: uint16x8_t;
            std::arch::asm!("fcvtn {h:v}.4h, {a:v}.4s", "fcvtn2 {h:v}.8h, {b:v}.4s",
                 h = out(vreg) bits, a = in(vreg) low, b = in(vreg) high,
                 options(pure, nomem, nostack, preserves_flags));
            vst1q_u16(y.as_mut_ptr(), bits);
            top = vmaxq_u16(top, vandq_u16(bits, vdupq_n_u16(0x7fff)));
        }
        vmaxvq_u16(top)
    };
    if top >= 0x7c00 {
        return Err("half overflow");
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[target_feature(enable = "neon,dotprod")]
    unsafe fn pf_sdot(w: &[[u8; 176]], x: &[Block], pf: Prefetch) -> f32 {
        unsafe { affine_row::<176, DOT, true>(w, x, pf) }
    }
    #[target_feature(enable = "neon,i8mm")]
    unsafe fn pf_i8mm(w: &[[u8; 176]], x: &[Block], pf: Prefetch) -> f32 {
        unsafe { affine_row::<176, I8MM, true>(w, x, pf) }
    }

    fn xorshift(state: &mut u64) -> u64 {
        *state ^= *state << 13;
        *state ^= *state >> 7;
        *state ^= *state << 17;
        *state
    }

    #[test]
    fn packed_scale_min_matches_scale_min() {
        let mut rng = 0x9e37_79b9_7f4a_7c15u64;
        for _ in 0..20_000 {
            let bytes: [u8; 12] = std::array::from_fn(|_| xorshift(&mut rng) as u8);
            let (scales, mins) = scale_min_all(&bytes);
            for g in 0..8 {
                let (s, m) = super::super::scale_min(&bytes, g);
                assert_eq!(((scales >> (8 * g)) as u8, (mins >> (8 * g)) as u8), (s, m));
            }
        }
    }

    // Plain integer and float reference for Q4_K (144) and Q5_K (176).
    fn scalar_affine<const W: usize>(row: &[[u8; W]], x: &[Block]) -> f32 {
        let (mut acc, mut offset) = (0f32, 0f32);
        for (b, x) in row.iter().zip(x) {
            let (mut total, mut min) = (0i32, 0i32);
            for g in 0..8 {
                let (sc, m) = super::super::scale_min(&b[4..16], g);
                min += i32::from(m) * x.sums[g];
                let mut sum = 0i32;
                for k in 0..32 {
                    let byte = b[W - 128 + 32 * (g / 2) + k];
                    let mut q = (byte >> (4 * (g % 2))) & 15;
                    if W == 176 {
                        q |= ((b[16 + k] >> g) & 1) << 4;
                    }
                    sum += i32::from(q) * i32::from(x.values[32 * g + k]);
                }
                total += i32::from(sc) * sum;
            }
            offset = (decode_half([b[2], b[3]]) * x.scale).mul_add(min as f32, offset);
            acc = (decode_half([b[0], b[1]]) * x.scale).mul_add(total as f32, acc);
        }
        acc - offset
    }

    fn random_blocks(rng: &mut u64, n: usize) -> Vec<Block> {
        (0..n)
            .map(|_| {
                let values: [i8; 256] = std::array::from_fn(|_| xorshift(rng) as i8);
                Block {
                    values,
                    scale: (xorshift(rng) % 1000 + 1) as f32 / 4099.,
                    sums: std::array::from_fn(|i| {
                        values[i * 32..][..32].iter().copied().map(i32::from).sum()
                    }),
                    halves: std::array::from_fn(|i| {
                        values[i * 16..][..16].iter().copied().map(i16::from).sum()
                    }),
                }
            })
            .collect()
    }

    // Finite FP16 headers, including subnormals and both signs.
    fn random_row<const W: usize>(rng: &mut u64, n: usize) -> Vec<[u8; W]> {
        (0..n)
            .map(|_| {
                let mut b: [u8; W] = std::array::from_fn(|_| xorshift(rng) as u8);
                b[1] &= 0xb3;
                b[3] &= 0xb3;
                b
            })
            .collect()
    }

    #[test]
    fn affine_kernels_match_scalar_on_random_data() {
        if !crate::arm_isa::capabilities().neon || arm_reference() {
            return;
        }
        let mut rng = 0x1234_5678_9abc_def1u64;
        for n in [1, 2, 3, 5, 7, 13] {
            let x = random_blocks(&mut rng, n);
            let r4 = random_row::<144>(&mut rng, n);
            let r5 = random_row::<176>(&mut rng, n);
            // SAFETY: NEON verified; rows and activations hold n blocks.
            unsafe {
                assert_eq!(
                    affine(&r4, &x).to_bits(),
                    scalar_affine(&r4, &x).to_bits(),
                    "q4 n={n}"
                );
                assert_eq!(
                    affine(&r5, &x).to_bits(),
                    scalar_affine(&r5, &x).to_bits(),
                    "q5 n={n}"
                );
                assert_eq!(
                    affine_row::<144, NEON, false>(&r4, &x, NO_PF).to_bits(),
                    scalar_affine(&r4, &x).to_bits()
                );
                if crate::arm_isa::capabilities().dotprod {
                    assert_eq!(
                        affine_sdot(&r4, &x).to_bits(),
                        scalar_affine(&r4, &x).to_bits()
                    );
                    let two = [x.as_slice(), x.as_slice()];
                    let (acc, offset) = q4k_tokens::<2>(&r4, two);
                    let got = super::super::packed::finish(acc[1], offset[1]);
                    assert_eq!(
                        got.to_bits(),
                        scalar_affine(&r4, &x).to_bits(),
                        "tokens n={n}"
                    );
                }
            }
        }
    }

    #[test]
    fn affine_variants_match_neon() {
        let dot = crate::arm_isa::capabilities().dotprod;
        let i8mm = crate::arm_isa::capabilities().i8mm;
        eprintln!("ARM affine features dotprod={dot} i8mm={i8mm}");
        if !crate::arm_isa::capabilities().neon {
            return;
        }
        let activations: [Block; 3] = std::array::from_fn(|k| {
            let values = std::array::from_fn(|i| (((i * 41 + k * 13) % 255) as i16 - 127) as i8);
            Block {
                values,
                scale: (k + 1) as f32 / 79.,
                sums: std::array::from_fn(|i| {
                    values[i * 32..][..32].iter().copied().map(i32::from).sum()
                }),
                halves: std::array::from_fn(|i| {
                    values[i * 16..][..16].iter().copied().map(i16::from).sum()
                }),
            }
        });
        let weights: [[u8; 176]; 3] = std::array::from_fn(|k| {
            let mut b = std::array::from_fn(|i| (i * 37 + k * 17) as u8);
            b[..4].copy_from_slice(&[0x9d, 0xaf, 0xc7, 0x2a]);
            b
        });
        // SAFETY: only execute extensions reported by this CPU.
        unsafe {
            let expected = affine_row::<176, NEON, false>(&weights, &activations, NO_PF).to_bits();
            let narrow: [[u8; 144]; 3] =
                std::array::from_fn(|k| std::array::from_fn(|i| weights[k][i]));
            let narrow_expected =
                affine_row::<144, NEON, false>(&narrow, &activations, NO_PF).to_bits();
            for (bytes, level) in [(512, 1), (512, 2), (64, 2), (1 << 20, 2)] {
                let pf = Prefetch { bytes, level };
                let r = affine_row::<176, NEON, true>(&weights, &activations, pf);
                assert_eq!(r.to_bits(), expected);
                let r = affine_row::<144, NEON, true>(&narrow, &activations, pf);
                assert_eq!(r.to_bits(), narrow_expected);
                if dot {
                    let r = pf_sdot(&weights, &activations, pf);
                    assert_eq!(r.to_bits(), expected);
                }
                if i8mm {
                    let r = pf_i8mm(&weights, &activations, pf);
                    assert_eq!(r.to_bits(), expected);
                }
            }
            if dot {
                assert_eq!(affine_sdot(&weights, &activations).to_bits(), expected);
            }
            if i8mm {
                assert_eq!(affine_i8mm(&weights, &activations).to_bits(), expected);
            }
            assert_eq!(affine(&weights, &activations).to_bits(), expected);
        }
    }
}
