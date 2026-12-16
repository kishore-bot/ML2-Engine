//! Two adjacent Q5_0 rows per four prompt tokens. Each weight block is
//! expanded once and each Q8_0 activation is loaded once per pair.
use super::{expand, integer_dot, reduce};
use std::arch::{aarch64::*, asm};

type Input<'a> = [&'a [[u8; 34]]; 4];
type Rows<'a> = [&'a [[u8; 22]]; 2];
type Scores = [[f32; 4]; 2];

/// Respect nonstandard caller FPCR settings by keeping software conversion.
pub(in crate::quant) fn standard_fp() -> bool {
    let fpcr: u64;
    // SAFETY: user mode can read FPCR without changing the caller's state.
    unsafe {
        asm!("mrs {}, fpcr",out(reg) fpcr, options(nomem,nostack,preserves_flags));
    }
    fpcr & ((1 << 26) | (1 << 24) | (3 << 22) | (1 << 19) | (1 << 15) | (31 << 8)) == 0
}

#[inline(always)]
unsafe fn scales(bits: [u16; 4]) -> float32x4_t {
    // SAFETY: All four half words are live. FCVTL is a baseline Armv8-A
    // Advanced SIMD conversion and needs no optional half arithmetic.
    let out: float32x4_t;
    unsafe {
        asm!("fcvtl {v:v}.4s, {h:v}.4h",v=out(vreg) out,h=in(vreg) vld1_u16(bits.as_ptr()),
             options(nomem,nostack,preserves_flags));
    }
    out
}

#[inline(always)]
fn half_bits<const N: usize>(block: &[u8; N]) -> u16 {
    u16::from_le_bytes([block[0], block[1]])
}

#[target_feature(enable = "neon")]
pub(in crate::quant) unsafe fn pair(x: Input<'_>, w: Rows<'_>) -> Scores {
    // SAFETY: the caller checks NEON, FPCR, block counts and strides.
    unsafe {
        if std::arch::is_aarch64_feature_detected!("dotprod") {
            pair_sdot(x, w)
        } else {
            kernel::<false>(x, w)
        }
    }
}

#[target_feature(enable = "neon,dotprod")]
unsafe fn pair_sdot(x: Input<'_>, w: Rows<'_>) -> Scores {
    unsafe { kernel::<true>(x, w) }
}

// Keep SDOT and its consumers together. Separating these instructions made
// LLVM hoist sixteen independent dot products and spill six accumulators
// per block on Android ARM64. Each immediate lane identifies one token.
#[inline(always)]
unsafe fn accumulate<const SDOT: bool, const LANE: i32>(
    mut acc: float32x4_t,
    w: int8x16_t,
    x: int8x16_t,
    scale: float32x4_t,
) -> float32x4_t {
    // SAFETY: SDOT is instantiated only by the DOTPROD entry point.
    // The scratch register is distinct from all inputs. LANE is 0..4.
    unsafe {
        if SDOT {
            asm!(
                "movi {tmp:v}.4s, #0",
                "sdot {tmp:v}.4s, {w:v}.16b, {x:v}.16b",
                "scvtf {tmp:v}.4s, {tmp:v}.4s",
                "fmla {acc:v}.4s, {tmp:v}.4s, {scale:v}.s[{lane}]",
                tmp = out(vreg) _, w = in(vreg) w, x = in(vreg) x,
                acc = inout(vreg) acc, scale = in(vreg) scale, lane = const LANE,
                options(nomem, nostack, preserves_flags)
            );
            acc
        } else {
            vfmaq_laneq_f32::<LANE>(acc, vcvtq_f32_s32(integer_dot::<false>(w, x)), scale)
        }
    }
}

#[inline(always)]
unsafe fn kernel<const SDOT: bool>(x: Input<'_>, w: Rows<'_>) -> Scores {
    // SAFETY: loads cover weight bytes 6..22 or activation bytes 2..34,
    // entirely within fixed-width blocks. The wrapper checks instruction support.
    unsafe {
        let mut acc = [[[vdupq_n_f32(0.); 2]; 4]; 2];
        let [x0, x1, x2, x3] = x;
        // Process independent rows without ever combining their FMA chains.
        // Zip ensures even malformed internal lengths cannot read out of bounds.
        for (((((a, b), t0), t1), t2), t3) in w[0].iter().zip(w[1]).zip(x0).zip(x1).zip(x2).zip(x3)
        {
            let xs = scales([half_bits(t0), half_bits(t1), half_bits(t2), half_bits(t3)]);
            let ws = scales([half_bits(a), half_bits(b), 0, 0]);
            let factor = [vmulq_laneq_f32::<0>(xs, ws), vmulq_laneq_f32::<1>(xs, ws)];
            let weights = [a, b].map(|row| {
                let q = vld1q_u8(row.as_ptr().add(6));
                [
                    expand(vandq_u8(q, vdupq_n_u8(15)), row[2], row[3]),
                    expand(vshrq_n_u8::<4>(q), row[4], row[5]),
                ]
            });
            // Immediate lanes keep the scales in two vector registers.
            macro_rules! token {
                ($i:literal,$x:expr) => {
                    let u = vld1q_s8($x.as_ptr().add(2).cast());
                    let v = vld1q_s8($x.as_ptr().add(18).cast());
                    for r in 0..2 {
                        let [lo, hi] = weights[r];
                        let y = &mut acc[r][$i];
                        y[0] = accumulate::<SDOT, $i>(y[0], lo, u, factor[r]);
                        y[1] = accumulate::<SDOT, $i>(y[1], hi, v, factor[r]);
                    }
                };
            }
            token!(0, t0);
            token!(1, t1);
            token!(2, t2);
            token!(3, t3);
        }
        acc.map(|row| row.map(|v| reduce(v)))
    }
}
