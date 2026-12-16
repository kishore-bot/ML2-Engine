//! Armv8-A NEON supports FP16 storage conversions independently of FP16 arithmetic.
use std::arch::{aarch64::*, asm};

pub(super) fn standard_fp() -> bool {
    let fpcr: u64;
    // Use scalar conversion under nonstandard half format, flushing, rounding or traps.
    unsafe {
        asm!("mrs {}, fpcr",out(reg) fpcr,options(nomem,nostack,preserves_flags));
    }
    fpcr & ((1 << 26) | (1 << 24) | (3 << 22) | (1 << 19) | (1 << 15) | (31 << 8)) == 0
}

#[inline(always)]
unsafe fn round(mut x: float32x4_t) -> float32x4_t {
    // Preserve the FP32 computation and round to binary16 only at the same
    // points as encode_half followed by decode_half.
    unsafe {
        asm!("fcvtn {x:v}.4h, {x:v}.4s","fcvtl {x:v}.4s, {x:v}.4h",
             x=inout(vreg) x,options(nomem,nostack,preserves_flags));
    }
    x
}

#[inline]
pub(super) fn unpack(src: &[u16], dst: &mut [f32]) {
    debug_assert_eq!(src.len(), dst.len());
    debug_assert!(src.len().is_multiple_of(4));
    for (bits, out) in src
        .as_chunks::<4>()
        .0
        .iter()
        .zip(dst.as_chunks_mut::<4>().0)
    {
        // Each pair of chunks covers exactly four input and four output lanes.
        unsafe {
            let input = vld1_u16(bits.as_ptr());
            let value: float32x4_t;
            asm!("fcvtl {v:v}.4s, {h:v}.4h",v=out(vreg) value,h=in(vreg) input,
                 options(nomem,nostack,preserves_flags));
            vst1q_f32(out.as_mut_ptr(), value);
        }
    }
}

pub(super) fn blocked() -> bool {
    static ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ENABLED.get_or_init(|| std::env::var("ML2_ARM_ATTN_BLOCK").as_deref() == Ok("1"))
}

// Four independent reduction chains hide the latency of FP16 conversions.
// Keep both rounding boundaries from the scalar and baseline NEON kernels.
#[inline]
pub(super) fn update_block<const RESCALE: bool>(
    row: &mut [f32],
    value: &[f32],
    factor: f32,
) -> Result<(), &'static str> {
    assert_eq!(row.len(), value.len());
    assert!(row.len().is_multiple_of(16));
    // SAFETY: Both slices contain complete chunks of 16 elements. The four
    // vector offsets 0, 4, 8, 12 never extend beyond either chunk.
    unsafe {
        let mut peaks = [vdupq_n_f32(0.); 4];
        for (dst, src) in row
            .as_chunks_mut::<16>()
            .0
            .iter_mut()
            .zip(value.as_chunks::<16>().0)
        {
            for (i, peak) in peaks.iter_mut().enumerate() {
                let p = dst.as_mut_ptr().add(4 * i);
                let old = vld1q_f32(p);
                let x = vld1q_f32(src.as_ptr().add(4 * i));
                let next = if RESCALE {
                    vaddq_f32(x, round(vmulq_n_f32(old, factor)))
                } else {
                    vfmaq_n_f32(old, x, factor)
                };
                let y = round(next);
                *peak = vmaxq_f32(*peak, vabsq_f32(y));
                vst1q_f32(p, y);
            }
        }
        let peak = vmaxq_f32(vmaxq_f32(peaks[0], peaks[1]), vmaxq_f32(peaks[2], peaks[3]));
        if !vmaxvq_f32(peak).is_finite() {
            return Err("Q8 scale overflow");
        }
    }
    Ok(())
}

/// Keep 16 channels of an FP32 query head in NEON registers for a whole
/// visible page. Iterate weights in chronological order, including tails.
#[inline]
pub(super) fn accumulate_page(row: &mut [f32], values: &[[f32; 128]], weights: &[f32]) {
    assert!(matches!(row.len(), 64 | 128) && weights.len() <= values.len());
    // SAFETY: A 64/128-channel row is a multiple of 16. Each source spans
    // 128 elements, so each channel block is within the source and destination.
    unsafe {
        for (j, dst) in row.as_chunks_mut::<16>().0.iter_mut().enumerate() {
            let mut acc: [_; 4] = std::array::from_fn(|i| vld1q_f32(dst.as_ptr().add(i * 4)));
            for (v, &weight) in values.iter().zip(weights) {
                let p = v.as_ptr().add(j * 16);
                for (i, a) in acc.iter_mut().enumerate() {
                    *a = vfmaq_n_f32(*a, vld1q_f32(p.add(i * 4)), weight);
                }
            }
            for (i, a) in acc.into_iter().enumerate() {
                vst1q_f32(dst.as_mut_ptr().add(i * 4), a);
            }
        }
    }
}

#[inline]
pub(super) fn update<const RESCALE: bool>(
    row: &mut [f32],
    value: &[f32],
    factor: f32,
) -> Result<(), &'static str> {
    debug_assert_eq!(row.len(), value.len());
    debug_assert!(row.len().is_multiple_of(4));
    // Four independent accumulators. The maximum propagates NaNs and infinity
    // from any invalid half result. The previous cache always contains finite halves.
    unsafe {
        let mut peak = vdupq_n_f32(0.);
        for (dst, src) in row
            .as_chunks_mut::<4>()
            .0
            .iter_mut()
            .zip(value.as_chunks::<4>().0)
        {
            let old = vld1q_f32(dst.as_ptr());
            let x = vld1q_f32(src.as_ptr());
            let next = if RESCALE {
                vaddq_f32(x, round(vmulq_n_f32(old, factor)))
            } else {
                vfmaq_n_f32(old, x, factor)
            };
            let y = round(next);
            peak = vmaxq_f32(peak, vabsq_f32(y));
            vst1q_f32(dst.as_mut_ptr(), y);
        }
        if !vmaxvq_f32(peak).is_finite() {
            return Err("Q8 scale overflow");
        }
    }
    Ok(())
}

pub(super) fn paired_scores() -> bool {
    static ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ENABLED.get_or_init(|| {
        !ml_tensor::quant::arm_reference()
            && std::env::var("ML2_ARM_ATTN_PAIR").as_deref() == Ok("1")
    })
}

/// Two GQA heads use the same key. Keep separate 32-lane accumulators
/// and the original reduction tree so their softmax histories stay exact.
#[inline]
pub(super) fn dot_pair(queries: &[f32], key: &[f32]) -> [f32; 2] {
    assert!(matches!(key.len(), 64 | 128) && queries.len() == 2 * key.len());
    let (left, right) = queries.split_at(key.len());
    // SAFETY: slices have equal length, a multiple of 32. Every vector
    // loads four elements within one 32-element chunk. ARM64 has NEON.
    unsafe {
        let mut a = [vdupq_n_f32(0.); 8];
        let mut b = a;
        for ((q, r), k) in left
            .as_chunks::<32>()
            .0
            .iter()
            .zip(right.as_chunks::<32>().0)
            .zip(key.as_chunks::<32>().0)
        {
            for i in 0..8 {
                let shared = vld1q_f32(k.as_ptr().add(4 * i));
                a[i] = vfmaq_f32(a[i], vld1q_f32(q.as_ptr().add(4 * i)), shared);
                b[i] = vfmaq_f32(b[i], vld1q_f32(r.as_ptr().add(4 * i)), shared);
            }
        }
        [reduce(a), reduce(b)]
    }
}

#[inline(always)]
fn reduce<const VECTORS: usize>(acc: [float32x4_t; VECTORS]) -> f32 {
    const {
        assert!(VECTORS == 4 || VECTORS == 8);
    }
    // SAFETY: NEON is available on ARM64. The constant bounds above
    // ensure all four pair reductions read complete vectors.
    unsafe {
        let [a, b, c, d] = std::array::from_fn(|i| {
            if VECTORS == 8 {
                vaddq_f32(acc[i], acc[i + 4])
            } else {
                acc[i]
            }
        });
        let lanes = vaddq_f32(vaddq_f32(a, c), vaddq_f32(b, d));
        let halves = vpadd_f32(vget_low_f32(lanes), vget_high_f32(lanes));
        vget_lane_f32::<0>(halves) + vget_lane_f32::<1>(halves)
    }
}

/// Standard ML2 keeps 32 FMA lanes. The Android baseline ggml build
/// converts FP16 inputs to FP32 and uses four NEON vectors (16 lanes).
#[inline(always)]
pub(super) fn dot(query: &[f32], key: &[f32]) -> f32 {
    if ml_tensor::quant::arm_reference() {
        dot_ordered::<16, 4>(query, key)
    } else {
        dot_ordered::<32, 8>(query, key)
    }
}

#[inline(always)]
fn dot_ordered<const WIDTH: usize, const VECTORS: usize>(query: &[f32], key: &[f32]) -> f32 {
    const {
        assert!(matches!(WIDTH, 16 | 32) && WIDTH == VECTORS * 4);
    }
    assert!(matches!(query.len(), 64 | 128) && query.len() == key.len());
    // SAFETY: AArch64 Android supports NEON. Chunk boundaries prove all
    // four-float loads stay inside a full chunk (WIDTH == VECTORS * 4).
    unsafe {
        let mut acc = [vdupq_n_f32(0.); VECTORS];
        for (q, k) in query
            .as_chunks::<WIDTH>()
            .0
            .iter()
            .zip(key.as_chunks::<WIDTH>().0)
        {
            for (i, a) in acc.iter_mut().enumerate() {
                *a = vfmaq_f32(
                    *a,
                    vld1q_f32(q.as_ptr().add(i * 4)),
                    vld1q_f32(k.as_ptr().add(i * 4)),
                );
            }
        }
        reduce(acc)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn paired_heads_keep_independent_rounding() {
        for d in [64, 128] {
            for i in 1..=64 {
                let queries: Vec<_> = (0..2 * d)
                    .map(|j| ((i * 47 + j * 31) % 197) as f32 / 11. - 8.)
                    .collect();
                let key: Vec<_> = (0..d)
                    .map(|j| ((i * 5 + 11 * j) % 127) as f32 / 7. - 10.)
                    .collect();
                let expected = [
                    super::super::dot(&queries[..d], &key),
                    super::super::dot(&queries[d..], &key),
                ];
                assert_eq!(
                    dot_pair(&queries, &key).map(f32::to_bits),
                    expected.map(f32::to_bits)
                );
            }
        }
    }

    #[test]
    fn neon_scores_match_scalar_order() {
        for n in [64, 128] {
            for sample in 1..=80 {
                let a: Vec<_> = (0..n)
                    .map(|i| ((i * 113 + sample * 7) % 321) as f32 / 37.0 - 4.5)
                    .collect();
                let b: Vec<_> = (0..n)
                    .map(|i| ((i * 19 + sample * 17) % 577) as f32 / 12.9 - 23.0)
                    .collect();
                assert_eq!(
                    dot_ordered::<32, 8>(&a, &b).to_bits(),
                    super::super::dot(&a, &b).to_bits()
                );
                let mut sums = [0f32; 16];
                for (i, (&x, &y)) in a.iter().zip(&b).enumerate() {
                    sums[i % 16] = x.mul_add(y, sums[i % 16]);
                }
                for half in [8, 4] {
                    for j in 0..half {
                        sums[j] += sums[j + half];
                    }
                }
                let expected = (sums[0] + sums[1]) + (sums[2] + sums[3]);
                assert_eq!(dot_ordered::<16, 4>(&a, &b).to_bits(), expected.to_bits());
            }
        }
    }
    #[test]
    fn blocked_updates_match_baseline_rounding_and_check_overflow() {
        let mut row = [0.; 128];
        let mut blocked = row;
        for i in 0..32 {
            let values: [f32; 128] = std::array::from_fn(|j| ((i * 127 + j) as f32 / 23.).sin());
            if i % 3 == 0 {
                update::<true>(&mut row, &values, 0.2345).unwrap();
                update_block::<true>(&mut blocked, &values, 0.2345).unwrap();
            } else {
                update::<false>(&mut row, &values, 0.973).unwrap();
                update_block::<false>(&mut blocked, &values, 0.973).unwrap();
            }
            assert_eq!(row.map(f32::to_bits), blocked.map(f32::to_bits));
        }
        for index in [0, 4, 8, 15, 127] {
            let mut values = [0.; 128];
            values[index] = 65536.;
            assert!(update_block::<false>(&mut [0.; 128], &values, 1.).is_err());
        }
    }

    #[test]
    fn page_preserves_fma_order_for_partial_causal_tails() {
        let values: [[f32; 128]; 16] =
            std::array::from_fn(|r| std::array::from_fn(|j| ((r * 101 + j) as f32 / 37.).cos()));
        let weights: [f32; 16] = std::array::from_fn(|i| 1. / (i + 3) as f32);
        for d in [64, 128] {
            for n in 1..=16 {
                let mut expected = [0.123; 128];
                let mut actual = expected;
                for (v, &w) in values.iter().zip(&weights[..n]) {
                    super::super::wide_update::<false>(&mut expected[..d], &v[..d], w);
                }
                accumulate_page(&mut actual[..d], &values, &weights[..n]);
                assert_eq!(expected.map(f32::to_bits), actual.map(f32::to_bits));
            }
        }
    }

    #[test]
    fn round_trip_and_overflow() {
        assert!(standard_fp());
        let raw: Vec<_> = (0u16..=u16::MAX)
            .filter(|&x| x & 0x7c00 != 0x7c00)
            .collect();
        let mut decoded = vec![0.; raw.len()];
        unpack(&raw, &mut decoded);
        for (&bits, &x) in raw.iter().zip(&decoded) {
            assert_eq!(x.to_bits(), super::super::unpack(bits).to_bits());
        }
        let mut dst = [0.; 4];
        update::<false>(
            &mut dst,
            &[2f32.powi(-25), -2f32.powi(-24), 65504., 1.0004883],
            1.,
        )
        .unwrap();
        assert_eq!(dst, [0., -2f32.powi(-24), 65504., 1.]);
        assert!(update::<false>(&mut dst, &[0., 0., 16., 0.], 1.).is_err());
        assert!(update::<true>(&mut [0.; 4], &[0., f32::NAN, 0., 0.], 0.).is_err());
    }
}
