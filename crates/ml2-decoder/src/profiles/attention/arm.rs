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

/// Scores of one query head against a page of keys, two keys per pass. Each
/// score has the reduction order of `dot`. Returns the highest score, or None
/// if any is not finite.
#[inline]
/// FP16 rows of one page as FP32 columns: `cols[channel][row]`. Missing rows
/// become zeros.
pub(super) fn unpack_columns(rows: &[&[u16]], cols: &mut [[f32; 16]]) {
    let blank = [0u16; 128];
    let d = cols.len();
    assert!(rows.len() <= 16 && d <= 128 && d.is_multiple_of(4));
    assert!(rows.iter().all(|r| r.len() == d));
    for at in (0..16).step_by(4) {
        let four: [&[u16]; 4] =
            std::array::from_fn(|i| rows.get(at + i).copied().unwrap_or(&blank[..d]));
        for (c, out) in cols.as_chunks_mut::<4>().0.iter_mut().enumerate() {
            // SAFETY: every row holds `d` values and `4 * c + 4 <= d`. Each
            // store covers columns `at..at + 4` of a row of sixteen.
            unsafe {
                let [a, b, c, d] = four.map(|row| {
                    let input = vld1_u16(row.as_ptr().add(4 * c));
                    let value: float32x4_t;
                    asm!("fcvtl {v:v}.4s, {h:v}.4h", v = out(vreg) value, h = in(vreg) input,
                         options(nomem, nostack, preserves_flags));
                    value
                });
                let (ab, cd) = (vtrnq_f32(a, b), vtrnq_f32(c, d));
                let low = |x, y| vcombine_f32(vget_low_f32(x), vget_low_f32(y));
                let high = |x, y| vcombine_f32(vget_high_f32(x), vget_high_f32(y));
                let turned = [
                    low(ab.0, cd.0),
                    low(ab.1, cd.1),
                    high(ab.0, cd.0),
                    high(ab.1, cd.1),
                ];
                for (row, value) in out.iter_mut().zip(turned) {
                    vst1q_f32(row.as_mut_ptr().add(at), value);
                }
            }
        }
    }
}

/// Dot products of some heads with the sixteen keys of a page. A score adds
/// its channels in order, one fused step each, so it does not depend on the
/// heads computed next to it.
pub(super) fn column_scores<const H: usize>(
    heads: [&[f32]; H],
    cols: &[[f32; 16]],
    out: &mut [[f32; 16]],
) {
    assert!(heads.iter().all(|h| h.len() == cols.len()) && out.len() == H);
    assert!(cols.len().is_multiple_of(4));
    // SAFETY: each head has one value per column, read four at a time, and a
    // column holds four vectors.
    unsafe {
        let mut acc = [[vdupq_n_f32(0.); 4]; H];
        for (c, four) in cols.as_chunks::<4>().0.iter().enumerate() {
            let q = heads.map(|h| vld1q_f32(h.as_ptr().add(4 * c)));
            macro_rules! channel {
                ($lane:literal) => {
                    let key: [_; 4] =
                        std::array::from_fn(|i| vld1q_f32(four[$lane].as_ptr().add(4 * i)));
                    for (acc, &q) in acc.iter_mut().zip(&q) {
                        for (a, &k) in acc.iter_mut().zip(&key) {
                            *a = vfmaq_laneq_f32::<$lane>(*a, k, q);
                        }
                    }
                };
            }
            channel!(0);
            channel!(1);
            channel!(2);
            channel!(3);
        }
        for (out, acc) in out.iter_mut().zip(acc) {
            for (i, a) in acc.into_iter().enumerate() {
                vst1q_f32(out.as_mut_ptr().add(4 * i), a);
            }
        }
    }
}

/// Scale the scores in use and return the highest, None if one is not finite.
pub(super) fn peak(scores: &mut [f32], scale: f32) -> Option<f32> {
    let (mut peak, mut finite) = (f32::NEG_INFINITY, true);
    for s in scores {
        *s *= scale;
        finite &= s.is_finite();
        peak = peak.max(*s);
    }
    finite.then_some(peak)
}

/// Replace scores by exp(score - peak) and return their sum. Every query sees
/// the same lanes whatever else its batch holds, so results do not depend on
/// batching. Below e^-86 a weight is zero.
#[inline]
pub(super) fn weights(scores: &mut [f32; 16], count: usize, peak: f32) -> f32 {
    scores[count..].fill(f32::NEG_INFINITY);
    // SAFETY: The array holds four complete vectors. ARM64 has NEON.
    unsafe {
        let mut sum = vdupq_n_f32(0.);
        for lane in scores.as_chunks_mut::<4>().0 {
            let y = exp(vsubq_f32(vld1q_f32(lane.as_ptr()), vdupq_n_f32(peak)));
            sum = vaddq_f32(sum, y);
            vst1q_f32(lane.as_mut_ptr(), y);
        }
        vaddvq_f32(sum)
    }
}

/// Same polynomial as `gate_exp`, for inputs of at most zero.
#[inline(always)]
unsafe fn exp(x: float32x4_t) -> float32x4_t {
    // SAFETY: the caller runs on ARM64, which has NEON.
    unsafe {
        let c = |bits: u32| vdupq_n_f32(f32::from_bits(bits));
        let tiny = vcltq_f32(x, vdupq_n_f32(-86.));
        let x = vmaxq_f32(x, vdupq_n_f32(-86.));
        let n = vrndnq_f32(vmulq_n_f32(x, std::f32::consts::LOG2_E));
        let r = vfmsq_f32(x, n, c(0x3f317200));
        let r = vfmsq_f32(r, n, c(0x35bfbe8e));
        let power = vreinterpretq_f32_s32(vshlq_n_s32::<23>(vaddq_s32(
            vcvtq_s32_f32(n),
            vdupq_n_s32(127),
        )));
        let square = vmulq_f32(r, r);
        let high = vfmaq_f32(c(0x3d2b9f17), c(0x3c072010), r);
        let middle = vfmaq_f32(c(0x3efffedb), c(0x3e2aaf33), r);
        let poly = vfmaq_f32(
            vmulq_f32(r, c(0x3f7ffff6)),
            vfmaq_f32(middle, high, square),
            square,
        );
        let y = vfmaq_f32(power, power, poly);
        vreinterpretq_f32_u32(vbicq_u32(vreinterpretq_u32_f32(y), tiny))
    }
}

/// Keep 32 channels of an FP32 query head in NEON registers for a whole
/// visible page. Iterate weights in chronological order, including tails.
#[inline]
pub(super) fn accumulate_page(row: &mut [f32], values: &[[f32; 128]], weights: &[f32]) {
    assert!(matches!(row.len(), 64 | 128) && weights.len() <= values.len());
    // SAFETY: A 64/128-channel row is a multiple of 32. Each source spans
    // 128 elements, so each channel block is within the source and destination.
    unsafe {
        for (j, dst) in row.as_chunks_mut::<32>().0.iter_mut().enumerate() {
            let mut acc: [_; 8] = std::array::from_fn(|i| vld1q_f32(dst.as_ptr().add(i * 4)));
            for (v, &weight) in values.iter().zip(weights) {
                let p = v.as_ptr().add(j * 32);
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
    assert_eq!(queries.len(), 2 * key.len());
    let (left, right) = queries.split_at(key.len());
    dot_shared(key, left, right)
}

/// `dot` of one vector with two others, loading the shared one once.
#[inline(always)]
fn dot_shared(key: &[f32], left: &[f32], right: &[f32]) -> [f32; 2] {
    let d = key.len();
    assert!(matches!(d, 64 | 128) && left.len() == d && right.len() == d);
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
    fn column_scores_and_weights_match_wide_math() {
        for d in [64, 128] {
            let head: Vec<f32> = (0..d).map(|i| ((i * 7) as f32 * 0.31).sin()).collect();
            let keys: [[f32; 128]; 16] =
                std::array::from_fn(|r| std::array::from_fn(|j| ((r * 37 + j) as f32).cos()));
            for count in 1..=16 {
                let half = keys.map(|k| k.map(|x| ml_tensor::quant::encode_half(x).unwrap()));
                let rows: Vec<&[u16]> = half[..count].iter().map(|k| &k[..d]).collect();
                let mut cols = [[f32::NAN; 16]; 128];
                unpack_columns(&rows, &mut cols[..d]);
                let other: Vec<f32> = head.iter().map(|x| 1. - x).collect();
                let mut four = [[f32::NAN; 16]; 4];
                column_scores([&other, &head, &other, &head], &cols[..d], &mut four);
                let mut two = [[f32::NAN; 16]; 2];
                column_scores([&head, &other], &cols[..d], &mut two);
                let mut one = [[f32::NAN; 16]];
                column_scores([&head], &cols[..d], &mut one);
                let mut scores = one[0];
                for same in [four[1], four[3], two[0]] {
                    assert_eq!(same.map(f32::to_bits), scores.map(f32::to_bits));
                }
                assert_eq!(four[0].map(f32::to_bits), two[1].map(f32::to_bits));
                let peak = peak(&mut scores[..count], 0.125).unwrap();
                for (s, key) in scores[..count].iter().zip(&half) {
                    let pairs = head.iter().zip(key);
                    let sum = pairs.fold(0f32, |sum, (&q, &k)| {
                        super::super::unpack(k).mul_add(q, sum)
                    });
                    assert_eq!(s.to_bits(), (sum * 0.125).to_bits());
                    assert!(*s <= peak);
                }
                assert!(scores[count..].iter().all(|&s| s == 0.));
                let before = scores;
                let sum = weights(&mut scores, count, peak);
                let mut wide = 0f64;
                for (i, w) in scores.iter().enumerate() {
                    if i < count {
                        let y = f64::from(before[i] - peak).exp();
                        assert!((f64::from(*w) - y).abs() <= y * 2.5e-7, "{w} {y}");
                        wide += y;
                    } else {
                        assert_eq!(*w, 0.);
                    }
                }
                assert!((f64::from(sum) - wide).abs() < wide * 1e-6);
            }
        }
        // The whole range, both ends included.
        for i in 0..=8600 {
            let x = -(i as f32) / 100.;
            let mut s = [x; 16];
            weights(&mut s, 16, 0.);
            let y = f64::from(x).exp();
            assert!((f64::from(s[0]) - y).abs() <= y * 2.5e-7, "{x}");
        }
        let mut s = [f32::NEG_INFINITY; 16];
        (s[0], s[1], s[2]) = (0., -86.5, -1e30);
        assert_eq!(weights(&mut s, 16, 0.), 1.);
        assert_eq!(s[..3], [1., 0., 0.]);
        for bad in [f32::INFINITY, f32::NAN] {
            assert!(peak(&mut [1., bad, 0.], 1.).is_none());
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
