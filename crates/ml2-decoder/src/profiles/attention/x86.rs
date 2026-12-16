//! x86-64 grouped attention. Keep the reference lane and half-rounding order.
use std::arch::{asm, x86_64::*};

pub(super) fn available() -> bool {
    if !(is_x86_feature_detected!("f16c")
        && is_x86_feature_detected!("avx2")
        && is_x86_feature_detected!("fma"))
    {
        return false;
    }
    // Respect caller-selected rounding, exception masks, FTZ and DAZ modes.
    let mut csr = 0u32;
    unsafe {
        asm!("stmxcsr [{p}]",p=in(reg) &mut csr,options(nostack,preserves_flags));
    }
    csr & 0xffc0 == 0x1f80
}

#[target_feature(enable = "avx2,f16c,fma")]
pub(super) unsafe fn unpack(src: &[u16], dst: &mut [f32]) {
    debug_assert_eq!(src.len(), dst.len());
    debug_assert!(src.len().is_multiple_of(8));
    for (a, b) in src
        .as_chunks::<8>()
        .0
        .iter()
        .zip(dst.as_chunks_mut::<8>().0)
    {
        // Unaligned loads and stores cover exactly one chunk each.
        unsafe {
            let half = _mm_loadu_si128(a.as_ptr().cast());
            _mm256_storeu_ps(b.as_mut_ptr(), _mm256_cvtph_ps(half));
        }
    }
}

#[target_feature(enable = "avx2,f16c,fma")]
pub(super) unsafe fn dot(q: &[f32], k: &[f32]) -> f32 {
    debug_assert_eq!(q.len(), k.len());
    debug_assert!(q.len().is_multiple_of(32));
    let mut lanes = [_mm256_setzero_ps(); 4];
    for (a, b) in q.as_chunks::<32>().0.iter().zip(k.as_chunks::<32>().0) {
        for (i, acc) in lanes.iter_mut().enumerate() {
            // Four independent vectors of eight lanes per 32-channel chunk.
            unsafe {
                let x = _mm256_loadu_ps(a.as_ptr().add(8 * i));
                let y = _mm256_loadu_ps(b.as_ptr().add(8 * i));
                *acc = _mm256_fmadd_ps(x, y, *acc);
            }
        }
    }
    let sum = _mm256_add_ps(
        _mm256_add_ps(lanes[0], lanes[2]),
        _mm256_add_ps(lanes[1], lanes[3]),
    );
    let four = _mm_add_ps(_mm256_castps256_ps128(sum), _mm256_extractf128_ps::<1>(sum));
    let mut v = [0f32; 4];
    unsafe { _mm_storeu_ps(v.as_mut_ptr(), four) };
    (v[0] + v[1]) + (v[2] + v[3])
}

#[target_feature(enable = "avx2,f16c,fma")]
pub(super) unsafe fn update<const RESCALE: bool>(
    row: &mut [f32],
    value: &[f32],
    factor: f32,
) -> Result<(), &'static str> {
    debug_assert_eq!(row.len(), value.len());
    debug_assert!(row.len().is_multiple_of(8));
    let weight = _mm256_set1_ps(factor);
    let mut bad = _mm_setzero_si128();
    let exponent = _mm_set1_epi16(0x7c00);
    for (dst, src) in row
        .as_chunks_mut::<8>()
        .0
        .iter_mut()
        .zip(value.as_chunks::<8>().0)
    {
        // The caller supplies finite binary16 values and a softmax factor in [0,1].
        unsafe {
            let old = _mm256_loadu_ps(dst.as_ptr());
            let x = _mm256_loadu_ps(src.as_ptr());
            let next = if RESCALE {
                let previous = _mm256_cvtps_ph::<0>(_mm256_mul_ps(old, weight));
                _mm256_add_ps(x, _mm256_cvtph_ps(previous))
            } else {
                _mm256_fmadd_ps(x, weight, old)
            };
            let half = _mm256_cvtps_ph::<0>(next);
            bad = _mm_or_si128(
                bad,
                _mm_cmpeq_epi16(_mm_and_si128(half, exponent), exponent),
            );
            _mm256_storeu_ps(dst.as_mut_ptr(), _mm256_cvtph_ps(half));
        }
    }
    if _mm_movemask_epi8(bad) != 0 {
        return Err("Q8 scale overflow");
    }
    Ok(())
}

#[test]
fn finite_halves_rounding_and_invalid_outputs() {
    if !available() {
        return;
    }
    let raw: Vec<_> = (0..=u16::MAX)
        .filter(|bits| bits & 0x7c00 != 0x7c00)
        .collect();
    let mut decoded = vec![0.; raw.len()];
    // Features checked above. Exercise both signs, subnormals, ties and overflow.
    unsafe {
        unpack(&raw, &mut decoded);
        for (&bits, &v) in raw.iter().zip(&decoded) {
            assert_eq!(v.to_bits(), super::unpack(bits).to_bits());
        }
        let mut row = [0.; 8];
        update::<false>(
            &mut row,
            &[
                2f32.powi(-25),
                -2f32.powi(-24),
                1.0004883,
                65504.,
                0.,
                0.,
                0.,
                0.,
            ],
            1.,
        )
        .unwrap();
        assert_eq!(row[..4], [0., -2f32.powi(-24), 1., 65504.]);
        assert!(update::<false>(&mut row, &[16.; 8], 1.).is_err());
        assert!(update::<true>(&mut [0.; 8], &[f32::NAN; 8], 0.).is_err());
    }
}
