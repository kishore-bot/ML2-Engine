//! Checked row kernels. The portable implementation defines rounding order.

pub(super) fn rms(input: Option<&[f32]>, out: &mut [f32], weights: &[f32], eps: f32) {
    assert!(!out.is_empty() && weights.len() == out.len());
    assert!(input.is_none_or(|x| x.len() == out.len()));
    let scale = super::norm_scale(input.unwrap_or(out), eps);
    if let Some(x) = input {
        for ((y, v), a) in out.iter_mut().zip(x).zip(weights) {
            *y = *v * scale * a;
        }
    } else {
        for (y, a) in out.iter_mut().zip(weights) {
            *y = *y * scale * a;
        }
    }
}

pub(super) fn conv3(
    abc: &[f32],
    kernel: &[f32],
    old: &mut [f32],
    last: &mut [f32],
    out: &mut [f32],
) -> super::Result<()> {
    let n = out.len();
    if n == 0 || old.len() != n || last.len() != n || abc.len() != 3 * n || kernel.len() != 3 * n {
        return Err("invalid three-tap convolution shape".into());
    }
    conv3_reference(abc, kernel, old, last, out);
    Ok(())
}

fn conv3_reference(
    abc: &[f32],
    kernel: &[f32],
    old: &mut [f32],
    last: &mut [f32],
    out: &mut [f32],
) {
    let n = out.len();
    for j in 0..n {
        let bx = abc[j] * abc[j + 2 * n];
        out[j] = bx.mul_add(
            kernel[3 * j + 2],
            last[j].mul_add(kernel[3 * j + 1], old[j] * kernel[3 * j]),
        ) * abc[j + n];
        old[j] = last[j];
        last[j] = bx;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn bits(x: &[f32]) -> Vec<u32> {
        x.iter().map(|v| v.to_bits()).collect()
    }

    #[test]
    fn ordered_norm_and_sliding_history_match_at_vector_tails() {
        for n in [1, 3, 4, 5, 31, 64, 128, 2048] {
            let mut old = vec![0.; n];
            let mut last = old.clone();
            let mut expected_old = old.clone();
            let mut expected_last = old.clone();
            let mut out = old.clone();
            let mut expected = out.clone();
            let row = |seed: usize| {
                (0..3 * n)
                    .map(|i| ((i * 3571 + seed * 23) % 401) as f32 / 37. - 5.)
                    .collect::<Vec<_>>()
            };
            let kernel = row(77);
            for step in 0..9 {
                let abc = row(step);
                conv3_reference(
                    &abc,
                    &kernel,
                    &mut expected_old,
                    &mut expected_last,
                    &mut expected,
                );
                conv3(&abc, &kernel, &mut old, &mut last, &mut out).unwrap();
                assert_eq!(bits(&old), bits(&expected_old));
                assert_eq!(bits(&last), bits(&expected_last));
                assert_eq!(bits(&out), bits(&expected));
                let scale = super::super::norm_scale(&expected, 1e-5);
                let reference: Vec<_> = expected
                    .iter()
                    .zip(&kernel)
                    .map(|(x, w)| x * scale * w)
                    .collect();
                rms(Some(&expected), &mut out, &kernel[..n], 1e-5);
                assert_eq!(bits(&out), bits(&reference));
                rms(None, &mut expected, &kernel[..n], 1e-5);
                assert_eq!(bits(&expected), bits(&reference));
            }
            assert!(conv3(&kernel[1..], &kernel, &mut old, &mut last, &mut out).is_err());
        }
    }
}
