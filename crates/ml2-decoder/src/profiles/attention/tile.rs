//! Up to `QUERIES` causal queries reuse one decoded 16-position page per KV
//! head. Over a long text most of the time goes into reading the pages, and
//! sharing them does not change the steps or the bits of any query.
//! Only the page, 16 scores and running normalizers are materialized.
use super::super::kv::PAGE;
use super::{PagedKv, Result, dot};
/// Most queries that share one pass over the pages. More of them no longer fit
/// the first cache level next to a page and take longer.
pub(super) const QUERIES: usize = 24;

pub(super) fn enabled(cache: &PagedKv, visible: usize) -> bool {
    cache.split() || !cache.exact_prefix(visible) || chosen()
}

/// Whether this code also reads uncompressed pages.
pub(super) fn chosen() -> bool {
    static TILED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *TILED.get_or_init(|| match std::env::var("ML2_ATTN_TILED").as_deref() {
        Ok("1") => true,
        Ok(_) => false,
        // On SM7635 it takes far less time than the FP16 running sums.
        Err(_) => cfg!(target_arch = "aarch64") && !ml_tensor::quant::arm_reference(),
    })
}

fn rescale(acc: &mut [f32], mass: &mut f32, factor: f32) {
    for x in acc.iter_mut() {
        *x *= factor;
    }
    *mass *= factor;
}

pub(super) fn block(
    q: &[&[f32]],
    cache: &PagedKv,
    d: usize,
    width: usize,
    visible: usize,
    group_start: usize,
    out: &mut [&mut [f32]],
) -> Result<()> {
    if q.is_empty()
        || q.len() > QUERIES
        || q.len() != out.len()
        || visible == 0
        || visible > cache.len()
        || q.len() - 1 > cache.len() - visible
        || !matches!(d, 64 | 128)
        || width == 0
        || cache.width() != width
        || !width.is_multiple_of(d)
        || q[0].is_empty()
        || !q[0].len().is_multiple_of(width)
    {
        return Err("invalid tiled attention shape".into());
    }
    let ratio = q[0].len() / width;
    let groups = out[0].len() / (ratio * d);
    if groups == 0
        || group_start > width / d
        || groups > width / d - group_start
        || ratio > 64
        || out.iter().any(|o| o.len() != groups * ratio * d)
        || q.iter().any(|r| r.len() != q[0].len())
    {
        return Err("invalid tiled query range".into());
    }
    let cold = cache.visible_packed(visible);
    // A compression boundary may split the queries. Split them before
    // reading shared K/V, so a future query never changes earlier scores.
    if cache.visible_packed(visible + q.len() - 1) != cold {
        let cut = (1..q.len())
            .find(|i| cache.visible_packed(visible + i) != cold)
            .unwrap();
        let (left, right) = out.split_at_mut(cut);
        block(&q[..cut], cache, d, width, visible, group_start, left)?;
        return block(
            &q[cut..],
            cache,
            d,
            width,
            visible + cut,
            group_start,
            right,
        );
    }
    let scale = (d as f32).sqrt().recip();
    #[cfg(target_arch = "x86_64")]
    let avx = super::x86::available();
    #[cfg(target_arch = "aarch64")]
    let neon = super::arm::standard_fp();
    #[cfg(target_arch = "aarch64")]
    let mut columns = [[0f32; PAGE]; 128];
    #[cfg(target_arch = "aarch64")]
    let mut scored = vec![[0f32; PAGE]; if neon { q.len() * ratio } else { 0 }];
    // Pages already in kernel order can be used in FP16 as they are.
    #[cfg(target_arch = "aarch64")]
    let half = neon && cache.split() && super::arm::half();
    #[cfg(target_arch = "aarch64")]
    let mut narrow = vec![0u16; if half { q.len() * ratio * d } else { 0 }];
    let mut keys = [[0f32; 128]; PAGE];
    let mut values = [[0f32; 128]; PAGE];
    let end = visible + q.len() - 1;
    for row in out.iter_mut() {
        row.fill(0.);
    }
    let mut unpack_ns = 0;
    for g in 0..groups {
        let mut states = vec![[(f32::NEG_INFINITY, 0f32); 64]; q.len()];
        #[cfg(target_arch = "aarch64")]
        for (query, out) in q.iter().zip(narrow.chunks_exact_mut(ratio * d)) {
            let source = (group_start + g) * ratio * d;
            super::arm::pack(&query[source..source + ratio * d], out);
        }
        for page in 0..end.div_ceil(PAGE) {
            let base = page * PAGE;
            let unpack_start = cache.profiling().then(std::time::Instant::now);
            let count = (end - base).min(PAGE);
            #[cfg(target_arch = "aarch64")]
            let mut rows: [&[u16]; PAGE] = [&[]; PAGE];
            #[cfg(target_arch = "aarch64")]
            let mut stored: [&[u16]; 2] = [&[]; 2];
            // Already in the order the kernels read.
            #[cfg(target_arch = "aarch64")]
            let straight = neon && cache.split();
            #[cfg(not(target_arch = "aarch64"))]
            let straight = false;
            #[cfg(target_arch = "aarch64")]
            if half {
                stored = cache.head(page, (group_start + g) * d)?;
            } else if straight {
                let [k, v] = cache.head(page, (group_start + g) * d)?;
                super::arm::unpack(k, columns[..d].as_flattened_mut());
                for (v, value) in v.chunks_exact(d).zip(&mut values[..count]) {
                    super::arm::unpack(v, &mut value[..d]);
                }
            }
            for t in 0..if straight { 0 } else { count } {
                #[cfg(target_arch = "aarch64")]
                if neon && page >= cold {
                    let [k, v] = cache.half_row(page, t, (group_start + g) * d, d)?;
                    rows[t] = k;
                    super::arm::unpack(v, &mut values[t][..d]);
                    continue;
                }
                cache.group(
                    page,
                    t,
                    page < cold,
                    (group_start + g) * d,
                    &mut keys[t][..d],
                    &mut values[t][..d],
                )?;
            }
            #[cfg(target_arch = "aarch64")]
            if neon && !straight {
                if page >= cold {
                    super::arm::unpack_columns(&rows[..count], &mut columns[..d]);
                } else {
                    for (c, column) in columns[..d].iter_mut().enumerate() {
                        *column = std::array::from_fn(|t| keys[t][c]);
                    }
                }
            }
            if let Some(start) = unpack_start {
                unpack_ns += start.elapsed().as_nanos() as u64;
            }
            #[cfg(target_arch = "aarch64")]
            if neon {
                // Queries that see nothing of this page come first. Heads are
                // scored four at a time, which the registers hold at once.
                let first = (base + 1).saturating_sub(visible);
                let head = |n: usize| {
                    let source = ((group_start + g) * ratio + n % ratio) * d;
                    &q[n / ratio][source..source + d]
                };
                let mut n = first * ratio;
                if half {
                    let cols = stored[0].as_chunks().0;
                    let head = |n: usize| &narrow[n * d..][..d];
                    while n < scored.len() {
                        let out = &mut scored[n..];
                        // SAFETY: `half` is set only with FP16 arithmetic.
                        unsafe {
                            if out.len() >= 4 {
                                let heads = [head(n), head(n + 1), head(n + 2), head(n + 3)];
                                super::arm::half_scores(heads, cols, &mut out[..4]);
                                n += 4;
                            } else {
                                super::arm::half_scores([head(n)], cols, &mut out[..1]);
                                n += 1;
                            }
                        }
                    }
                }
                let cols = &columns[..d];
                while n < scored.len() {
                    let out = &mut scored[n..];
                    n += match out.len() {
                        4.. => {
                            let heads = [head(n), head(n + 1), head(n + 2), head(n + 3)];
                            super::arm::column_scores(heads, cols, &mut out[..4]);
                            4
                        }
                        2.. => {
                            let heads = [head(n), head(n + 1)];
                            super::arm::column_scores(heads, cols, &mut out[..2]);
                            2
                        }
                        _ => {
                            super::arm::column_scores([head(n)], cols, &mut out[..1]);
                            1
                        }
                    };
                }
            }
            for (i, query) in q.iter().enumerate() {
                let count = (visible + i).saturating_sub(base).min(PAGE);
                if count == 0 {
                    continue;
                }
                for (h, (peak, mass)) in states[i][..ratio].iter_mut().enumerate() {
                    let source = ((group_start + g) * ratio + h) * d;
                    let head = &query[source..source + d];
                    let dest = (g * ratio + h) * d;
                    let acc = &mut out[i][dest..dest + d];
                    let mut next = *peak;
                    let mut scores = [0f32; PAGE];
                    #[cfg(target_arch = "aarch64")]
                    if neon {
                        scores = scored[i * ratio + h];
                        let mut high = super::arm::peak(&mut scores[..count], scale);
                        if half && high.is_none() {
                            // Too large for FP16, so score this head in FP32.
                            super::arm::unpack(stored[0], columns[..d].as_flattened_mut());
                            let out = std::slice::from_mut(&mut scores);
                            super::arm::column_scores([head], &columns[..d], out);
                            high = super::arm::peak(&mut scores[..count], scale);
                        }
                        let high = high.ok_or("non-finite tiled attention score")?;
                        if high > *peak {
                            rescale(acc, mass, (*peak - high).exp());
                            *peak = high;
                        }
                        let sum = super::arm::weights(&mut scores, count, *peak);
                        *mass += sum;
                        if half {
                            // A page without weight adds nothing.
                            if sum > 0. {
                                let values = &stored[1][..count * d];
                                // SAFETY: `half` is set only with FP16 arithmetic.
                                unsafe { super::arm::half_accumulate(acc, values, &scores, sum) };
                            }
                            continue;
                        }
                        super::arm::accumulate_page(acc, &values, &scores[..count]);
                        continue;
                    }
                    for (score, key) in scores[..count].iter_mut().zip(&keys) {
                        #[cfg(target_arch = "x86_64")]
                        let product = if avx {
                            // SAFETY: checked features, widths and FP mode.
                            unsafe { super::x86::dot(head, &key[..d]) }
                        } else {
                            dot(head, &key[..d])
                        };
                        #[cfg(not(target_arch = "x86_64"))]
                        let product = dot(head, &key[..d]);
                        *score = product * scale;
                        if !score.is_finite() {
                            return Err("non-finite tiled attention score".into());
                        }
                        next = next.max(*score);
                    }
                    if next > *peak {
                        rescale(acc, mass, (*peak - next).exp());
                        *peak = next;
                    }
                    for (&s, v) in scores[..count].iter().zip(&values) {
                        let weight = (s - next).exp();
                        *mass += weight;
                        #[cfg(target_arch = "x86_64")]
                        if avx {
                            // SAFETY: guarded AVX2 and FMA.
                            unsafe {
                                super::wide_avx::<false>(acc, &v[..d], weight);
                            }
                            continue;
                        }
                        super::wide_update::<false>(acc, &v[..d], weight);
                    }
                }
            }
        }
        for (row, state) in out.iter_mut().zip(&states) {
            for (h, &(_, mass)) in state[..ratio].iter().enumerate() {
                let dst = (g * ratio + h) * d;
                let inv = mass.recip();
                for y in &mut row[dst..dst + d] {
                    *y *= inv;
                }
            }
        }
    }
    cache.visit(groups, end, cold, unpack_ns);
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn tiled_group_splits_match_streaming_fp32_with_causal_tails() {
        for d in [64, 128] {
            let width = 2 * d;
            let mut kv = PagedKv::with_bits(width, 257, 16, 32).unwrap();
            for t in 0..257 {
                let row: Vec<_> = (0..width)
                    .map(|j| ((t * 11 + j * 3) as f32 * 0.012).cos())
                    .collect();
                kv.push(&row, &row).unwrap();
            }
            let mut q: Vec<_> = (0..width * 3).map(|i| (i as f32 * 0.03).sin()).collect();
            let mut full = vec![0.; q.len()];
            let mut second = full.clone();
            block(
                &[&q, &q],
                &kv,
                d,
                width,
                256,
                0,
                &mut [&mut full, &mut second],
            )
            .unwrap();
            for (visible, got) in [(256, &full), (257, &second)] {
                let mut expected = vec![0.; q.len()];
                super::super::accumulate_into::<true>(&q, &kv, d, width, visible, 0, &mut expected)
                    .unwrap();
                for (a, b) in got.iter().zip(expected) {
                    assert!((a - b).abs() < 2e-5);
                }
                let mut group = vec![0.; 3 * d];
                block(&[&q], &kv, d, width, visible, 1, &mut [&mut group]).unwrap();
                assert_eq!(&group, &got[3 * d..]);
            }
            q[0] = f32::INFINITY;
            assert!(block(&[&q], &kv, d, width, 1, 0, &mut [&mut full]).is_err());
        }
    }

    #[test]
    fn compressed_queries_are_batch_independent_across_visibility_boundaries() {
        for bits in [2, 4] {
            let mut kv = PagedKv::with_bits(64, 303, bits, 128).unwrap();
            let mut expected = Vec::new();
            let query = [0.4; 128];
            for t in 0..303 {
                let row: [f32; 64] =
                    std::array::from_fn(|i| ((t * 31 + i * 7) as f32 * 0.089).sin());
                kv.push(&row, &row).unwrap();
                if t >= 175 {
                    let mut one = [0.; 128];
                    block(&[&query], &kv, 64, 64, t + 1, 0, &mut [&mut one]).unwrap();
                    expected.push(one);
                }
            }
            for (i, rows) in expected.as_chunks::<4>().0.iter().enumerate() {
                let mut actual = [[0.; 128]; 4];
                block(
                    &[query.as_slice(); 4],
                    &kv,
                    64,
                    64,
                    176 + i * 4,
                    0,
                    &mut actual.each_mut().map(|a| a.as_mut_slice()),
                )
                .unwrap();
                assert_eq!(actual.as_slice(), rows);
            }
        }
    }

    #[test]
    fn shared_pages_give_every_query_the_bits_it_gets_alone() {
        for bits in [2, 4, 16] {
            let (d, width) = (64, 128);
            let mut kv = PagedKv::with_bits(width, 311, bits, 128).unwrap();
            let mut split = PagedKv::with_bits(width, 311, bits, 128)
                .unwrap()
                .by_head(d);
            assert_eq!(split.split(), bits == 16);
            for t in 0..311 {
                let row: [f32; 128] =
                    std::array::from_fn(|i| ((t * 29 + i * 5) as f32 * 0.077).sin());
                kv.push(&row, &row).unwrap();
                split.push(&row, &row).unwrap();
            }
            let queries: Vec<Vec<f32>> = (0..QUERIES)
                .map(|n| {
                    (0..2 * width)
                        .map(|i| ((n * 41 + i * 3) as f32 * 0.05).cos())
                        .collect()
                })
                .collect();
            for count in [2, 5, 17, QUERIES] {
                let visible = 312 - count;
                let src: Vec<&[f32]> = queries[..count].iter().map(Vec::as_slice).collect();
                for group in 0..2 {
                    let mut shared = vec![vec![0.; width]; count];
                    let mut rows: Vec<&mut [f32]> =
                        shared.iter_mut().map(Vec::as_mut_slice).collect();
                    block(&src, &split, d, width, visible, group, &mut rows).unwrap();
                    for (i, got) in shared.iter().enumerate() {
                        let alone = |cache: &PagedKv| {
                            let mut one = vec![0.; width];
                            let out = &mut [one.as_mut_slice()];
                            block(&src[i..=i], cache, d, width, visible + i, group, out).unwrap();
                            one
                        };
                        let one = alone(&split);
                        assert!(one.iter().zip(got).all(|(a, b)| a.to_bits() == b.to_bits()));
                        // Plain pages are read in FP32, which rounds differently.
                        let plain = alone(&kv);
                        assert!(plain.iter().zip(got).all(|(a, b)| (a - b).abs() < 2e-3));
                    }
                }
            }
        }
    }

    #[test]
    fn last_of_8192_tokens_normalizes_across_evicted_pages() {
        for bits in [2, 4, 16] {
            let mut kv = PagedKv::with_bits(64, 8192, bits, 32).unwrap();
            for t in 0..8192 {
                let (score, value) = if t < 4096 {
                    (-1000., 2.)
                } else if t < 6144 {
                    (1000., 3.)
                } else {
                    (999., -1.)
                };
                kv.push(&[score; 64], &[value; 64]).unwrap();
            }
            let mut query = [0.; 64];
            query[0] = 8.;
            let mut result = [0.; 64];
            block(&[&query], &kv, 64, 64, 8192, 0, &mut [&mut result]).unwrap();
            let w = (-1f64).exp();
            let expected = (3. - w) / (1. + w);
            assert!(
                result
                    .iter()
                    .all(|v| (f64::from(*v) - expected).abs() < 2e-4)
            );
        }
    }
}
