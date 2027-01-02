//! Causal grouped-query attention. Read each KV row once, sharing decoded
//! components between query heads without changing any head's reduction order.
mod tile;
use super::{Result, kv::PagedKv, pool::Pool, unpack};
use ml_tensor::quant::encode_half;
#[cfg(target_arch = "aarch64")]
mod arm;
#[cfg(target_arch = "x86_64")]
mod x86;

/// FP16 values as FP32. The row length is a multiple of four.
#[cfg(target_arch = "aarch64")]
pub(super) fn unpack_row(src: &[u16], dst: &mut [f32]) {
    assert!(src.len() == dst.len() && src.len().is_multiple_of(4));
    arm::unpack(src, dst);
}

fn dot(query: &[f32], key: &[f32]) -> f32 {
    let mut sums = [0f32; 32];
    for (i, (&q, &k)) in query.iter().zip(key).enumerate() {
        sums[i % 32] = q.mul_add(k, sums[i % 32]);
    }
    for n in [16, 8, 4] {
        for i in 0..n {
            sums[i] += sums[i + n];
        }
    }
    (sums[0] + sums[1]) + (sums[2] + sums[3])
}

#[cfg(test)]
fn grouped(q: &[f32], cache: &PagedKv, d: usize, kv_width: usize) -> Result<Vec<f32>> {
    let mut out = vec![0.; q.len()];
    prefix(q, cache, d, kv_width, cache.len(), 0, &mut out)?;
    Ok(out)
}

#[cfg(test)]
fn accumulate<const FP32: bool>(
    q: &[f32],
    cache: &PagedKv,
    d: usize,
    width: usize,
    visible: usize,
) -> Result<Vec<f32>> {
    let mut out = vec![0.; q.len()];
    accumulate_into::<FP32>(q, cache, d, width, visible, 0, &mut out)?;
    Ok(out)
}

// Never expose future positions in a partial page. During parallel decode
// each worker writes whole query groups and walks KV positions in order.
fn prefix(
    q: &[f32],
    cache: &PagedKv,
    d: usize,
    kv_width: usize,
    visible: usize,
    group_start: usize,
    out: &mut [f32],
) -> Result<()> {
    if tile::enabled(cache, visible) {
        return tile::block(&[q], cache, d, kv_width, visible, group_start, &mut [out]);
    }
    if wide_enabled() {
        accumulate_into::<true>(q, cache, d, kv_width, visible, group_start, out)
    } else {
        accumulate_into::<false>(q, cache, d, kv_width, visible, group_start, out)
    }
}

/// The cache order that suits the code reading it. The tiled code takes heads
/// of 64 or 128 channels.
pub(super) fn arrange(cache: PagedKv, head: usize) -> PagedKv {
    if tile::chosen() && matches!(head, 64 | 128) {
        cache.by_head(head)
    } else {
        cache
    }
}

fn wide_enabled() -> bool {
    static FP32: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *FP32.get_or_init(|| std::env::var("ML2_ATTN_FP32").as_deref() == Ok("1"))
}

/// The switches in effect that move a score: FP32 scan, FP16 arithmetic. Saved
/// prompt state is only valid under the same ones.
pub(super) fn arithmetic() -> [bool; 2] {
    #[cfg(target_arch = "aarch64")]
    let half = arm::half();
    #[cfg(not(target_arch = "aarch64"))]
    let half = false;
    [wide_enabled(), half]
}

// Only the standard, uncompressed FP16 path uses this optimization. Snapshot
// the opt-out once per process, just like the other attention controls.
fn reuse_enabled() -> bool {
    static REUSE: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *REUSE.get_or_init(|| {
        std::env::var("ML2_ATTN_REUSE").map_or(cfg!(target_arch = "aarch64"), |v| v == "1")
    })
}

#[inline(always)]
fn wide_update<const RESCALE: bool>(row: &mut [f32], value: &[f32], factor: f32) {
    for (dst, &x) in row.iter_mut().zip(value) {
        *dst = if RESCALE {
            dst.mul_add(factor, x)
        } else {
            x.mul_add(factor, *dst)
        };
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
fn wide_avx<const RESCALE: bool>(row: &mut [f32], value: &[f32], factor: f32) {
    wide_update::<RESCALE>(row, value, factor)
}

fn accumulate_into<const FP32: bool>(
    q: &[f32],
    cache: &PagedKv,
    d: usize,
    kv_width: usize,
    visible: usize,
    group_start: usize,
    out: &mut [f32],
) -> Result<()> {
    exact_block::<FP32, 1>([q], cache, d, kv_width, visible, group_start, [out])
}

// The first query sees exactly `visible` rows. Every subsequent query sees
// one more. Sharing an unpacked KV row across N queries leaves each head's
// traversal, reduction tree and half-rounding points unchanged. N=1 is also
// the decode implementation, including partial groups on parallel workers.
fn exact_block<const FP32: bool, const N: usize>(
    mut queries: [&[f32]; N],
    cache: &PagedKv,
    d: usize,
    kv_width: usize,
    visible: usize,
    group_start: usize,
    mut outputs: [&mut [f32]; N],
) -> Result<()> {
    let q = queries[0];
    let len = outputs[0].len();
    if !matches!(d, 64 | 128)
        || kv_width == 0
        || cache.width() != kv_width
        || !cache.has_first_page()
        || queries.iter().any(|r| r.len() != q.len())
        || outputs.iter().any(|r| r.len() != len)
        || !kv_width.is_multiple_of(d)
        || q.is_empty()
        || !q.len().is_multiple_of(kv_width)
        || visible == 0
        || visible > cache.len()
        || N - 1 > cache.len() - visible
        || !cache.exact_prefix(visible + (N - 1))
    {
        return Err("invalid grouped attention shape".into());
    }
    #[cfg(target_arch = "aarch64")]
    let neon = arm::standard_fp();
    #[cfg(target_arch = "aarch64")]
    let blocked = neon && arm::blocked();
    #[cfg(target_arch = "x86_64")]
    let avx = x86::available();
    let score_dot = |q: &[f32], k: &[f32]| {
        // All x86 paths below require the same checked extensions and FP mode.
        #[cfg(target_arch = "x86_64")]
        if avx {
            return unsafe { x86::dot(q, k) };
        }
        #[cfg(target_arch = "aarch64")]
        if neon {
            return arm::dot(q, k);
        }
        dot(q, k)
    };
    let ratio = q.len() / kv_width;
    #[cfg(target_arch = "aarch64")]
    let pair = !FP32 && neon && ratio >= 2 && arm::paired_scores();
    let scale = (d as f32).sqrt().recip();
    let group_width = ratio * d;
    let groups = len / group_width;
    if groups == 0
        || !len.is_multiple_of(group_width)
        || group_start > (kv_width / d).saturating_sub(groups)
        || len > q.len()
    {
        return Err("invalid query group range".into());
    }
    let offset = group_start * group_width;
    for (query, output) in queries.iter_mut().zip(&mut outputs) {
        *query = &query[offset..offset + len];
        output.fill(0.);
    }
    let kv_range = group_start * d..(group_start + groups) * d;
    let mut local = [[(f32::NEG_INFINITY, 0f32); 64]; N];
    let heads = len / d;
    let mut spill;
    let softmax = if heads <= 64 {
        &mut local.as_flattened_mut()[..heads * N]
    } else {
        spill = vec![(f32::NEG_INFINITY, 0f32); heads * N];
        spill.as_mut_slice()
    };
    let mut key = [0.; 128];
    let mut value = [0.; 128];
    let end = visible + (N - 1);
    cache.visit(groups, end, 0, 0);
    for (position, (k, v)) in cache.iter().take(end).enumerate() {
        // Exclude queries before this position in the triangular causal tail.
        let first_query = if N == 1 {
            0
        } else {
            (position + 1).saturating_sub(visible)
        };
        for (group, (ks, vs)) in k[kv_range.clone()]
            .chunks_exact(d)
            .zip(v[kv_range.clone()].chunks_exact(d))
            .enumerate()
        {
            let decode = |src: &[u16], dst: &mut [f32]| {
                #[cfg(target_arch = "aarch64")]
                if neon {
                    return arm::unpack(src, dst);
                }
                #[cfg(target_arch = "x86_64")]
                if avx {
                    return unsafe { x86::unpack(src, dst) };
                }
                for (target, &bits) in dst.iter_mut().zip(src) {
                    *target = unpack(bits);
                }
            };
            decode(ks, &mut key[..d]);
            decode(vs, &mut value[..d]);
            let first = group * ratio;
            for i in first_query..N {
                let q = queries[i];
                let out = &mut outputs[i];
                let state = i * heads + first;
                // One score can be carried across the following head. It
                // belongs to this causal query and KV group exclusively.
                #[cfg(target_arch = "aarch64")]
                let mut next = 0.;
                for (offset, (peak, mass)) in softmax[state..state + ratio].iter_mut().enumerate() {
                    let start = (first + offset) * d;
                    #[cfg(target_arch = "aarch64")]
                    let score = if pair && offset % 2 == 1 {
                        next
                    } else if pair && offset + 1 < ratio {
                        let [left, right] = arm::dot_pair(&q[start..start + 2 * d], &key[..d]);
                        next = right;
                        left
                    } else {
                        score_dot(&q[start..start + d], &key[..d])
                    };
                    #[cfg(not(target_arch = "aarch64"))]
                    let score = score_dot(&q[start..start + d], &key[..d]);
                    let score = score * scale;
                    let row = &mut out[start..start + d];
                    if FP32 {
                        if !score.is_finite() {
                            return Err("non-finite attention score".into());
                        }
                        if score <= *peak {
                            let b = (score - *peak).exp();
                            *mass += b;
                            #[cfg(target_arch = "x86_64")]
                            if avx {
                                // available() verifies AVX2 and FMA before dispatch.
                                unsafe { wide_avx::<false>(row, &value[..d], b) };
                                continue;
                            }
                            wide_update::<false>(row, &value[..d], b);
                        } else {
                            let a = (*peak - score).exp();
                            *mass = mass.mul_add(a, 1.);
                            *peak = score;
                            #[cfg(target_arch = "x86_64")]
                            if avx {
                                // available() verifies AVX2 and FMA before dispatch.
                                unsafe { wide_avx::<true>(row, &value[..d], a) };
                                continue;
                            }
                            wide_update::<true>(row, &value[..d], a);
                        }
                    } else if score <= *peak {
                        // Every previous accumulator is already an exact FP16 value.
                        // An unchanged maximum makes the rescale factor exactly one.
                        let b = (score - *peak).exp();
                        #[cfg(target_arch = "x86_64")]
                        if avx {
                            unsafe { x86::update::<false>(row, &value[..d], b) }?;
                            *mass += b;
                            continue;
                        }
                        #[cfg(target_arch = "aarch64")]
                        if neon {
                            if blocked {
                                arm::update_block::<false>(row, &value[..d], b)?;
                            } else {
                                arm::update::<false>(row, &value[..d], b)?;
                            }
                            *mass += b;
                            continue;
                        }
                        for (dst, &x) in row.iter_mut().zip(&value) {
                            *dst = unpack(encode_half(x.mul_add(b, *dst))?);
                        }
                        *mass += b;
                    } else {
                        let a = (*peak - score).exp();
                        #[cfg(target_arch = "x86_64")]
                        if avx {
                            unsafe { x86::update::<true>(row, &value[..d], a) }?;
                            *mass = mass.mul_add(a, 1.);
                            *peak = score;
                            continue;
                        }
                        #[cfg(target_arch = "aarch64")]
                        if neon {
                            if blocked {
                                arm::update_block::<true>(row, &value[..d], a)?;
                            } else {
                                arm::update::<true>(row, &value[..d], a)?;
                            }
                            *mass = mass.mul_add(a, 1.);
                            *peak = score;
                            continue;
                        }
                        for (dst, &x) in row.iter_mut().zip(&value) {
                            let old = unpack(encode_half(*dst * a)?);
                            *dst = unpack(encode_half(x + old)?);
                        }
                        *mass = mass.mul_add(a, 1.);
                        *peak = score;
                    }
                }
            }
        }
    }
    for (out, state) in outputs.into_iter().zip(softmax.chunks_exact(heads)) {
        for (row, (_, mass)) in out.chunks_exact_mut(d).zip(state.iter().copied()) {
            let inv = mass.recip();
            for t in row {
                *t *= inv;
            }
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    // Deliberately scan the history independently for every query head.
    fn reference(q: &[f32], kv: &PagedKv, d: usize, width: usize) -> Vec<f32> {
        let count = if ml_tensor::quant::arm_reference() {
            16
        } else {
            32
        };
        let mut out = vec![0.; q.len()];
        for (h, head) in q.chunks_exact(d).enumerate() {
            let start = h / (q.len() / width) * d;
            let dst = &mut out[h * d..][..d];
            let (mut peak, mut sum) = (f32::NEG_INFINITY, 0f32);
            for (k, v) in kv.iter() {
                let mut lanes = [0f32; 32];
                for (i, x) in head.iter().enumerate() {
                    lanes[i % count] = x.mul_add(unpack(k[start + i]), lanes[i % count]);
                }
                for n in [16, 8, 4] {
                    for i in 0..n {
                        lanes[i] += lanes[i + n];
                    }
                }
                let s = ((lanes[0] + lanes[1]) + (lanes[2] + lanes[3])) * (d as f32).sqrt().recip();
                let next = peak.max(s);
                let a = (peak - next).exp();
                let b = (s - next).exp();
                for (t, &x) in dst.iter_mut().zip(&v[start..]) {
                    let prev = unpack(encode_half(*t * a).unwrap());
                    *t = unpack(encode_half(unpack(x).mul_add(b, prev)).unwrap());
                }
                sum = sum.mul_add(a, b);
                peak = next;
            }
            for t in dst {
                *t *= sum.recip();
            }
        }
        out
    }

    #[test]
    fn last_position_and_multiple_groups_match_head_scans() {
        for (d, width, ratio, n) in [(64, 64, 3, 8192), (128, 256, 4, 65), (64, 128, 1, 33)] {
            let mut kv = PagedKv::with_bits(width, n, 16, 32).unwrap();
            let q: Vec<_> = (0..width * ratio)
                .map(|i| (i as f32 * 0.17).sin())
                .collect();
            let mut key = vec![0.; width];
            let mut value = vec![0.; width];
            for t in 0..n {
                for i in 0..width {
                    key[i] = ((i + 3 * t) % 53) as f32 / 29. - 1.;
                    value[i] = ((7 * i + t) % 31) as f32 / 33. - 0.5;
                }
                kv.push(&key, &value).unwrap();
            }
            let actual = accumulate::<false>(&q, &kv, d, width, n).unwrap();
            let old = reference(&q, &kv, d, width);
            assert!(
                actual
                    .iter()
                    .zip(old)
                    .all(|(a, b)| a.to_bits() == b.to_bits())
            );
            assert!(grouped(&q, &kv, d, 0).is_err());
        }
    }
    #[test]
    fn fp32_stays_stable_across_pages_and_rescales() {
        let mut kv = PagedKv::with_bits(64, 8193, 16, 32).unwrap();
        let mut query = [0.; 64];
        query[0] = 8.;
        for i in 0..8192 {
            let (score, value) = match i {
                0..4096 => (-1000., 2.),
                4096..6144 => (1000., 3.),
                _ => (999., -1.),
            };
            kv.push(&[score; 64], &[value; 64]).unwrap();
        }
        kv.push(&[2000.; 64], &[6.; 64]).unwrap();
        let out = accumulate::<true>(&query, &kv, 64, 64, 8192).unwrap();
        let weight = (-1f64).exp();
        let expected = (3. - weight) / (1. + weight);
        assert!(out.iter().all(|&x| (x as f64 - expected).abs() < 0.0002));
        assert_eq!(
            accumulate::<true>(&query, &kv, 64, 64, 8193).unwrap(),
            [6.; 64]
        );
        query[0] = f32::INFINITY;
        assert!(accumulate::<true>(&query, &kv, 64, 64, 1).is_err());
    }

    // Measure only the final query over 8K cached rows. Alternate order to
    // avoid always giving one implementation the warmer data. No speed gate.
    #[test]
    #[ignore = "host microbenchmark"]
    fn benchmark_8k_grouped() {
        use std::{hint::black_box, time::Instant};
        let mut kv = PagedKv::with_bits(128, 8192, 16, 32).unwrap();
        for i in 0..8192 {
            let key: [f32; 128] = std::array::from_fn(|j| ((i + j) % 47) as f32 / 29. - 1.);
            let value: [f32; 128] = std::array::from_fn(|j| ((3 * i + j) % 31) as f32 / 34. - 0.5);
            kv.push(&key, &value).unwrap();
        }
        let q: [f32; 512] = std::array::from_fn(|i| (i as f32 * 0.17).sin());
        let old = || reference(black_box(&q), black_box(&kv), 128, 128);
        let new = || accumulate::<false>(black_box(&q), black_box(&kv), 128, 128, 8192).unwrap();
        let fp32 = || accumulate::<true>(black_box(&q), black_box(&kv), 128, 128, 8192).unwrap();
        let mut wide = Vec::new();
        assert_eq!(old(), new());
        let bench = |f: &dyn Fn() -> Vec<f32>| {
            let start = Instant::now();
            black_box(f());
            start.elapsed().as_nanos()
        };
        let (mut before, mut after) = (Vec::new(), Vec::new());
        for n in 0..8 {
            if n % 2 == 0 {
                before.push(bench(&old));
                wide.push(bench(&fp32));
                after.push(bench(&new));
            } else {
                after.push(bench(&new));
                wide.push(bench(&fp32));
                before.push(bench(&old));
            }
        }
        eprintln!(
            "attention_reference_ns={before:?} attention_grouped_ns={after:?} attention_fp32_ns={wide:?}"
        );
    }
}

pub(super) fn prefill(
    q: &[Vec<f32>],
    cache: &PagedKv,
    d: usize,
    width: usize,
    pool: &mut Pool,
    parallel: bool,
    out: &mut [Vec<f32>],
) -> Result<usize> {
    let base = cache.len().checked_sub(q.len()).ok_or("short KV prefix")?;
    if q.is_empty() || q.len() != out.len() {
        return Err("attention output shape mismatch".into());
    }
    let workers = pool.threads();
    if let [one] = q {
        out[0].resize(one.len(), 0.);
        if parallel
            && pool.config.split_decode
            && !crate::ablation::disabled("attention")
            && workers > 1
            && d > 0
            && width > d
            && width.is_multiple_of(d)
            && !one.is_empty()
            && one.len().is_multiple_of(width)
        {
            let groups = width / d;
            let chunk = one.len() / groups;
            pool.for_chunks(true, &mut out[0], chunk, |group, row| {
                prefix(one, cache, d, width, cache.len(), group, row)
            })?;
            return Ok(groups.min(workers));
        }
        prefix(one, cache, d, width, cache.len(), 0, &mut out[0])?;
        return Ok(1);
    }
    // A batch can straddle KV2's first cold page. In that one batch
    // dispatch by each query's own visible history, just like decode.
    if tile::enabled(cache, base + 1) {
        let len = q[0].len();
        let whole = d != 0 && width != 0 && width.is_multiple_of(d);
        if !whole || len == 0 || !len.is_multiple_of(width) || q.iter().any(|r| r.len() != len) {
            return Err("invalid tiled query range".into());
        }
        // One task is one KV head for some queries, which read its pages once.
        let (groups, share) = (width / d, tile::QUERIES);
        let mut tasks: Vec<(usize, Vec<&mut [f32]>)> = Vec::new();
        for (part, rows) in out.chunks_mut(share).enumerate() {
            let first = tasks.len();
            tasks.extend((0..groups).map(|_| (part * share, Vec::with_capacity(rows.len()))));
            for row in rows {
                row.resize(len, 0.);
                let heads = row.chunks_mut(len / groups);
                for (task, heads) in tasks[first..].iter_mut().zip(heads) {
                    task.1.push(heads);
                }
            }
        }
        let used = if parallel {
            workers.min(tasks.len())
        } else {
            1
        };
        pool.for_each(parallel, &mut tasks, |i, (start, rows)| {
            let src: Vec<&[f32]> = q[*start..*start + rows.len()]
                .iter()
                .map(Vec::as_slice)
                .collect();
            tile::block(&src, cache, d, width, base + *start + 1, i % groups, rows)
        })?;
        return Ok(used);
    }
    // Keep at least one full chunk per participating worker. Small batches
    // benefit more from independent query jobs than sharing a KV scan.
    if reuse_enabled()
        && !wide_enabled()
        && !crate::ablation::disabled("attention")
        && cache.exact_prefix(cache.len())
    {
        let lanes = if parallel { workers } else { 1 };
        static QUERIES: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
        let cap = *QUERIES.get_or_init(|| match std::env::var("ML2_QUERY_TILE").as_deref() {
            Ok("1") => 1,
            Ok("2") => 2,
            Ok("8") => 8,
            _ => 4,
        });
        let chunk = match (q.len() / lanes).min(cap) {
            8.. => 8,
            4.. => 4,
            2.. => 2,
            _ => 1,
        };
        if chunk > 1 {
            pool.for_chunks(parallel, out, chunk, |index, rows| {
                let start = index * chunk;
                let src = &q[start..start + rows.len()];
                exact_chunk(src, cache, d, width, base + start + 1, rows)
            })?;
            return Ok(lanes);
        }
    }
    pool.for_each(parallel, out, |t, slot| {
        slot.resize(q[t].len(), 0.);
        prefix(&q[t], cache, d, width, base + t + 1, 0, slot)
    })?;
    Ok(if parallel { workers.min(q.len()) } else { 1 })
}

/// Positions per span of the windowed kernel. Fixed, so the partial sums and
/// their merge order depend only on the query's position and the window.
const SPAN: usize = 64;

/// Causal attention with a sliding window, for any head size. Query `t` sees
/// the keys at positions `[p + 1 - window, p]`, where `p` is its position.
/// The cache keeps every position, so the window only masks. Each query's
/// visible keys form fixed spans of `SPAN` positions. Each span gives an
/// online-softmax partial, and the partials merge in position order. Every
/// query takes the same arithmetic whatever the batch or the thread count.
/// Threads split whole queries when there are enough, else the spans of one.
pub(super) fn windowed(
    q: &[Vec<f32>],
    cache: &PagedKv,
    d: usize,
    width: usize,
    window: usize,
    pool: Option<&mut Pool>,
    out: &mut [Vec<f32>],
) -> Result<usize> {
    let base = cache.len().checked_sub(q.len()).ok_or("short KV prefix")?;
    if q.is_empty() || q.len() != out.len() || window == 0 || d == 0 || width == 0 {
        return Err("windowed attention shape mismatch".into());
    }
    let row_width = q[0].len();
    if row_width == 0
        || !row_width.is_multiple_of(d)
        || !width.is_multiple_of(d)
        || q.iter().any(|r| r.len() != row_width)
    {
        return Err("windowed attention head shape mismatch".into());
    }
    let heads = row_width / d;
    let groups = width / d;
    if groups == 0 || !heads.is_multiple_of(groups) {
        return Err("windowed attention group shape mismatch".into());
    }
    let ctx = WindowCtx {
        cache,
        d,
        width,
        window,
        ratio: heads / groups,
        heads,
        scale: (d as f32).sqrt().recip(),
    };
    let workers = pool.as_deref().map_or(1, Pool::threads);
    match pool {
        Some(pool) if workers > 1 && q.len() < workers => {
            // Few queries: each query's spans run on the pool.
            for (t, row) in out.iter_mut().enumerate() {
                ctx.query(&q[t], base + t + 1, Some(&mut *pool), row)?;
            }
            return Ok(workers);
        }
        Some(pool) if workers > 1 => {
            pool.for_each(true, out, |t, row| {
                ctx.query(&q[t], base + t + 1, None, row)
            })?;
            return Ok(workers.min(q.len()));
        }
        _ => {}
    }
    for (t, row) in out.iter_mut().enumerate() {
        ctx.query(&q[t], base + t + 1, None, row)?;
    }
    Ok(1)
}

struct WindowCtx<'a> {
    cache: &'a PagedKv,
    d: usize,
    width: usize,
    window: usize,
    ratio: usize,
    heads: usize,
    scale: f32,
}

impl WindowCtx<'_> {
    /// One query row: `visible` is the number of positions it can see.
    fn query(
        &self,
        q_row: &[f32],
        visible: usize,
        pool: Option<&mut Pool>,
        row: &mut Vec<f32>,
    ) -> Result<()> {
        let (d, heads) = (self.d, self.heads);
        let first = visible.saturating_sub(self.window);
        let (s0, s1) = (first / SPAN, (visible - 1) / SPAN);
        // Per head: peak, mass, then the weighted sum of d values.
        let slot = heads * (d + 2);
        let mut parts = vec![0f32; (s1 - s0 + 1) * slot];
        let fill = |i: usize, part: &mut [f32]| {
            let span = s0 + i;
            let (a, b) = (first.max(span * SPAN), visible.min((span + 1) * SPAN));
            self.span(q_row, a, b, part)
        };
        match pool {
            Some(pool) => pool.for_chunks(true, &mut parts, slot, fill)?,
            None => {
                for (i, part) in parts.chunks_mut(slot).enumerate() {
                    fill(i, part)?;
                }
            }
        }
        row.clear();
        row.resize(heads * d, 0.);
        for h in 0..heads {
            let (mut peak, mut mass) = (f32::NEG_INFINITY, 0f32);
            let acc = &mut row[h * d..(h + 1) * d];
            for part in parts.chunks_exact(slot) {
                let src = &part[h * (d + 2)..(h + 1) * (d + 2)];
                let next = peak.max(src[0]);
                let a = (peak - next).exp();
                let b = (src[0] - next).exp();
                mass = mass * a + src[1] * b;
                for (o, &x) in acc.iter_mut().zip(&src[2..]) {
                    *o = *o * a + x * b;
                }
                peak = next;
            }
            // Every query sees its own position, so the mass is positive.
            for o in acc {
                *o /= mass;
            }
        }
        Ok(())
    }

    /// The online-softmax partial of positions `start..end` for every head.
    fn span(&self, q_row: &[f32], start: usize, end: usize, part: &mut [f32]) -> Result<()> {
        let (d, width) = (self.d, self.width);
        for state in part.chunks_exact_mut(d + 2) {
            state[0] = f32::NEG_INFINITY;
            state[1..].fill(0.);
        }
        let read = self.cache.rows_span(start, end, |_, row| -> Result<()> {
            let (keys, values) = row.split_at(width);
            for (h, state) in part.chunks_exact_mut(d + 2).enumerate() {
                let g = h / self.ratio;
                let query = &q_row[h * d..(h + 1) * d];
                let key = &keys[g * d..(g + 1) * d];
                let mut dot = 0f32;
                for (&x, &k) in query.iter().zip(key) {
                    dot += x * unpack(k);
                }
                let score = dot * self.scale;
                if !score.is_finite() {
                    return Err("non-finite attention score".into());
                }
                let value = &values[g * d..(g + 1) * d];
                let (peak, rest) = state.split_at_mut(1);
                let (mass, sum) = rest.split_at_mut(1);
                if score <= peak[0] {
                    let b = (score - peak[0]).exp();
                    mass[0] += b;
                    for (s, &v) in sum.iter_mut().zip(value) {
                        *s += b * unpack(v);
                    }
                } else {
                    let a = (peak[0] - score).exp();
                    mass[0] = mass[0] * a + 1.;
                    for (s, &v) in sum.iter_mut().zip(value) {
                        *s = *s * a + unpack(v);
                    }
                    peak[0] = score;
                }
            }
            Ok(())
        });
        match read {
            Some(result) => result,
            None => Err("windowed attention needs an FP16 KV cache".into()),
        }
    }
}

/// The original serial windowed kernel, kept as the oracle for the split path.
#[cfg(test)]
fn windowed_serial(
    q: &[Vec<f32>],
    cache: &PagedKv,
    d: usize,
    width: usize,
    window: usize,
    out: &mut [Vec<f32>],
) -> Result<()> {
    let base = cache.len().checked_sub(q.len()).ok_or("short KV prefix")?;
    if q.is_empty() || q.len() != out.len() || window == 0 || d == 0 || width == 0 {
        return Err("windowed attention shape mismatch".into());
    }
    let row_width = q[0].len();
    if row_width == 0
        || !row_width.is_multiple_of(d)
        || !width.is_multiple_of(d)
        || q.iter().any(|r| r.len() != row_width)
    {
        return Err("windowed attention head shape mismatch".into());
    }
    let heads = row_width / d;
    let groups = width / d;
    if groups == 0 || !heads.is_multiple_of(groups) {
        return Err("windowed attention group shape mismatch".into());
    }
    let ratio = heads / groups;
    let scale = (d as f32).sqrt().recip();
    let count = q.len();
    // One online softmax per query and head: peak, mass and the weighted sum.
    let mut peak = vec![f32::NEG_INFINITY; count * heads];
    let mut mass = vec![0f32; count * heads];
    let mut acc = vec![0f32; count * heads * d];
    let mut position = 0usize;
    let end = base + count;
    let read = cache.rows(end, |chunk: &[u16]| -> std::result::Result<(), String> {
        for row in chunk.chunks_exact(2 * width) {
            let pos = position;
            position += 1;
            let (keys, values) = row.split_at(width);
            for (t, q_row) in q.iter().enumerate() {
                let visible = base + t + 1;
                let first = visible.saturating_sub(window);
                if pos >= visible || pos < first {
                    continue;
                }
                for h in 0..heads {
                    let g = h / ratio;
                    let query = &q_row[h * d..(h + 1) * d];
                    let key = &keys[g * d..(g + 1) * d];
                    let mut dot = 0f32;
                    for (&x, &k) in query.iter().zip(key) {
                        dot += x * unpack(k);
                    }
                    let score = dot * scale;
                    if !score.is_finite() {
                        return Err("non-finite attention score".into());
                    }
                    let slot = t * heads + h;
                    let value = &values[g * d..(g + 1) * d];
                    let sum = &mut acc[slot * d..(slot + 1) * d];
                    if score <= peak[slot] {
                        let b = (score - peak[slot]).exp();
                        mass[slot] += b;
                        for (s, &v) in sum.iter_mut().zip(value) {
                            *s += b * unpack(v);
                        }
                    } else {
                        let a = (peak[slot] - score).exp();
                        mass[slot] = mass[slot] * a + 1.;
                        for (s, &v) in sum.iter_mut().zip(value) {
                            *s = *s * a + unpack(v);
                        }
                        peak[slot] = score;
                    }
                }
            }
        }
        Ok(())
    });
    match read {
        Some(result) => result?,
        None => return Err("windowed attention needs an FP16 KV cache".into()),
    }
    for (t, row) in out.iter_mut().enumerate() {
        row.clear();
        row.resize(row_width, 0.);
        for h in 0..heads {
            let slot = t * heads + h;
            // Every query sees its own position, so the mass is positive.
            let m = mass[slot];
            for (o, &s) in row[h * d..(h + 1) * d]
                .iter_mut()
                .zip(&acc[slot * d..(slot + 1) * d])
            {
                *o = if m > 0. { s / m } else { 0. };
            }
        }
    }
    Ok(())
}

fn exact_chunk(
    src: &[Vec<f32>],
    cache: &PagedKv,
    d: usize,
    width: usize,
    visible: usize,
    rows: &mut [Vec<f32>],
) -> Result<()> {
    if src.is_empty()
        || src.len() != rows.len()
        || src.len() > 8
        || visible == 0
        || visible > cache.len()
        || src.len() - 1 > cache.len() - visible
    {
        return Err("invalid attention chunk".into());
    }
    // Cover a short tail with at most three KV scans. The second
    // sub-tile sees exactly the additional positions of its predecessor.
    let mut start = 0;
    let mut pending = rows;
    while !pending.is_empty() {
        let n = pending.len().ilog2();
        let count = 1usize << n;
        let (out, tail) = pending.split_at_mut(count);
        let queries = &src[start..start + count];
        for (row, query) in out.iter_mut().zip(queries) {
            row.resize(query.len(), 0.);
        }
        let first = visible + start;
        match (queries, out) {
            ([a, b, c, d0, e, f, g, h], [r, s, t, u, v, w, x, y]) => exact_block::<false, 8>(
                [a, b, c, d0, e, f, g, h],
                cache,
                d,
                width,
                first,
                0,
                [r, s, t, u, v, w, x, y],
            )?,
            ([a, b, c, d0], [w, x, y, z]) => {
                exact_block::<false, 4>([a, b, c, d0], cache, d, width, first, 0, [w, x, y, z])?
            }
            ([a, b], [x, y]) => exact_block::<false, 2>([a, b], cache, d, width, first, 0, [x, y])?,
            ([a], [x]) => accumulate_into::<false>(a, cache, d, width, first, 0, x)?,
            _ => return Err("attention output shape mismatch".into()),
        }
        start += count;
        pending = tail;
    }
    Ok(())
}

#[test]
fn parallel_decode_preserves_group_order_and_reuses_output() {
    let mut pool = Pool::new(super::pool::Parallelism {
        threads: 3,
        split_decode: true,
        ..Default::default()
    });
    let mut cache = PagedKv::with_bits(192, 40, 16, 32).unwrap();
    let mut output = [Vec::new()];
    let query = [(0..576)
        .map(|i| (i as f32 * 0.13).sin())
        .collect::<Vec<_>>()];
    for i in 0..40 {
        let row: Vec<_> = (0..192)
            .map(|j| ((i * 192 + j) as f32 * 0.014).cos())
            .collect();
        cache.push(&row, &row).unwrap();
        let expected = grouped(&query[0], &cache, 64, 192).unwrap();
        let prev = output[0].as_ptr();
        prefill(&query, &cache, 64, 192, &mut pool, true, &mut output).unwrap();
        assert_eq!(output[0], expected);
        if i > 0 {
            assert_eq!(prev, output[0].as_ptr());
        }
    }
}

#[test]
fn batched_queries_cannot_see_future_pages() {
    let mut cache = PagedKv::with_bits(64, 272, 16, 32).unwrap();
    let mut expected = Vec::new();
    let mut q = Vec::new();
    for i in 0..268 {
        cache.push(&[0.25; 64], &[(i as f32) / 256.; 64]).unwrap();
        if i >= 237 {
            q.push(vec![0.5; 192]);
            expected.push(grouped(q.last().unwrap(), &cache, 64, 64).unwrap());
        }
    }
    for threads in [1, 2, 5] {
        let mut pool = Pool::new(super::pool::Parallelism {
            threads,
            ..Default::default()
        });
        for parallel in [false, true] {
            let mut actual = vec![Vec::new(); q.len()];
            prefill(&q, &cache, 64, 64, &mut pool, parallel, &mut actual).unwrap();
            assert_eq!(actual, expected);
        }
    }
}

#[test]
fn exact_reuse_matches_independent_scans_at_every_causal_tail() {
    for (d, groups, ratio, n) in [(64, 2, 3, 8192), (128, 3, 1, 513), (64, 1, 65, 17)] {
        let width = d * groups;
        let mut cache = PagedKv::with_bits(width, n, 16, 32).unwrap();
        let mut key = vec![0.; width];
        let mut value = vec![0.; width];
        for t in 0..n {
            for j in 0..width {
                key[j] = ((t * 7 + j * 3) % 89) as f32 / 31. - 1.;
                value[j] = ((t * 3 + j * 5) % 61) as f32 / 33. - 1.;
            }
            cache.push(&key, &value).unwrap();
        }
        let queries: Vec<Vec<f32>> = (0..4)
            .map(|i| {
                (0..width * ratio)
                    .map(|j| ((13 * i + j) as f32 * 0.21).cos())
                    .collect()
            })
            .collect();
        let mut rows = vec![vec![f32::NAN; width * ratio]; 4];
        for visible in [1, 14, 15, 510, 511, 7165, n - 3] {
            if visible + 3 > n {
                continue;
            }
            let expected: Vec<_> = queries
                .iter()
                .enumerate()
                .map(|(i, q)| accumulate::<false>(q, &cache, d, width, visible + i).unwrap())
                .collect();
            for count in 1..=4 {
                exact_chunk(
                    &queries[..count],
                    &cache,
                    d,
                    width,
                    visible,
                    &mut rows[..count],
                )
                .unwrap();
                for (a, b) in rows[..count]
                    .iter()
                    .flatten()
                    .zip(expected.iter().flatten())
                {
                    assert_eq!(
                        a.to_bits(),
                        b.to_bits(),
                        "d={d}, visible={visible}, queries={count}"
                    );
                }
            }
        }
        assert!(exact_chunk(&queries, &cache, d, width, n - 2, &mut rows).is_err());
    }
}

#[test]
fn kv2_prefix_matches_fp16_until_first_packed_page_across_batches() {
    let mut kv = PagedKv::with_bits(128, 8192, 2, 32).unwrap();
    let mut step = PagedKv::with_bits(128, 288, 2, 1).unwrap();
    let mut fp16 = PagedKv::with_bits(128, 288, 16, 32).unwrap();
    let query: Vec<_> = (0..256).map(|i| (i as f32 * 0.17).sin()).collect();
    let mut pool = Pool::new(super::pool::Parallelism {
        threads: 3,
        ..Default::default()
    });
    let mut actual = vec![Vec::new(); 32];
    let mut expected = Vec::new();
    for t in 0..288 {
        let key: [f32; 128] = std::array::from_fn(|i| ((i + t * 7) as f32 * 0.013).sin());
        let value: [f32; 128] = std::array::from_fn(|i| ((i + t * 3) as f32 * 0.03).cos());
        for cache in [&mut kv, &mut step, &mut fp16] {
            cache.push(&key, &value).unwrap();
        }
        let one = grouped(&query, &step, 64, 128).unwrap();
        if t < 271 {
            assert_eq!(one, grouped(&query, &fp16, 64, 128).unwrap());
        }
        expected.push(one);
        if expected.len() == 32 {
            prefill(
                &vec![query.clone(); 32],
                &kv,
                64,
                128,
                &mut pool,
                true,
                &mut actual,
            )
            .unwrap();
            assert_eq!(actual, expected);
            expected.clear();
        }
    }
}

#[test]
fn eight_query_tile_is_causal_and_exact() {
    for d in [64, 128] {
        let mut cache = PagedKv::with_bits(d, 128, 16, 128).unwrap();
        for t in 0..128 {
            let row: Vec<_> = (0..d).map(|i| ((i * 3 + t * 7) as f32).sin()).collect();
            cache.push(&row, &row).unwrap();
        }
        for ratio in [1, 2, 3, 4] {
            let q: Vec<Vec<f32>> = (0..8)
                .map(|t| {
                    (0..ratio * d)
                        .map(|i| ((i * 13 + t) as f32).cos())
                        .collect()
                })
                .collect();
            for start in [1, 13, 16, 121] {
                let mut rows = vec![vec![f32::NAN; ratio * d]; 8];
                let expected: Vec<_> = q
                    .iter()
                    .enumerate()
                    .map(|(i, row)| accumulate::<false>(row, &cache, d, d, start + i).unwrap())
                    .collect();
                for n in 1..=8 {
                    exact_chunk(&q[..n], &cache, d, d, start, &mut rows[..n]).unwrap();
                    for (actual, oracle) in
                        rows[..n].iter().flatten().zip(expected.iter().flatten())
                    {
                        assert_eq!(
                            actual.to_bits(),
                            oracle.to_bits(),
                            "d={d} ratio={ratio} rows={n} start={start}"
                        );
                    }
                }
                assert!(exact_chunk(&q[..7], &cache, d, d, 123, &mut rows[..7]).is_err());
                assert!(exact_chunk(&q, &cache, d, d, start, &mut rows[..7]).is_err());
            }
        }
    }
}

// FP16 cache of `n` positions and `m` queries that end at the last position.
#[cfg(test)]
fn window_fixture(d: usize, groups: usize, n: usize, m: usize) -> (PagedKv, Vec<Vec<f32>>) {
    let width = d * groups;
    let mut cache = PagedKv::with_bits(width, n, 16, 32).unwrap();
    for t in 0..n {
        let key: Vec<f32> = (0..width)
            .map(|j| ((t * 7 + j * 3) % 89) as f32 / 31. - 1.)
            .collect();
        let value: Vec<f32> = (0..width)
            .map(|j| ((t * 3 + j * 5) % 61) as f32 / 33. - 1.)
            .collect();
        cache.push(&key, &value).unwrap();
    }
    let q = (0..m)
        .map(|t| {
            (0..4 * d)
                .map(|i| ((i * 13 + t * 7) as f32 * 0.11).sin())
                .collect()
        })
        .collect();
    (cache, q)
}

#[cfg(test)]
fn pool_of(threads: usize) -> Pool {
    Pool::new(super::pool::Parallelism {
        threads,
        ..Default::default()
    })
}

#[cfg(test)]
fn pool_arg(pool: &mut Pool, on: bool) -> Option<&mut Pool> {
    on.then_some(pool)
}

#[test]
fn windowed_split_matches_serial_within_tolerance() {
    for (d, groups, n, window) in [
        (64, 2, 700, 100),
        (256, 1, 300, 512),
        (128, 4, 1500, 512),
        (64, 1, 200, usize::MAX),
    ] {
        let m = 5;
        let (cache, q) = window_fixture(d, groups, n, m);
        let mut expected = vec![Vec::new(); m];
        windowed_serial(&q, &cache, d, d * groups, window, &mut expected).unwrap();
        for threads in [1, 2, 4, 8] {
            for parallel in [false, true] {
                let mut actual = vec![Vec::new(); m];
                windowed(
                    &q,
                    &cache,
                    d,
                    d * groups,
                    window,
                    pool_arg(&mut pool_of(threads), parallel),
                    &mut actual,
                )
                .unwrap();
                for (a, e) in actual.iter().flatten().zip(expected.iter().flatten()) {
                    assert!(
                        (a - e).abs() <= 1e-5 * e.abs().max(1.),
                        "d={d} window={window} threads={threads} got {a} want {e}"
                    );
                }
            }
        }
    }
}

#[test]
fn windowed_split_is_identical_across_threads_and_batches() {
    let (d, groups, n, m) = (64, 2, 1500, 6);
    let (cache, q) = window_fixture(d, groups, n, m);
    let width = d * groups;
    for window in [512, 65, usize::MAX] {
        let mut reference = vec![Vec::new(); m];
        windowed(&q, &cache, d, width, window, None, &mut reference).unwrap();
        for threads in [1, 2, 4, 8] {
            for parallel in [false, true] {
                let mut actual = vec![Vec::new(); m];
                windowed(
                    &q,
                    &cache,
                    d,
                    width,
                    window,
                    pool_arg(&mut pool_of(threads), parallel),
                    &mut actual,
                )
                .unwrap();
                assert_eq!(actual, reference, "window={window} threads={threads}");
            }
        }
        // The last query alone is the same computation as the batch's last row.
        let mut single = vec![Vec::new()];
        windowed(
            &q[m - 1..],
            &cache,
            d,
            width,
            window,
            Some(&mut pool_of(8)),
            &mut single,
        )
        .unwrap();
        assert_eq!(single[0], reference[m - 1], "window={window}");
    }
}

#[test]
fn windowed_masks_positions_outside_the_window_across_spans() {
    let (d, n, window) = (64, 300, 100);
    let (_, q) = window_fixture(d, 1, n, 1);
    let run = |bump: Option<(usize, f32)>| {
        let mut kv = PagedKv::with_bits(d, n, 16, 32).unwrap();
        for t in 0..n {
            let key: Vec<f32> = (0..d)
                .map(|j| ((t * 7 + j * 3) % 89) as f32 / 31. - 1.)
                .collect();
            let mut value: Vec<f32> = (0..d)
                .map(|j| ((t * 3 + j * 5) % 61) as f32 / 33. - 1.)
                .collect();
            if let Some((at, x)) = bump
                && at == t
            {
                value[0] += x;
            }
            kv.push(&key, &value).unwrap();
        }
        let mut out = vec![Vec::new()];
        windowed(&q, &kv, d, d, window, None, &mut out).unwrap();
        out.remove(0)
    };
    let all = run(None);
    // The query at 299 sees positions 200..=299. Position 199 is masked.
    assert_eq!(
        run(Some((199, 0.5))),
        all,
        "a masked value changed the output"
    );
    assert_ne!(
        run(Some((200, 0.5))),
        all,
        "the window edge did not reach the output"
    );
}
