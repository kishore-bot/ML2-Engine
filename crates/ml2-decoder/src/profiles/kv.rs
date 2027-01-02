//! Request-local paged KV. Only complete expired pages can be quantized.
pub mod turbo;
use super::{MAX_BATCH, Result, pool::Pool, unpack};
use ml_tensor::quant::encode_halves;
use std::sync::OnceLock;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

#[derive(Default)]
struct Scan {
    visits: AtomicU64,
    cold: AtomicU64,
    unpack_ns: AtomicU64,
}

pub(super) const PAGE: usize = 16;
const TURBO_RESIDUAL: usize = 32;
const TURBO_SEED: u64 = 0x4D4C_325F_5455_5242;
const TURBO_MAX_DIM: usize = 128;

// Four quantization levels are especially sensitive to local outliers.
// Preserve a longer FP16 suffix for KV2 and halve the value-axis span.
// Keys still use one axis per channel over an entire 16-token page.
fn residual(bits: u8) -> usize {
    if bits == 2 { 256 } else { 32 }
}
fn value_group(bits: u8) -> usize {
    if bits == 2 { 16 } else { 32 }
}

fn packed_pages(visible: usize, bits: u8) -> usize {
    if bits == 16 {
        0
    } else {
        visible.saturating_sub(residual(bits)) / PAGE
    }
}

fn turbo_packed_pages(visible: usize) -> usize {
    // Page 0 stays pinned in FP16 as an exact attention sink for long contexts.
    if visible < PAGE + TURBO_RESIDUAL {
        0
    } else {
        visible.saturating_sub(TURBO_RESIDUAL) / PAGE
    }
}

// A batch pushes all rows before evaluating the first query. A page may need
// both forms until the earliest possible query sees the same compressed prefix.
fn keep(batch: usize, bits: u8) -> usize {
    1 + (batch + residual(bits)).div_ceil(PAGE)
}

fn turbo_keep(batch: usize) -> usize {
    1 + (batch + TURBO_RESIDUAL).div_ceil(PAGE)
}

fn turbo_group_dim(width: usize) -> Option<usize> {
    if width == 0 {
        None
    } else if width.is_multiple_of(128) {
        Some(128)
    } else if width.is_multiple_of(64) {
        Some(64)
    } else if width.is_multiple_of(32) {
        Some(32)
    } else {
        None
    }
}

fn parse_turbo(var: std::result::Result<&str, std::env::VarError>) -> Result<Option<u8>> {
    match var {
        Err(std::env::VarError::NotPresent) => Ok(None),
        Ok("2") => Ok(Some(2)),
        Ok("3") => Ok(Some(3)),
        Ok("4") => Ok(Some(4)),
        _ => Err("ML2_KV_TURBO must be 2, 3 or 4".into()),
    }
}

fn turbo_mode() -> Result<Option<u8>> {
    static TURBO: OnceLock<Option<u8>> = OnceLock::new();
    match TURBO.get_or_init(|| match std::env::var("ML2_KV_TURBO") {
        Err(std::env::VarError::NotPresent) => Some(0),
        Ok(ref v) => parse_turbo(Ok(v.as_str())).ok().flatten(),
        _ => None,
    }) {
        Some(0) => Ok(None),
        Some(b @ 2..=4) => Ok(Some(*b)),
        _ => Err("ML2_KV_TURBO must be 2, 3 or 4".into()),
    }
}

fn mode() -> Result<u8> {
    static BITS: OnceLock<Option<u8>> = OnceLock::new();
    BITS.get_or_init(|| match std::env::var("ML2_KV_BITS") {
        Err(std::env::VarError::NotPresent) => Some(16),
        Ok(v) if v == "16" => Some(16),
        Ok(v) if v == "4" => Some(4),
        Ok(v) if v == "2" => Some(2),
        _ => None,
    })
    .ok_or_else(|| "ML2_KV_BITS must be 16, 4 or 2".into())
}

#[derive(Clone, Copy)]
struct Axis {
    min: f32,
    step: f32,
}
impl Axis {
    fn fit(values: impl Iterator<Item = u16> + Clone, levels: u8, refine: bool) -> Self {
        let (min, max) = values
            .clone()
            .map(unpack)
            .fold((f32::INFINITY, f32::NEG_INFINITY), |(a, b), x| {
                (a.min(x), b.max(x))
            });
        let base = Self {
            min,
            step: (max - min) / f32::from(levels),
        };
        if !refine || base.step == 0.0 {
            return base;
        }

        // Regress the retained half values on their original integer codes.
        // One fit and one error check per cold group. No extra retained data.
        // Re-encode before comparing: f32 rounding can move decision boundaries.
        let (mut n, mut sx, mut sq, mut sqq, mut sqx, mut old_error) = (0., 0., 0., 0., 0., 0.);
        for bits in values.clone() {
            let code = base.encode(bits, levels);
            let q = f64::from(code);
            let x = f64::from(unpack(bits));
            n += 1.;
            sx += x;
            sq += q;
            sqq += q * q;
            sqx += q * x;
            old_error += (x - f64::from(base.decode(code))).powi(2);
        }
        let det = n * sqq - sq * sq;
        if det <= 0. || old_error == 0. {
            return base;
        }
        let slope = (n * sqx - sq * sx) / det;
        let candidate = Self {
            min: ((sx - slope * sq) / n) as f32,
            step: slope as f32,
        };
        if candidate.step <= 0. || !candidate.step.is_finite() || !candidate.min.is_finite() {
            return base;
        }
        let mut error = 0.;
        for bits in values {
            let y = candidate.decode(candidate.encode(bits, levels));
            error += (f64::from(unpack(bits)) - f64::from(y)).powi(2);
        }
        if error < old_error { candidate } else { base }
    }
    fn encode(self, value: u16, levels: u8) -> u8 {
        if self.step == 0.0 {
            return 0;
        }
        (((unpack(value) - self.min) / self.step).round_ties_even() as u8).min(levels)
    }
    fn decode(self, q: u8) -> f32 {
        self.step.mul_add(f32::from(q), self.min)
    }
}

struct Packed {
    bytes: Vec<u8>,
    axes: Vec<Axis>,
}

fn reserved<T>(count: usize) -> Result<Vec<T>> {
    let mut v = Vec::new();
    v.try_reserve_exact(count).map_err(|e| e.to_string())?;
    Ok(v)
}
impl Packed {
    fn pack(rows: &[u16], width: usize, bits: u8, refine: bool) -> Result<Self> {
        let levels = (1u8 << bits) - 1;
        let span = value_group(bits);
        let mut axes = reserved(width + PAGE * (width / span))?;
        for c in 0..width {
            axes.push(Axis::fit(
                rows.chunks_exact(2 * width).map(|row| row[c]),
                levels,
                refine,
            ));
        }
        for row in rows.chunks_exact(2 * width) {
            for group in row[width..].chunks_exact(span) {
                axes.push(Axis::fit(group.iter().copied(), levels, refine));
            }
        }
        let per_byte = 8 / bits as usize;
        let mut bytes = reserved(rows.len() / per_byte)?;
        for (r, row) in rows.chunks_exact(2 * width).enumerate() {
            for block in 0..2 * width / per_byte {
                let mut byte = 0;
                for i in 0..per_byte {
                    let c = block * per_byte + i;
                    let axis = if c < width {
                        c
                    } else {
                        width + (r * width + c - width) / span
                    };
                    byte |= axes[axis].encode(row[c], levels) << (bits as usize * i);
                }
                bytes.push(byte);
            }
        }
        Ok(Self { bytes, axes })
    }

    fn group(
        &self,
        bits: u8,
        width: usize,
        row: usize,
        start: usize,
        k: &mut [f32],
        v: &mut [f32],
    ) {
        let mask = (1u8 << bits) - 1;
        let lanes = 8 / bits as usize;
        let code = |i: usize| (self.bytes[i / lanes] >> (i % lanes * bits as usize)) & mask;
        let base = 2 * row * width + start;
        let span = value_group(bits);
        for (i, (key, val)) in k.iter_mut().zip(v.iter_mut()).enumerate() {
            *key = self.axes[start + i].decode(code(base + i));
            *val =
                self.axes[width + (row * width + start + i) / span].decode(code(base + width + i));
        }
    }
}

struct TurboPage {
    /// Flat per-`(row, group)` payload: `[k_codes | k_qjl | v_codes]`.
    data: Vec<u8>,
    /// Flat per-`(row, group)` scalars: `[k_norm, k_res_norm, v_norm]`.
    meta: Vec<f32>,
}

impl TurboPage {
    fn layout(width: usize, qtz: &turbo::TurboQuantizer) -> Option<(usize, usize, usize)> {
        let gdim = qtz.head_dim();
        if width == 0 || !width.is_multiple_of(gdim) {
            return None;
        }
        let groups = width / gdim;
        let vectors = PAGE.checked_mul(groups)?;
        let stride = 2usize
            .checked_mul(qtz.code_bytes())?
            .checked_add(qtz.qjl_bytes())?;
        let data_bytes = vectors.checked_mul(stride)?;
        let meta_floats = vectors.checked_mul(3)?;
        Some((
            groups,
            stride,
            data_bytes.checked_add(meta_floats.checked_mul(size_of::<f32>())?)?,
        ))
    }

    fn allocated(&self) -> usize {
        self.data.capacity() + self.meta.capacity() * size_of::<f32>()
    }

    fn pack(rows: &[u16], width: usize, qtz: &turbo::TurboQuantizer) -> Result<Self> {
        let gdim = qtz.head_dim();
        let (groups, stride, _) = Self::layout(width, qtz).ok_or("invalid turbo KV page layout")?;
        if rows.len() != 2 * PAGE * width || gdim > TURBO_MAX_DIM {
            return Err("invalid turbo KV source page".into());
        }
        let vectors = PAGE * groups;
        let cb = qtz.code_bytes();
        let qb = qtz.qjl_bytes();
        let mut data = reserved(vectors * stride)?;
        data.resize(vectors * stride, 0);
        let mut meta = reserved(vectors * 3)?;
        meta.resize(vectors * 3, 0.0);

        let mut vec_buf = [0.0_f32; TURBO_MAX_DIM];
        let mut scratch = [0.0_f32; TURBO_MAX_DIM];
        for (r, row) in rows.chunks_exact(2 * width).enumerate() {
            let (k_row, v_row) = row.split_at(width);
            for g in 0..groups {
                let idx = r * groups + g;
                let off = idx * stride;
                let (k_codes, rest) = data[off..off + stride].split_at_mut(cb);
                let (k_qjl, v_codes) = rest.split_at_mut(qb);

                for (dst, &bits) in vec_buf[..gdim].iter_mut().zip(&k_row[g * gdim..][..gdim]) {
                    *dst = unpack(bits);
                }
                let (k_norm, k_res_norm) = qtz
                    .quantize_key_into(&vec_buf[..gdim], &mut scratch[..gdim], k_codes, k_qjl)
                    .map_err(|e| e.to_string())?;

                for (dst, &bits) in vec_buf[..gdim].iter_mut().zip(&v_row[g * gdim..][..gdim]) {
                    *dst = unpack(bits);
                }
                let v_norm = qtz
                    .quantize_value_into(&vec_buf[..gdim], &mut scratch[..gdim], v_codes)
                    .map_err(|e| e.to_string())?;

                let m = idx * 3;
                meta[m] = k_norm;
                meta[m + 1] = k_res_norm;
                meta[m + 2] = v_norm;
            }
        }
        Ok(Self { data, meta })
    }

    fn group(
        &self,
        qtz: &turbo::TurboQuantizer,
        width: usize,
        row: usize,
        start: usize,
        k: &mut [f32],
        v: &mut [f32],
    ) {
        let gdim = qtz.head_dim();
        let groups = width / gdim;
        let cb = qtz.code_bytes();
        let qb = qtz.qjl_bytes();
        let stride = 2 * cb + qb;
        let end = start + k.len();
        let mut scratch = [0.0_f32; TURBO_MAX_DIM];
        let mut k_buf = [0.0_f32; TURBO_MAX_DIM];
        let mut v_buf = [0.0_f32; TURBO_MAX_DIM];

        for g in (start / gdim)..end.div_ceil(gdim) {
            let idx = row * groups + g;
            let off = idx * stride;
            let k_codes = &self.data[off..off + cb];
            let k_qjl = &self.data[off + cb..off + cb + qb];
            let v_codes = &self.data[off + cb + qb..off + stride];
            let m = idx * 3;
            let (k_norm, k_res_norm, v_norm) = (self.meta[m], self.meta[m + 1], self.meta[m + 2]);

            let g_start = g * gdim;
            let lo = start.max(g_start) - g_start;
            let hi = end.min(g_start + gdim) - g_start;
            let dst_lo = g_start + lo - start;
            let dst_hi = g_start + hi - start;
            if lo == 0 && hi == gdim {
                qtz.dequantize_key_raw(
                    k_norm,
                    k_res_norm,
                    k_codes,
                    k_qjl,
                    &mut scratch[..gdim],
                    &mut k[dst_lo..dst_hi],
                );
                qtz.dequantize_value_raw(v_norm, v_codes, &mut v[dst_lo..dst_hi]);
            } else {
                qtz.dequantize_key_raw(
                    k_norm,
                    k_res_norm,
                    k_codes,
                    k_qjl,
                    &mut scratch[..gdim],
                    &mut k_buf[..gdim],
                );
                qtz.dequantize_value_raw(v_norm, v_codes, &mut v_buf[..gdim]);
                k[dst_lo..dst_hi].copy_from_slice(&k_buf[lo..hi]);
                v[dst_lo..dst_hi].copy_from_slice(&v_buf[lo..hi]);
            }
        }
    }
}

pub(super) struct PagedKv {
    scan: Option<Scan>,
    pages: Vec<Vec<u16>>,
    packed: Vec<Packed>,
    turbo: Option<Box<turbo::TurboQuantizer>>,
    turbo_pages: Vec<TurboPage>,
    bits: u8,
    refine: bool,
    keep_pages: usize,
    width: usize,
    /// Channels whose rows lie together in a page. For each such part come its
    /// sixteen keys by column, `[channel][row]`, and then its values by row. With
    /// the whole width it is one row after the other, a key and its value, the
    /// only order that can be compressed or read by `iter`.
    part: usize,
    limit: usize,
    len: usize,
}

impl PagedKv {
    pub fn projected_bytes(width: usize, limit: usize, batch: usize) -> Result<usize> {
        if let Some(bits) = turbo_mode()? {
            Self::estimate_turbo(width, limit, bits, batch)
        } else {
            Self::estimate(width, limit, mode()?, batch)
        }
    }
    fn estimate_turbo(width: usize, limit: usize, bits: u8, batch: usize) -> Result<usize> {
        let Some(tb) = turbo::TurboBits::from_bits(bits) else {
            return Err("invalid turbo KV bit width".into());
        };
        let Some(gdim) = turbo_group_dim(width) else {
            return Err("invalid turbo KV shape (width must be a positive multiple of 32)".into());
        };
        if limit == 0 || !(1..=MAX_BATCH).contains(&batch) {
            return Err("invalid KV shape or compression format".into());
        }
        let qtz = turbo::TurboQuantizer::new(gdim, tb, TURBO_SEED).map_err(|e| e.to_string())?;
        let (_, _, page_bytes) =
            TurboPage::layout(width, &qtz).ok_or("invalid turbo KV page layout")?;
        let pages = limit.div_ceil(PAGE);
        // Pin page 0 as FP16 attention sink alongside the rolling hot suffix.
        let full = pages.min(turbo_keep(batch) + 1);
        let cold = turbo_packed_pages(limit).saturating_sub(1);
        let bytes = (|| {
            let directory = pages.checked_mul(size_of::<Vec<u16>>())?;
            let hot = full
                .checked_mul(2 * PAGE * size_of::<u16>())?
                .checked_mul(width)?;
            let extra = page_bytes
                .checked_add(size_of::<TurboPage>())?
                .checked_mul(cold)?;
            directory
                .checked_add(hot)?
                .checked_add(extra)?
                .checked_add(qtz.allocated_bytes())
        })();
        bytes
            .filter(|&n| n <= isize::MAX as usize)
            .ok_or_else(|| "KV page size overflow".into())
    }
    pub(super) fn estimate(width: usize, limit: usize, bits: u8, batch: usize) -> Result<usize> {
        if width == 0
            || limit == 0
            || !(1..=MAX_BATCH).contains(&batch)
            || !matches!(bits, 2 | 4 | 16)
            || (bits != 16 && !width.is_multiple_of(value_group(bits)))
        {
            return Err("invalid KV shape or compression format".into());
        }
        let pages = limit.div_ceil(PAGE);
        let full = if bits == 16 {
            pages
        } else {
            pages.min(keep(batch, bits))
        };
        let cold = packed_pages(limit, bits);
        let bytes = (|| {
            let directory = pages.checked_mul(size_of::<Vec<u16>>())?;
            let hot = full
                .checked_mul(2 * PAGE * size_of::<u16>())?
                .checked_mul(width)?;
            let extra = if cold == 0 {
                0
            } else {
                let per_channel = 2 * PAGE * bits as usize / 8 + size_of::<Axis>();
                let data = per_channel.checked_mul(width)?;
                let axes = (width / value_group(bits)).checked_mul(PAGE * size_of::<Axis>())?;
                data.checked_add(axes)?
                    .checked_add(size_of::<Packed>())?
                    .checked_mul(cold)?
            };
            directory.checked_add(hot)?.checked_add(extra)
        })();
        bytes
            .filter(|&n| n <= isize::MAX as usize)
            .ok_or_else(|| "KV page size overflow".into())
    }

    pub fn new(width: usize, limit: usize, batch: usize) -> Result<Self> {
        if let Some(bits) = turbo_mode()? {
            return Self::with_turbo(width, limit, bits, batch);
        }
        static REFINE: OnceLock<bool> = OnceLock::new();
        let mut cache = Self::with_bits(width, limit, mode()?, batch)?;
        cache.refine = cache.compressed()
            && *REFINE.get_or_init(|| std::env::var("ML2_KV_REFINE").as_deref() == Ok("1"));
        Ok(cache)
    }
    pub(super) fn with_turbo(width: usize, limit: usize, bits: u8, batch: usize) -> Result<Self> {
        Self::estimate_turbo(width, limit, bits, batch)?;
        let tb = turbo::TurboBits::from_bits(bits).ok_or("invalid turbo KV bit width")?;
        let gdim = turbo_group_dim(width)
            .ok_or("invalid turbo KV shape (width must be a positive multiple of 32)")?;
        let qtz = turbo::TurboQuantizer::new(gdim, tb, TURBO_SEED).map_err(|e| e.to_string())?;
        let cold = turbo_packed_pages(limit).saturating_sub(1);
        Ok(Self {
            scan: None,
            pages: reserved(limit.div_ceil(PAGE))?,
            packed: Vec::new(),
            turbo: Some(Box::new(qtz)),
            turbo_pages: reserved(cold)?,
            bits,
            refine: false,
            keep_pages: turbo_keep(batch),
            width,
            part: width,
            limit,
            len: 0,
        })
    }
    pub(super) fn with_bits(width: usize, limit: usize, bits: u8, batch: usize) -> Result<Self> {
        Self::estimate(width, limit, bits, batch)?;
        let cold = packed_pages(limit, bits);
        Ok(Self {
            scan: None,
            pages: reserved(limit.div_ceil(PAGE))?,
            packed: reserved(cold)?,
            turbo: None,
            turbo_pages: Vec::new(),
            bits,
            refine: false,
            keep_pages: if bits == 16 {
                batch.div_ceil(PAGE)
            } else {
                keep(batch, bits)
            },
            width,
            part: width,
            limit,
            len: 0,
        })
    }
    /// Store the rows of each head of `d` channels together. Attention reads
    /// one head at a time, and over a long text waits for nothing but memory.
    pub fn by_head(mut self, d: usize) -> Self {
        if !self.compressed()
            && self.len == 0
            && d != 0
            && d < self.width.min(129)
            && self.width.is_multiple_of(d)
        {
            self.part = d;
        }
        self
    }
    pub fn split(&self) -> bool {
        self.part != self.width
    }
    /// Where one channel of the key of `row` lies in a page.
    fn key_at(&self, row: usize, channel: usize) -> usize {
        let within = channel % self.part;
        if self.split() {
            2 * PAGE * (channel - within) + PAGE * within + row
        } else {
            2 * row * self.width + channel
        }
    }
    /// The same for its value. The channels of a part follow each other.
    fn value_at(&self, row: usize, channel: usize) -> usize {
        let within = channel % self.part;
        if self.split() {
            2 * PAGE * (channel - within) + (PAGE + row) * self.part + within
        } else {
            (2 * row + 1) * self.width + channel
        }
    }
    /// Copy one row between a page split by head and its plain form, a key and
    /// then a value.
    fn gather(&self, page: &[u16], row: usize, plain: &mut [u16]) {
        let (key, value) = plain.split_at_mut(self.width);
        for (c, (k, v)) in key.iter_mut().zip(value).enumerate() {
            (*k, *v) = (page[self.key_at(row, c)], page[self.value_at(row, c)]);
        }
    }
    fn scatter(&self, page: &mut [u16], row: usize, plain: &[u16]) {
        let (key, value) = plain.split_at(self.width);
        for (c, (&k, &v)) in key.iter().zip(value).enumerate() {
            page[self.key_at(row, c)] = k;
            page[self.value_at(row, c)] = v;
        }
    }
    /// The page with `row`, if the row is there and `start..start + d` lies in
    /// one part.
    fn find(&self, page: usize, row: usize, start: usize, d: usize) -> Option<&[u16]> {
        let together = start % self.part + d <= self.part;
        let there = row < PAGE && page * PAGE + row < self.len;
        let data = self.pages.get(page)?;
        (together && there && self.value_at(row, start) + d <= data.len()).then_some(data)
    }
    /// The sixteen keys of one head by column, and its values by row. The rows
    /// after the last one hold anything finite or not.
    #[cfg(target_arch = "aarch64")]
    pub fn head(&self, page: usize, start: usize) -> Result<[&[u16]; 2]> {
        let (d, data) = (self.part, self.find(page, 0, start, self.part));
        match data.and_then(|data| data.get(2 * PAGE * start..2 * PAGE * (start + d))) {
            Some(data) if self.split() => Ok(data.split_at(PAGE * d).into()),
            _ => Err("expired FP16 KV page".into()),
        }
    }
    pub fn len(&self) -> usize {
        self.len
    }
    pub fn profile(&mut self, enabled: bool) {
        self.scan = enabled.then(Scan::default);
    }
    pub fn profiling(&self) -> bool {
        self.scan.is_some()
    }
    pub fn visit(&self, groups: usize, end: usize, cold: usize, unpack_ns: u64) {
        if let Some(s) = &self.scan {
            s.visits
                .fetch_add((groups * end.div_ceil(PAGE)) as u64, Relaxed);
            if cold > 0 {
                s.cold.fetch_add((groups * cold) as u64, Relaxed);
            }
            if unpack_ns > 0 {
                s.unpack_ns.fetch_add(unpack_ns, Relaxed);
            }
        }
    }
    pub fn finish_profile(&mut self, p: &mut super::Phases) {
        if let Some(s) = self.scan.take() {
            p.kv_page_visits += s.visits.into_inner();
            p.packed_page_visits += s.cold.into_inner();
            p.tiled_unpack += std::time::Duration::from_nanos(s.unpack_ns.into_inner());
        }
    }
    pub fn allocated(&self) -> usize {
        self.pages.capacity() * size_of::<Vec<u16>>()
            + self.packed.capacity() * size_of::<Packed>()
            + self.turbo_pages.capacity() * size_of::<TurboPage>()
            + self
                .pages
                .iter()
                .map(|p| p.capacity() * size_of::<u16>())
                .sum::<usize>()
            + self
                .packed
                .iter()
                .map(|p| p.bytes.capacity() + p.axes.capacity() * size_of::<Axis>())
                .sum::<usize>()
            + self
                .turbo_pages
                .iter()
                .map(TurboPage::allocated)
                .sum::<usize>()
            + self
                .turbo
                .as_deref()
                .map_or(0, turbo::TurboQuantizer::allocated_bytes)
    }
    /// Compressed pages may already have recycled the required FP16 history.
    pub fn rewind(&mut self, len: usize) -> Result<()> {
        if self.compressed() || len > self.len {
            return Err("cannot rewind compressed or incomplete KV state".into());
        }
        // Exact-prefix replay often grows the same suffix repeatedly. Keep
        // at most one batch of empty buffers within the admitted page limit.
        // Cleared pages expose no rows, even on a failed subsequent push.
        let used = len.div_ceil(PAGE);
        self.pages.truncate(used + self.keep_pages);
        let (active, spare) = self.pages.split_at_mut(used);
        for page in spare {
            page.clear();
        }
        if let Some(tail) = active.last_mut()
            && self.part == self.width
        {
            tail.truncate(((len - 1) % PAGE + 1) * 2 * self.width);
        }
        self.len = len;
        Ok(())
    }
    pub fn compressed(&self) -> bool {
        self.bits != 16 || self.turbo.is_some()
    }
    pub fn visible_packed(&self, visible: usize) -> usize {
        if self.turbo.is_some() {
            turbo_packed_pages(visible)
        } else {
            packed_pages(visible, self.bits)
        }
    }
    pub fn has_first_page(&self) -> bool {
        self.pages.first().is_some_and(|page| !page.is_empty())
    }
    // KV2 uses standard FP16 attention through the last wholly warm prefix.
    // Decide from the query's own visibility even if a later query in this
    // batch packed the first page. KV4 retains its existing tiled contract.
    pub fn exact_prefix(&self, visible: usize) -> bool {
        if self.turbo.is_some() {
            self.visible_packed(visible) == 0
        } else {
            self.bits == 16 || (self.bits == 2 && self.visible_packed(visible) == 0)
        }
    }
    pub fn width(&self) -> usize {
        self.width
    }

    /// Give the FP16 rows of the first `len` positions to `each` in order, some
    /// at a time. A row is a key and then a value, whatever the order here.
    pub fn rows<E>(
        &self,
        len: usize,
        mut each: impl FnMut(&[u16]) -> std::result::Result<(), E>,
    ) -> Option<std::result::Result<(), E>> {
        if self.compressed() || len > self.len {
            return None;
        }
        let mut plain = vec![0; if self.split() { 2 * self.width } else { 0 }];
        for (i, page) in self.pages.iter().take(len.div_ceil(PAGE)).enumerate() {
            let count = PAGE.min(len - i * PAGE);
            if !self.split() {
                if let Err(e) = each(&page[..count * 2 * self.width]) {
                    return Some(Err(e));
                }
                continue;
            }
            for row in 0..count {
                self.gather(page, row, &mut plain);
                if let Err(e) = each(&plain) {
                    return Some(Err(e));
                }
            }
        }
        Some(Ok(()))
    }
    /// FP16 rows at positions `start..end`, plain as `rows` gives them, each
    /// with its position. None if the cache is compressed or a row is gone.
    pub fn rows_span<E>(
        &self,
        start: usize,
        end: usize,
        mut each: impl FnMut(usize, &[u16]) -> std::result::Result<(), E>,
    ) -> Option<std::result::Result<(), E>> {
        if self.compressed() || start > end || end > self.len {
            return None;
        }
        let row_len = 2 * self.width;
        let mut plain = vec![0; if self.split() { row_len } else { 0 }];
        for pos in start..end {
            let (page, row) = (pos / PAGE, pos % PAGE);
            let data = self.pages.get(page)?;
            if self.split() {
                if data.len() < 2 * PAGE * self.width {
                    return None;
                }
                self.gather(data, row, &mut plain);
                if let Err(e) = each(pos, &plain) {
                    return Some(Err(e));
                }
            } else {
                let src = data.get(row * row_len..(row + 1) * row_len)?;
                if let Err(e) = each(pos, src) {
                    return Some(Err(e));
                }
            }
        }
        Some(Ok(()))
    }

    /// Fill an empty cache with `len` rows from `read`, as `rows` gave them.
    pub fn restore(
        &mut self,
        len: usize,
        mut read: impl FnMut(&mut [u16]) -> Result<()>,
    ) -> Result<()> {
        if self.compressed() || self.len != 0 || len > self.limit {
            return Err("cannot restore this KV state".into());
        }
        self.pages.clear();
        for first in (0..len).step_by(PAGE) {
            let mut page = reserved(2 * PAGE * self.width)?;
            page.resize(PAGE.min(len - first) * 2 * self.width, 0);
            read(&mut page)?;
            // Every exponent bit set is infinity or not a number.
            if page.iter().any(|&v| v & 0x7c00 == 0x7c00) {
                return Err("nonfinite KV row".into());
            }
            if self.split() {
                let mut split = reserved(2 * PAGE * self.width)?;
                split.resize(2 * PAGE * self.width, 0);
                for (row, plain) in page.chunks_exact(2 * self.width).enumerate() {
                    self.scatter(&mut split, row, plain);
                }
                page = split;
            }
            self.pages.push(page);
        }
        self.len = len;
        Ok(())
    }

    pub fn push(&mut self, key: &[f32], value: &[f32]) -> Result<()> {
        if self.len >= self.limit || key.len() != self.width || value.len() != self.width {
            return Err("KV capacity or row shape mismatch".into());
        }
        let index = self.len / PAGE;
        if index == self.pages.len() {
            let page = if self.turbo.is_some() {
                // Keep page 0 pinned as exact FP16 attention sink.
                if index > self.keep_pages {
                    let mut recycled = std::mem::take(&mut self.pages[index - self.keep_pages]);
                    recycled.clear();
                    recycled
                } else {
                    reserved(2 * PAGE * self.width)?
                }
            } else if self.compressed() && index >= self.keep_pages {
                let mut recycled = std::mem::take(&mut self.pages[index - self.keep_pages]);
                recycled.clear();
                recycled
            } else {
                reserved(2 * PAGE * self.width)?
            };
            self.pages.push(page);
        }
        if self.split() {
            // A row only counts once `len` covers it.
            let (row, part) = (self.len % PAGE, self.part);
            let page = &mut self.pages[index];
            page.resize(2 * PAGE * self.width, 0);
            let parts = key.chunks(part).zip(value.chunks(part));
            for (place, (key, value)) in page.chunks_mut(2 * PAGE * part).zip(parts) {
                let (keys, values) = place.split_at_mut(PAGE * part);
                let mut half = [0; 128];
                encode_halves(key, &mut half[..part])?;
                for (column, &k) in keys.as_chunks_mut::<PAGE>().0.iter_mut().zip(&half) {
                    column[row] = k;
                }
                encode_halves(value, &mut values[row * part..][..part])?;
            }
            self.len += 1;
            return Ok(());
        }
        let page = &mut self.pages[index];
        let start = page.len();
        page.resize(start + 2 * self.width, 0);
        let (k, v) = page[start..].split_at_mut(self.width);
        if let Err(e) = encode_halves(key, k).and_then(|()| encode_halves(value, v)) {
            page.truncate(start);
            return Err(e.into());
        }
        if let Some(qtz) = &self.turbo {
            let needed = self.visible_packed(self.len + 1).saturating_sub(1);
            if needed > self.turbo_pages.len() {
                let source = &self.pages[1 + self.turbo_pages.len()];
                match TurboPage::pack(source, self.width, qtz) {
                    Ok(p) => self.turbo_pages.push(p),
                    Err(e) => {
                        self.pages[index].truncate(start);
                        return Err(e);
                    }
                }
            }
        } else if self.visible_packed(self.len + 1) > self.packed.len() {
            let source = &self.pages[self.packed.len()];
            match Packed::pack(source, self.width, self.bits, self.refine) {
                Ok(p) => self.packed.push(p),
                Err(e) => {
                    self.pages[index].truncate(start);
                    return Err(e);
                }
            }
        }
        self.len += 1;
        Ok(())
    }
    /// `push` for several positions. One task stores one head of one page.
    pub fn push_rows(
        &mut self,
        pool: &mut Pool,
        keys: &[Vec<f32>],
        values: &[Vec<f32>],
    ) -> Result<()> {
        if keys.len() < 2 || !self.split() || self.compressed() || pool.threads() == 1 {
            for (k, v) in keys.iter().zip(values) {
                self.push(k, v)?;
            }
            return Ok(());
        }
        let (first, count, part) = (self.len, keys.len(), self.part);
        if count > self.limit - first
            || values.len() != count
            || keys.iter().chain(values).any(|row| row.len() != self.width)
        {
            return Err("KV capacity or row shape mismatch".into());
        }
        let size = 2 * PAGE * self.width;
        while self.pages.len() < (first + count).div_ceil(PAGE) {
            self.pages.push(reserved(size)?);
        }
        let mut tasks = Vec::new();
        for (index, page) in self.pages.iter_mut().enumerate().skip(first / PAGE) {
            page.resize(size, 0);
            let heads = page.chunks_mut(2 * PAGE * part).enumerate();
            tasks.extend(heads.map(|(head, place)| (index * PAGE, head * part, place)));
        }
        pool.for_each(true, &mut tasks, |_, (base, start, place)| {
            let (columns, rows) = place.split_at_mut(PAGE * part);
            let mut half = [0; 128];
            for position in first.max(*base)..(first + count).min(*base + PAGE) {
                let (row, from) = (position - *base, position - first);
                let span = *start..*start + part;
                encode_halves(&keys[from][span.clone()], &mut half[..part])?;
                for (column, &k) in columns.as_chunks_mut::<PAGE>().0.iter_mut().zip(&half) {
                    column[row] = k;
                }
                encode_halves(&values[from][span], &mut rows[row * part..][..part])?;
            }
            Ok(())
        })?;
        // Rows only count once `len` covers them.
        self.len += count;
        Ok(())
    }
    /// Each query selects its own causal representation, even if later tokens
    /// in a batch have already triggered compression of its most recent page.
    pub fn group(
        &self,
        page: usize,
        row: usize,
        compressed: bool,
        start: usize,
        k: &mut [f32],
        v: &mut [f32],
    ) -> Result<()> {
        if compressed {
            if let Some(qtz) = &self.turbo {
                if page == 0 {
                    // Attention sink page 0 stays pinned in FP16.
                    let Some(data) = self.find(0, row, start, k.len()) else {
                        return Err("expired FP16 KV sink row".into());
                    };
                    for (i, (key, val)) in k.iter_mut().zip(v.iter_mut()).enumerate() {
                        *key = unpack(data[self.key_at(row, start + i)]);
                        *val = unpack(data[self.value_at(row, start + i)]);
                    }
                    return Ok(());
                }
                let t_page = page - 1;
                if k.len() != v.len()
                    || row >= PAGE
                    || t_page >= self.turbo_pages.len()
                    || start.checked_add(k.len()).is_none_or(|e| e > self.width)
                {
                    return Err("invalid turbo KV read".into());
                }
                self.turbo_pages[t_page].group(qtz, self.width, row, start, k, v);
            } else {
                self.packed[page].group(self.bits, self.width, row, start, k, v);
            }
        } else {
            let Some(data) = self.find(page, row, start, k.len()) else {
                return Err("expired FP16 KV row".into());
            };
            for (i, (key, val)) in k.iter_mut().zip(v.iter_mut()).enumerate() {
                *key = unpack(data[self.key_at(row, start + i)]);
                *val = unpack(data[self.value_at(row, start + i)]);
            }
        }
        Ok(())
    }
    /// FP16 key and value channels of one retained row of a page that is not
    /// split by head.
    #[cfg(target_arch = "aarch64")]
    pub fn half_row(&self, page: usize, row: usize, start: usize, d: usize) -> Result<[&[u16]; 2]> {
        match self.find(page, row, start, d) {
            Some(data) if !self.split() => {
                let [k, v] = [self.key_at(row, start), self.value_at(row, start)];
                Ok([&data[k..k + d], &data[v..v + d]])
            }
            _ => Err("expired FP16 KV row".into()),
        }
    }
    pub fn iter(&self) -> impl Iterator<Item = (&[u16], &[u16])> {
        // Never silently skip recycled pages when a caller requests a stale prefix.
        debug_assert!(self.has_first_page() || self.len == 0);
        assert!(!self.split(), "the rows of a head lie together");
        let width = self.width;
        self.pages[..self.len.div_ceil(PAGE)]
            .iter()
            .flat_map(move |p| p.chunks_exact(2 * width))
            .map(move |row| row.split_at(width))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use ml_tensor::quant::encode_half;

    #[test]
    fn prefix_replay_reuses_only_one_batch_and_never_exposes_old_values() {
        let mut kv = PagedKv::with_bits(1, 80, 16, 17).unwrap();
        for _ in 0..80 {
            kv.push(&[1.], &[2.]).unwrap();
        }
        let recycled = kv.pages[1].as_ptr();
        kv.rewind(16).unwrap();
        assert_eq!(kv.pages.len(), 3);
        assert_eq!(kv.iter().count(), 16);
        assert!(kv.push(&[-1.], &[f32::NAN]).is_err());
        assert_eq!(kv.iter().count(), 16);
        kv.push(&[-1.], &[3.]).unwrap();
        assert_eq!(kv.pages[1].as_ptr(), recycled);
        assert_eq!(kv.iter().count(), 17);
        assert_eq!(unpack(kv.iter().last().unwrap().1[0]), 3.);
        kv.rewind(0).unwrap();
        assert!(!kv.has_first_page());
        assert_eq!(kv.iter().count(), 0);
    }

    #[test]
    fn rewind_removes_partial_suffix_and_never_reuses_compressed_pages() {
        for cut in [0, 15, 16, 17] {
            let mut kv = PagedKv::with_bits(1, 33, 16, 8).unwrap();
            for i in 0..33 {
                kv.push(&[i as f32], &[0.]).unwrap();
            }
            kv.rewind(cut).unwrap();
            assert!(kv.rewind(cut + 1).is_err());
            kv.push(&[-1.], &[2.]).unwrap();
            assert_eq!(kv.iter().count(), cut + 1);
            let (k, v) = kv.iter().last().unwrap();
            assert_eq!((unpack(k[0]), unpack(v[0])), (-1., 2.));
            assert!(kv.allocated() <= PagedKv::estimate(1, 33, 16, 8).unwrap());
        }
        let mut packed = PagedKv::with_bits(32, 64, 4, 8).unwrap();
        assert!(packed.rewind(0).is_err());
    }

    #[test]
    fn batches_store_the_same_bits_as_single_rows() {
        let width = 12;
        let row = |t: usize, shift: usize| -> Vec<f32> {
            (0..width)
                .map(|i| ((t * 37 + i * 11 + shift) % 101) as f32 / 7. - 6.)
                .collect()
        };
        let saved = |kv: &PagedKv| {
            let mut all = Vec::new();
            kv.rows(kv.len(), |rows| {
                all.extend_from_slice(rows);
                Ok::<_, String>(())
            })
            .unwrap()
            .unwrap();
            all
        };
        for (threads, d) in [(1, 4), (3, 4), (3, 12)] {
            let mut pool = Pool::new(super::super::Parallelism {
                threads,
                ..super::super::CpuSettings::default().into()
            });
            let new = || {
                let kv = PagedKv::with_bits(width, 96, 16, 48).unwrap();
                kv.by_head(d)
            };
            let (mut one, mut many) = (new(), new());
            for count in [1, 14, 2, 48, 16, 5] {
                let first = one.len();
                let rows =
                    |shift| -> Vec<_> { (first..first + count).map(|t| row(t, shift)).collect() };
                let (keys, values) = (rows(0), rows(1));
                for (k, v) in keys.iter().zip(&values) {
                    one.push(k, v).unwrap();
                }
                many.push_rows(&mut pool, &keys, &values).unwrap();
                assert_eq!((many.len(), saved(&many)), (one.len(), saved(&one)));
                many.rewind(first + 1).unwrap();
                many.push_rows(&mut pool, &keys[1..], &values[1..]).unwrap();
                assert_eq!(saved(&many), saved(&one));
            }
            if many.split() && threads > 1 {
                // Nothing counts after a value that FP16 cannot hold.
                let len = many.len();
                let bad = vec![row(0, 0), vec![1e9; width]];
                assert!(many.push_rows(&mut pool, &bad, &bad).is_err());
                assert_eq!((many.len(), saved(&many)), (len, saved(&one)));
                let long = vec![row(0, 0); 96];
                assert!(many.push_rows(&mut pool, &long, &long).is_err());
            }
        }
    }

    #[test]
    fn rows_split_by_head_read_and_save_like_plain_ones() {
        let (d, width) = (4, 12);
        let row = |t: usize, shift: usize| -> Vec<f32> {
            (0..width)
                .map(|i| (t * 100 + i * 2 + shift) as f32)
                .collect()
        };
        let saved = |kv: &PagedKv, len: usize| {
            let mut all = Vec::new();
            let each = |rows: &[u16]| -> Result<()> {
                all.extend_from_slice(rows);
                Ok(())
            };
            kv.rows(len, each).unwrap().unwrap();
            all
        };
        for len in [1, 15, 16, 17, 40] {
            let mut plain = PagedKv::with_bits(width, 48, 16, 8).unwrap();
            let mut split = PagedKv::with_bits(width, 48, 16, 8).unwrap().by_head(d);
            assert!(split.split() && !plain.split());
            for kv in [&mut plain, &mut split] {
                for t in 0..len {
                    kv.push(&row(t, 0), &row(t, 1)).unwrap();
                }
                // Neither a refused row nor one taken back leaves a trace.
                assert!(kv.push(&row(0, 0), &vec![1e9; width]).is_err());
                assert_eq!(kv.len(), len);
                kv.push(&row(9, 0), &row(9, 0)).unwrap();
                kv.rewind(len - 1).unwrap();
                kv.push(&row(len - 1, 0), &row(len - 1, 1)).unwrap();
                assert!(kv.allocated() <= PagedKv::estimate(width, 48, 16, 8).unwrap());
            }
            let want = saved(&plain, len);
            assert!(
                saved(&split, len) == want && split.rows(len + 1, |_| Ok::<_, ()>(())).is_none()
            );
            let mut rest = want.as_slice();
            let mut back = PagedKv::with_bits(width, 48, 16, 8).unwrap().by_head(d);
            back.restore(len, |rows| {
                let (now, later) = rest.split_at(rows.len());
                rows.copy_from_slice(now);
                rest = later;
                Ok(())
            })
            .unwrap();
            back.push(&row(len, 0), &row(len, 1)).unwrap();
            assert_eq!(saved(&back, len), want);
            for t in 0..len {
                for start in (0..width).step_by(d) {
                    let [mut a, mut b, mut k, mut v] = [[0.; 4]; 4];
                    plain
                        .group(t / PAGE, t % PAGE, false, start, &mut a, &mut b)
                        .unwrap();
                    for kv in [&split, &back] {
                        kv.group(t / PAGE, t % PAGE, false, start, &mut k, &mut v)
                            .unwrap();
                        assert_eq!((a, b), (k, v));
                    }
                }
            }
            let [mut k, mut v] = [[0.; 4]; 2];
            assert!(split.group(0, 0, false, 2, &mut k, &mut v).is_err());
            if len % PAGE != 0 {
                assert!(
                    split
                        .group(len / PAGE, len % PAGE, false, 0, &mut k, &mut v)
                        .is_err()
                );
            }
        }
        let packed = PagedKv::with_bits(64, 64, 4, 8).unwrap().by_head(32);
        assert!(!packed.split());
    }

    #[test]
    fn optional_page_counters_are_scoped_to_one_scan() {
        let mut kv = PagedKv::with_bits(32, 64, 4, 8).unwrap();
        let mut phases = super::super::Phases::default();
        kv.visit(3, 17, 0, 0);
        kv.profile(true);
        kv.visit(3, 48, 1, 37);
        kv.visit(1, 49, 1, 21);
        kv.finish_profile(&mut phases);
        kv.finish_profile(&mut phases);
        assert_eq!((phases.kv_page_visits, phases.packed_page_visits), (13, 4));
        assert_eq!(phases.tiled_unpack.as_nanos(), 58);
    }

    #[test]
    fn page_accounting_rounds_up_and_checks_overflow() {
        let one = 64 * 2 * PAGE * size_of::<u16>() + size_of::<Vec<u16>>();
        for n in [1, PAGE - 1, PAGE, PAGE + 1, 8191, 8192] {
            assert_eq!(
                PagedKv::estimate(64, n, 16, MAX_BATCH).unwrap(),
                one * n.div_ceil(PAGE)
            );
        }
        for (width, n) in [(0, 1), (1, 0), (usize::MAX, 1), (64, usize::MAX)] {
            assert!(PagedKv::with_bits(width, n, 16, MAX_BATCH).is_err());
        }
    }

    #[test]
    fn causal_iteration_and_rollback_at_page_boundary() {
        let mut kv = PagedKv::with_bits(2, PAGE + 1, 16, MAX_BATCH).unwrap();
        assert!(kv.pages.is_empty());
        assert!(kv.push(&[1.], &[1., 2.]).is_err());
        assert!(kv.pages.is_empty());
        for i in 0..=PAGE {
            let f = i as f32;
            if i == PAGE {
                assert!(kv.push(&[f, -f], &[1., f32::NAN]).is_err());
                assert_eq!((kv.len(), kv.iter().count()), (PAGE, PAGE));
            }
            kv.push(&[f, -f], &[f + 1., f + 2.]).unwrap();
            assert_eq!(kv.pages.len(), i / PAGE + 1);
            assert_eq!(kv.iter().count(), i + 1);
        }
        assert!(kv.push(&[0.; 2], &[0.; 2]).is_err());
        assert_eq!(kv.len(), PAGE + 1);
        for (i, (k, v)) in kv.iter().enumerate() {
            let f = i as f32;
            assert_eq!(k, &[encode_half(f).unwrap(), encode_half(-f).unwrap()]);
            assert_eq!(
                v,
                &[encode_half(f + 1.).unwrap(), encode_half(f + 2.).unwrap()]
            );
        }
    }
}

#[cfg(test)]
mod compressed_tests {
    use super::*;

    #[test]
    fn reserved_payload_and_directory_bound_peak_across_recycling() {
        for bits in [2, 4] {
            for batch in [1, 32, MAX_BATCH] {
                for limit in [1, 47, 48, 49, 176, 177, 271, 272, 273, 8192] {
                    let mut kv = PagedKv::with_bits(64, limit, bits, batch).unwrap();
                    let projected = PagedKv::estimate(64, limit, bits, batch).unwrap();
                    for t in 0..limit {
                        if t % PAGE == 0 {
                            assert!(kv.push(&[f32::NAN; 64], &[1.; 64]).is_err());
                            assert_eq!(kv.len(), t);
                        }
                        kv.push(&[t as f32; 64], &[1.; 64]).unwrap();
                    }
                    let actual = kv.pages.capacity() * size_of::<Vec<u16>>()
                        + kv.pages.iter().map(|v| v.capacity() * 2).sum::<usize>()
                        + kv.packed.capacity() * size_of::<Packed>()
                        + kv.packed
                            .iter()
                            .map(|p| p.bytes.capacity() + p.axes.capacity() * size_of::<Axis>())
                            .sum::<usize>();
                    assert_eq!(actual, projected);
                    if limit == 8192 {
                        assert!(actual * 2 < PagedKv::estimate(64, limit, 16, batch).unwrap());
                    }
                }
            }
            assert!(PagedKv::with_bits(33, 99, bits, 32).is_err());
            assert!(PagedKv::estimate(usize::MAX - 31, usize::MAX, bits, 32).is_err());
        }
    }

    #[test]
    fn two_bit_history_keeps_recent_rows_and_separates_value_outliers() {
        let mut kv = PagedKv::with_bits(64, 288, 2, 32).unwrap();
        let mut k = [0.; 64];
        let mut v = [0.; 64];
        for t in 0..288 {
            // First and second half of every 32-value region have very
            // different ranges. Each is exactly representable on its own.
            let values = std::array::from_fn::<_, 64, _>(|c| {
                (c / 16) as f32 * 128. + (c % 4) as f32 + t as f32
            });
            kv.push(&[t as f32; 64], &values).unwrap();
        }
        assert_eq!(kv.visible_packed(271), 0);
        assert_eq!(kv.visible_packed(272), 1);
        assert_eq!(kv.visible_packed(287), 1);
        assert_eq!(kv.visible_packed(288), 2);
        assert_eq!(kv.packed.len(), 2);
        assert_eq!(kv.packed[0].bytes.len(), 2 * 64 * PAGE / 4);
        for page in 0..2 {
            // Page 0 row 1 is between key levels. Earlier queries still
            // access the exact row in a batch that crossed compression.
            let base = (page * PAGE) as f32;
            kv.group(page, 1, false, 0, &mut k, &mut v).unwrap();
            assert_eq!(k, [base + 1.; 64]);
            kv.group(page, 1, true, 0, &mut k, &mut v).unwrap();
            assert_eq!(k, [base; 64]);
            for (c, x) in v.iter().enumerate() {
                assert_eq!(*x, (c / 16) as f32 * 128. + (c % 4) as f32 + base + 1.);
            }
            kv.group(page, 0, true, 32, &mut k[..32], &mut v[..32])
                .unwrap();
            assert_eq!(k[..32], [base; 32]);
            assert_eq!(v[0], 256. + base);
            assert_eq!(v[31], 387. + base);
        }
    }

    #[test]
    fn refinement_reduces_cold_page_error_without_payload_growth() {
        let mut rows = vec![];
        for t in 0..PAGE {
            for i in 0..128 {
                let x = if i == 0 {
                    2.
                } else {
                    ((i + t * 3) % 19) as f32 / 7.
                };
                rows.push(ml_tensor::quant::encode_half(x).unwrap());
            }
        }
        for bits in [2, 4] {
            let base = Packed::pack(&rows, 64, bits, false).unwrap();
            let refined = Packed::pack(&rows, 64, bits, true).unwrap();
            assert_eq!(base.bytes.len(), refined.bytes.len());
            assert_eq!(base.axes.len(), refined.axes.len());
            let errors = |p: &Packed| {
                let mut sum = [0f64; 2];
                for (r, row) in rows.as_chunks::<128>().0.iter().enumerate() {
                    let (mut k, mut v) = ([0.; 64], [0.; 64]);
                    p.group(bits, 64, r, 0, &mut k, &mut v);
                    assert_eq!(k[0], 2.);
                    for (i, (&x, y)) in row.iter().zip(k.into_iter().chain(v)).enumerate() {
                        sum[i / 64] += (f64::from(unpack(x)) - f64::from(y)).powi(2);
                    }
                }
                sum
            };
            let before = errors(&base);
            let after = errors(&refined);
            eprintln!("kv_bits={bits} squared_error_before={before:?} after={after:?}");
            assert!(after[0] < before[0] && after[1] < before[1]);
        }
    }

    #[test]
    fn asymmetric_axes_include_constant_groups_and_bounds() {
        for bits in [2, 4] {
            let limit = residual(bits) + PAGE;
            let mut kv = PagedKv::with_bits(64, limit, bits, 32).unwrap();
            for t in 0..limit {
                let k: [f32; 64] = std::array::from_fn(|c| {
                    if c == 1 {
                        -2.
                    } else {
                        c as f32 * 32. + t as f32
                    }
                });
                let v: [f32; 64] = std::array::from_fn(|c| {
                    if c < 32 {
                        c as f32 - t as f32 * 128.
                    } else {
                        5.
                    }
                });
                kv.push(&k, &v).unwrap();
            }
            for t in 0..16 {
                let (mut k, mut v) = ([0.; 64], [0.; 64]);
                kv.group(0, t, true, 0, &mut k, &mut v).unwrap();
                let step = 1.0 / ((1 << bits) - 1) as f32;
                for c in 0..64 {
                    if c == 1 {
                        assert_eq!(k[c], -2.);
                    } else {
                        assert!((k[c] - (c * 32 + t) as f32).abs() <= 7.5 * step + 0.001);
                    }
                    if c >= 32 {
                        assert_eq!(v[c], 5.);
                    } else {
                        assert!((v[c] - (c as f32 - t as f32 * 128.)).abs() <= 15.5 * step + 0.001);
                    }
                }
            }
        }
    }
}

#[cfg(test)]
mod turbo_kv_tests {
    use super::*;

    fn next_u64(state: &mut u64) -> u64 {
        *state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = *state;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    fn next_normal(state: &mut u64) -> f32 {
        let u1 = ((next_u64(state) >> 11) as f64 + 1.0) / ((1u64 << 53) as f64 + 1.0);
        let u2 = (next_u64(state) >> 11) as f64 / (1u64 << 53) as f64;
        ((-2.0 * u1.ln()).sqrt() * (2.0 * std::f64::consts::PI * u2).cos()) as f32
    }

    fn cosine(a: &[f32], b: &[f32]) -> f64 {
        let (mut ab, mut aa, mut bb) = (0.0_f64, 0.0_f64, 0.0_f64);
        for (&x, &y) in a.iter().zip(b) {
            let (xd, yd) = (f64::from(x), f64::from(y));
            ab += xd * yd;
            aa += xd * xd;
            bb += yd * yd;
        }
        ab / (aa.sqrt() * bb.sqrt())
    }

    fn rel_err(truth: &[f32], approx: &[f32]) -> f64 {
        let (mut err2, mut norm2) = (0.0_f64, 0.0_f64);
        for (&t, &a) in truth.iter().zip(approx) {
            let d = f64::from(a - t);
            err2 += d * d;
            norm2 += f64::from(t) * f64::from(t);
        }
        (err2 / norm2).sqrt()
    }

    #[test]
    fn env_parsing_validates_turbo_bits_and_defaults_off() {
        assert_eq!(
            parse_turbo(Err(std::env::VarError::NotPresent)).unwrap(),
            None
        );
        assert_eq!(parse_turbo(Ok("2")).unwrap(), Some(2));
        assert_eq!(parse_turbo(Ok("3")).unwrap(), Some(3));
        assert_eq!(parse_turbo(Ok("4")).unwrap(), Some(4));
        for bad in ["", "0", "1", "5", "8", "16", "true", " 3", "3 "] {
            assert!(parse_turbo(Ok(bad)).is_err(), "expected error for {bad:?}");
        }
        // Invalid widths, batch sizes, and bit widths rejected cleanly.
        for bad_bits in [0, 1, 5, 8, 16] {
            assert!(PagedKv::with_turbo(128, 64, bad_bits, 16).is_err());
        }
        for bad_width in [0, 1, 16, 33, 48, 95] {
            assert!(PagedKv::with_turbo(bad_width, 64, 3, 16).is_err());
        }
        assert!(PagedKv::with_turbo(128, 0, 3, 16).is_err());
        assert!(PagedKv::with_turbo(128, 64, 3, 0).is_err());
        assert!(PagedKv::estimate_turbo(usize::MAX - 31, usize::MAX, 3, 16).is_err());
    }

    #[test]
    fn round_trip_accuracy_across_cold_turbo_and_hot_fp16_pages() {
        const WIDTH: usize = 128;
        const LIMIT: usize = 128; // 8 pages: 6 cold turbo pages + 2 hot FP16 pages
        let mut rng = 0x1357_9BDF_2468_ACE0;
        let keys: Vec<Vec<f32>> = (0..LIMIT)
            .map(|_| (0..WIDTH).map(|_| next_normal(&mut rng)).collect())
            .collect();
        let vals: Vec<Vec<f32>> = (0..LIMIT)
            .map(|_| (0..WIDTH).map(|_| next_normal(&mut rng)).collect())
            .collect();

        for (bits, min_k_cos, min_v_cos, max_k_err, max_v_err) in [
            (2u8, 0.94, 0.92, 0.34, 0.38),
            (3u8, 0.98, 0.97, 0.20, 0.22),
            (4u8, 0.99, 0.99, 0.12, 0.12),
        ] {
            let mut kv = PagedKv::with_turbo(WIDTH, LIMIT, bits, 16)
                .unwrap()
                .by_head(64);
            assert!(kv.compressed());
            assert!(!kv.split());
            for (k, v) in keys.iter().zip(&vals) {
                kv.push(k, v).unwrap();
            }
            let cold = kv.visible_packed(LIMIT);
            assert_eq!(cold, 6);
            // Page 0 is pinned as an exact FP16 attention sink; pages 1..cold are TurboQuant.
            assert_eq!(kv.turbo_pages.len(), cold - 1);

            let (mut k_cos, mut v_cos, mut k_err, mut v_err) = (0.0, 0.0, 0.0, 0.0);
            let mut k_out = vec![0.0_f32; WIDTH];
            let mut v_out = vec![0.0_f32; WIDTH];
            for t in 0..PAGE {
                kv.group(0, t, true, 0, &mut k_out, &mut v_out).unwrap();
                assert!(cosine(&keys[t], &k_out) > 0.99999);
                assert!(cosine(&vals[t], &v_out) > 0.99999);
            }
            for t in PAGE..cold * PAGE {
                kv.group(t / PAGE, t % PAGE, true, 0, &mut k_out, &mut v_out)
                    .unwrap();
                k_cos += cosine(&keys[t], &k_out);
                v_cos += cosine(&vals[t], &v_out);
                k_err += rel_err(&keys[t], &k_out);
                v_err += rel_err(&vals[t], &v_out);
            }
            // Also verify sub-head read (d = 64 inside 128-dim block) on a turbo page.
            let (mut k_sub, mut v_sub) = ([0.0_f32; 64], [0.0_f32; 64]);
            kv.group(1, 0, true, 64, &mut k_sub, &mut v_sub).unwrap();
            kv.group(1, 0, true, 0, &mut k_out, &mut v_out).unwrap();
            assert_eq!(&k_sub[..], &k_out[64..]);
            assert_eq!(&v_sub[..], &v_out[64..]);

            let n = ((cold - 1) * PAGE) as f64;
            let (k_cos, v_cos, k_err, v_err) = (k_cos / n, v_cos / n, k_err / n, v_err / n);
            eprintln!(
                "turbo_kv bits={bits} K_cos={k_cos:.4} V_cos={v_cos:.4} K_rel_err={k_err:.4} V_rel_err={v_err:.4}"
            );
            assert!(
                k_cos > min_k_cos,
                "bits={bits}: K cos {k_cos} <= {min_k_cos}"
            );
            assert!(
                v_cos > min_v_cos,
                "bits={bits}: V cos {v_cos} <= {min_v_cos}"
            );
            assert!(
                k_err < max_k_err,
                "bits={bits}: K err {k_err} >= {max_k_err}"
            );
            assert!(
                v_err < max_v_err,
                "bits={bits}: V err {v_err} >= {max_v_err}"
            );

            // Hot FP16 suffix remains exact (up to FP16 rounding).
            for t in cold * PAGE..LIMIT {
                kv.group(t / PAGE, t % PAGE, false, 0, &mut k_out, &mut v_out)
                    .unwrap();
                assert!(cosine(&keys[t], &k_out) > 0.99999);
                assert!(cosine(&vals[t], &v_out) > 0.99999);
            }
        }
    }

    #[test]
    fn memory_footprint_matches_estimate_and_compresses_strongly_vs_fp16() {
        const WIDTH: usize = 1024;
        const LIMIT: usize = 8192;
        const BATCH: usize = 32;
        let fp16_bytes = PagedKv::estimate(WIDTH, LIMIT, 16, BATCH).unwrap();

        let mut ratios = [0.0_f64; 3];
        for (i, bits) in [2u8, 3, 4].iter().copied().enumerate() {
            let projected = PagedKv::estimate_turbo(WIDTH, LIMIT, bits, BATCH).unwrap();
            let mut kv = PagedKv::with_turbo(WIDTH, LIMIT, bits, BATCH).unwrap();
            let row = vec![0.25_f32; WIDTH];
            for _ in 0..LIMIT {
                kv.push(&row, &row).unwrap();
            }
            let allocated = kv.allocated();
            assert_eq!(allocated, projected, "bits={bits}: allocated != projected");
            let ratio = fp16_bytes as f64 / allocated as f64;
            ratios[i] = ratio;
            eprintln!("turbo_kv bits={bits} fp16={fp16_bytes} turbo={allocated} ratio={ratio:.3}x");
        }
        assert!(ratios[0] > 5.0, "2-bit ratio too low: {}", ratios[0]);
        assert!(
            ratios[1] > 3.5 && ratios[1] < 4.5,
            "3-bit ratio out of expected range: {}",
            ratios[1]
        );
        assert!(ratios[2] > 3.0, "4-bit ratio too low: {}", ratios[2]);
        assert!(ratios[0] > ratios[1] && ratios[1] > ratios[2]);
    }

    #[test]
    fn rewind_refusal_and_width_mismatch_rejection() {
        let mut kv = PagedKv::with_turbo(128, 80, 3, 16).unwrap();
        assert!(kv.rewind(0).is_err());
        assert!(kv.rows(0, |_| Ok::<_, ()>(())).is_none());
        assert!(kv.rows_span(0, 0, |_, _| Ok::<_, ()>(())).is_none());
        assert!(kv.restore(0, |_| Ok(())).is_err());

        // Width mismatch rejected without mutating len or pages.
        assert!(kv.push(&[1.0; 64], &[1.0; 128]).is_err());
        assert!(kv.push(&[1.0; 128], &[1.0; 64]).is_err());
        assert_eq!(kv.len(), 0);
        assert!(kv.pages.is_empty());

        for t in 0..64 {
            let k = vec![t as f32 * 0.01; 128];
            let v = vec![-(t as f32) * 0.01; 128];
            kv.push(&k, &v).unwrap();
        }
        assert!(kv.rewind(16).is_err());
        assert!(kv.rewind(64).is_err());
        assert_eq!(kv.len(), 64);

        // Non-finite push rolls back cleanly.
        assert!(kv.push(&[f32::NAN; 128], &[0.0; 128]).is_err());
        assert_eq!(kv.len(), 64);

        // Invalid group reads rejected cleanly.
        let (mut k, mut v) = ([0.0; 64], [0.0; 32]);
        assert!(kv.group(1, 0, true, 0, &mut k, &mut v).is_err());
        let (mut k, mut v) = ([0.0; 64], [0.0; 64]);
        assert!(kv.group(1, PAGE, true, 0, &mut k, &mut v).is_err());
        assert!(kv.group(1, 0, true, 96, &mut k, &mut v).is_err());
        assert!(
            kv.group(1 + kv.turbo_pages.len(), 0, true, 0, &mut k, &mut v)
                .is_err()
        );
    }
}
