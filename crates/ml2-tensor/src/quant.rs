//! Checked reference decoders for GGUF matrix rows. No model-sized expansion.
use crate::{cpu::decode_half, gguf::Kind};
#[cfg(all(target_arch = "aarch64", target_endian = "little"))]
mod arm;
#[cfg(all(target_arch = "aarch64", target_endian = "little"))]
pub(crate) use arm::q8 as neon_q8;
mod extra;
pub mod fill;
mod narrow;
mod packed;
mod q4_repack;
mod q6_repack;
mod repack32;
pub mod repacked;
mod screen;
mod screen8;
#[cfg(target_arch = "x86_64")]
mod x86;
pub use packed::{PackedK, arm_reference};
pub use q4_repack::{
    Q4kMatrix, Q4kRef, Q4kTokens, q4_repack_enabled, q4_repack_once_enabled, repack_by_default,
};
pub use q6_repack::{Q6kMatrix, Q6kRef, Q6kTokens};
pub use repack32::{Q8Tokens, Ref32};
pub use screen::{HeadActivation, HeadScreen, ScreenToken, head_screen_enabled};

/// Process-wide paired-row kernel switches. A supported instruction set
/// and compatible input shape are still required at each dispatch.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct ArmTiles {
    /// Single-activation row projections (including the final prompt head).
    pub decode: bool,
    /// Multi-token prefill panels, including their final partial tile.
    pub gemm: bool,
}

impl ArmTiles {
    fn resolve(legacy: bool, decode: Option<bool>, gemm: Option<bool>) -> Self {
        Self {
            decode: decode.unwrap_or(legacy),
            gemm: gemm.unwrap_or(legacy),
        }
    }

    /// Snapshot at first use. Explicit ML2_ARM_DECODE and ML2_ARM_GEMM
    /// values override ML2_ARM_TILES individually. Only "1" opts in.
    #[inline]
    pub fn current() -> Self {
        if !cfg!(all(target_arch = "aarch64", target_endian = "little")) {
            return Self::default();
        }
        static SETTINGS: std::sync::OnceLock<ArmTiles> = std::sync::OnceLock::new();
        *SETTINGS.get_or_init(|| {
            let flag = |name| std::env::var_os(name).map(|v| v == "1");
            Self::resolve(
                flag("ML2_ARM_TILES").unwrap_or(false),
                flag("ML2_ARM_DECODE"),
                flag("ML2_ARM_GEMM"),
            )
        })
    }
}

#[test]
fn arm_tiles_keep_independent_overrides() {
    assert_eq!(ArmTiles::resolve(false, None, None), ArmTiles::default());
    for legacy in [false, true] {
        for decode in [false, true] {
            for gemm in [false, true] {
                assert_eq!(
                    ArmTiles::resolve(legacy, Some(decode), Some(gemm)),
                    ArmTiles { decode, gemm }
                );
            }
            assert_eq!(
                ArmTiles::resolve(legacy, Some(decode), None),
                ArmTiles {
                    decode,
                    gemm: legacy
                }
            );
            assert_eq!(
                ArmTiles::resolve(legacy, None, Some(decode)),
                ArmTiles {
                    decode: legacy,
                    gemm: decode
                }
            );
        }
    }
}

// These independent opt-ins affect full four-token tiles only. Keep
// comparison mode on the original reductions even if both flags are set.
#[cfg(all(target_arch = "aarch64", target_endian = "little"))]
#[inline]
fn four_token_enabled(kind: Kind) -> bool {
    static FLAGS: std::sync::OnceLock<[bool; 2]> = std::sync::OnceLock::new();
    let flags = FLAGS.get_or_init(|| {
        ["ML2_ARM_Q5X4", "ML2_ARM_Q6X4"].map(|key| std::env::var_os(key).is_some_and(|v| v == "1"))
    });
    (match kind {
        Kind::Q5_0 => flags[0],
        Kind::Q6K => flags[1],
        _ => false,
    }) && !arm_reference()
}

/// Opt into the two-row, four-token Q5_0 kernel. The decoder uses this
/// to keep row pairs together when choosing the L1 panel size.
pub fn q5_pair_enabled() -> bool {
    #[cfg(all(target_arch = "aarch64", target_endian = "little"))]
    {
        static FLAG: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        *FLAG.get_or_init(|| std::env::var_os("ML2_ARM_Q5PAIR").is_some_and(|v| v == "1"))
            && crate::arm_isa::capabilities().neon
            && !arm_reference()
    }
    #[cfg(not(all(target_arch = "aarch64", target_endian = "little")))]
    false
}

/// Whether Q8_0 rows run four at a time. The decoder keeps such groups whole
/// when it picks panel and chunk sizes. Grouping never changes a score.
pub fn q8_rows_enabled() -> bool {
    cfg!(all(target_arch = "aarch64", target_endian = "little"))
        && crate::arm_isa::capabilities().dotprod
        && !arm_reference()
}

fn scale_min(s: &[u8], g: usize) -> (u8, u8) {
    if g < 4 {
        (s[g] & 63, s[g + 4] & 63)
    } else {
        (
            (s[g + 4] & 15) | ((s[g - 4] >> 6) << 4),
            (s[g + 4] >> 4) | ((s[g] >> 6) << 4),
        )
    }
}
pub fn decode(kind: Kind, bytes: &[u8], dst: &mut [f32]) -> Result<(), &'static str> {
    let (n, size) = match kind {
        Kind::F32 => (1, 4),
        Kind::F16 => (1, 2),
        Kind::Q4_0 | Kind::IQ4NL => (32, 18),
        Kind::Q4_1 => (32, 20),
        Kind::IQ4XS => (256, 136),
        Kind::Q5_0 => (32, 22),
        Kind::Q8_0 => (32, 34),
        Kind::Q5_1 => (32, 24),
        Kind::Q2K => (256, 84),
        Kind::Q3K => (256, 110),
        Kind::BF16 => (1, 2),
        Kind::Q4K => (256, 144),
        Kind::Q5K => (256, 176),
        Kind::Q6K => (256, 210),
    };
    if dst.is_empty()
        || !dst.len().is_multiple_of(n)
        || (dst.len() / n).checked_mul(size) != Some(bytes.len())
    {
        return Err("invalid quantized row");
    }
    for (b, row) in bytes.chunks_exact(size).zip(dst.chunks_exact_mut(n)) {
        let half = |i: usize| decode_half([b[i], b[i + 1]]);
        match kind {
            Kind::F32 => row[0] = f32::from_le_bytes(b.try_into().unwrap()),
            Kind::F16 => row[0] = half(0),
            Kind::Q5_0 => {
                let hi = u32::from_le_bytes(b[2..6].try_into().unwrap());
                for (i, y) in row.iter_mut().enumerate() {
                    let lo = (b[6 + i % 16] >> (4 * (i / 16))) & 15;
                    *y = half(0) * f32::from((lo | (((hi >> i) & 1) as u8) << 4) as i8 - 16);
                }
            }
            Kind::IQ4NL | Kind::IQ4XS | Kind::Q4_1 => narrow::decode(kind, b, row),
            Kind::Q5_1 | Kind::Q2K | Kind::Q3K | Kind::BF16 => extra::decode(kind, b, row),
            Kind::Q8_0 | Kind::Q4_0 => {
                let d = half(0);
                for (i, y) in row.iter_mut().enumerate() {
                    let q = if kind == Kind::Q8_0 {
                        b[2 + i] as i8
                    } else {
                        ((b[2 + i % 16] >> (4 * (i / 16))) & 15) as i8 - 8
                    };
                    *y = d * f32::from(q);
                }
            }
            Kind::Q4K | Kind::Q5K => {
                let s = &b[4..16];
                let low = &b[size - 128..];
                for (g, group) in row.as_chunks_mut::<32>().0.iter_mut().enumerate() {
                    let (sc, min) = scale_min(s, g);
                    let scale = half(0) * f32::from(sc);
                    let bias = half(2) * f32::from(min);
                    for (j, y) in group.iter_mut().enumerate() {
                        let q = (low[32 * (g / 2) + j] >> (4 * (g % 2))) & 15;
                        let hi = if kind == Kind::Q5K {
                            ((b[16 + j] >> g) & 1) << 4
                        } else {
                            0
                        };
                        *y = scale * f32::from(q | hi) - bias;
                    }
                }
            }
            Kind::Q6K => {
                let d = half(208);
                for (i, y) in row.iter_mut().enumerate() {
                    let lane = i % 32;
                    let g = i / 32 % 4;
                    let tile = i / 128;
                    let low = (b[tile * 64 + lane + 32 * (g % 2)] >> (4 * (g / 2))) & 15;
                    let high = (b[128 + tile * 32 + lane] >> (2 * g)) & 3;
                    *y = d
                        * f32::from(b[192 + i / 16] as i8)
                        * f32::from((high << 4 | low) as i8 - 32);
                }
            }
        }
    }
    if dst.iter().all(|x| x.is_finite()) {
        Ok(())
    } else {
        Err("nonfinite weights")
    }
}
fn checked_rows(
    rows: &[u8],
    stride: usize,
) -> Result<std::slice::ChunksExact<'_, u8>, &'static str> {
    if stride == 0 || rows.is_empty() || !rows.len().is_multiple_of(stride) {
        return Err("invalid projection tile");
    }
    Ok(rows.chunks_exact(stride))
}

impl Packed32 {
    /// Score whole groups of four Q8_0 rows. Returns the rows consumed, the
    /// caller scores the rest one by one.
    #[cfg(all(target_arch = "aarch64", target_endian = "little"))]
    fn q8_rows(
        tokens: &[Self],
        rows: &[u8],
        stride: usize,
        consume: &mut impl FnMut(usize, &[f32]),
    ) -> Result<usize, &'static str> {
        if !q8_rows_enabled() {
            return Ok(0);
        }
        if tokens.iter().any(|t| t.0.len() != stride) {
            return Err("invalid packed row length");
        }
        let i8mm = crate::arm_isa::capabilities().i8mm;
        let groups = rows.chunks_exact(4 * stride);
        let count = groups.len() * 4;
        for (g, group) in groups.enumerate() {
            let w = std::array::from_fn(|r| group[r * stride..][..stride].as_chunks::<34>().0);
            let mut scores = [[0.; 4]; 4];
            if let ([a, b, c, d], true) = (tokens, i8mm) {
                crate::dispatch::record(Kind::Q8_0, "i8mm_smmla", 4, 4, stride);
                let x = [a, b, c, d].map(|t| t.0.as_chunks::<34>().0);
                // SAFETY: NEON and I8MM were detected.
                scores = unsafe { arm::q8::tile(x, w) };
            } else {
                for (t, token) in tokens.iter().enumerate() {
                    crate::dispatch::record(Kind::Q8_0, "dotprod_sdot", 4, 1, stride);
                    // SAFETY: q8_rows_enabled checks NEON and DOTPROD.
                    let column = unsafe { arm::q8::rows(token.0.as_chunks::<34>().0, w) };
                    for (row, value) in scores.iter_mut().zip(column) {
                        row[t] = value;
                    }
                }
            }
            for (r, row) in scores.iter().enumerate() {
                let row = &row[..tokens.len()];
                if !row.iter().all(|v| v.is_finite()) {
                    return Err("nonfinite projection");
                }
                consume(4 * g + r, row);
            }
        }
        Ok(count)
    }

    /// Evaluate one to four tokens against each row in a panel.
    pub fn dot_tile(
        tokens: &[Self],
        kind: Kind,
        rows: &[u8],
        stride: usize,
        mut consume: impl FnMut(usize, &[f32]),
    ) -> Result<(), &'static str> {
        if !(1..=4).contains(&tokens.len()) {
            return Err("invalid projection token tile");
        }
        let chunks = checked_rows(rows, stride)?;
        #[cfg(all(target_arch = "aarch64", target_endian = "little"))]
        let first = if kind == Kind::Q5_0
            && tokens.len() == 4
            && chunks.len() >= 2
            && q5_pair_enabled()
            && arm::q5::standard_fp()
        {
            if tokens.iter().any(|t| t.0.len() / 34 * 22 != stride) {
                return Err("invalid packed row length");
            }
            let xs = std::array::from_fn(|i| tokens[i].0.as_chunks::<34>().0);
            // At least two complete rows fit in the checked tile.
            for (i, pair) in rows.chunks_exact(2 * stride).enumerate() {
                crate::dispatch::record(kind, crate::dispatch::arm_dot(), 2, 4, stride);
                let (a, b) = pair.split_at(stride);
                // SAFETY: q5_pair_enabled checks NEON. All six slices have
                // exactly stride / 22 blocks. The kernel checks DOTPROD.
                let scores =
                    unsafe { arm::q5::pair(xs, [a.as_chunks::<22>().0, b.as_chunks::<22>().0]) };
                for (offset, row) in scores.iter().enumerate() {
                    if !row.iter().all(|v| v.is_finite()) {
                        return Err("nonfinite projection");
                    }
                    consume(i * 2 + offset, row);
                }
            }
            chunks.len() / 2 * 2
        } else if kind == Kind::Q8_0 {
            Self::q8_rows(tokens, rows, stride, &mut consume)?
        } else {
            0
        };
        #[cfg(not(all(target_arch = "aarch64", target_endian = "little")))]
        let first = 0;
        let mut scores = [0.; 4];
        let scores = &mut scores[..tokens.len()];
        for (r, row) in chunks.enumerate().skip(first) {
            Self::dot_tokens(tokens, kind, row, scores)?;
            consume(r, scores);
        }
        Ok(())
    }
}

impl PackedK {
    /// Multiply a weight panel by one to four activations. Process two rows
    /// at a time where available, falling back to dot_tokens for odd tails.
    pub fn dot_tile(
        tokens: &[Self],
        kind: Kind,
        rows: &[u8],
        stride: usize,
        mut consume: impl FnMut(usize, &[f32]),
    ) -> Result<(), &'static str> {
        if !(1..=4).contains(&tokens.len()) {
            return Err("invalid projection token tile");
        }
        if let [token] = tokens
            && kind == Kind::Q4K
            && token.lut_enabled()
        {
            return token.lut_rows(rows, stride, |i, v| consume(i, &[v]));
        }
        let chunks = checked_rows(rows, stride)?;
        #[cfg(all(target_arch = "aarch64", target_endian = "little"))]
        let first = if kind == Kind::Q4K && tokens.len() == 4 && q4_repack_enabled() {
            // Rows left over after groups of four take the per-row path below.
            q4_repack::transient(tokens, rows, stride, &mut consume)?
        } else if ArmTiles::current().gemm
            || (kind == Kind::Q6K && tokens.len() == 4 && four_token_enabled(kind))
        {
            Self::arm_tile(tokens, kind, rows, stride, &mut consume)?
        } else {
            0
        };
        #[cfg(not(all(target_arch = "aarch64", target_endian = "little")))]
        let first = 0;
        let mut scores = [0.; 4];
        let scores = &mut scores[..tokens.len()];
        for (r, row) in chunks.enumerate().skip(first) {
            Self::dot_tokens(tokens, kind, row, scores)?;
            consume(r, scores);
        }
        Ok(())
    }
    /// Apply one activation to consecutive rows in tile order.
    pub fn dot_rows(
        &self,
        kind: Kind,
        rows: &[u8],
        stride: usize,
        mut consume: impl FnMut(usize, f32),
    ) -> Result<(), &'static str> {
        if kind == Kind::Q4K && self.lut_enabled() {
            return self.lut_rows(rows, stride, consume);
        }
        let chunks = checked_rows(rows, stride)?;
        #[cfg(all(target_arch = "aarch64", target_endian = "little"))]
        let first = if ArmTiles::current().decode {
            Self::arm_tile(
                std::slice::from_ref(self),
                kind,
                rows,
                stride,
                &mut |r, v| consume(r, v[0]),
            )?
        } else {
            0
        };
        #[cfg(not(all(target_arch = "aarch64", target_endian = "little")))]
        let first = 0;
        for (i, row) in chunks.enumerate().skip(first) {
            consume(i, self.dot(kind, row)?);
        }
        Ok(())
    }
}
/// Q8_0 activation paired with 32-element GGUF blocks.
pub struct Packed32(Vec<u8>);
impl Packed32 {
    /// The 32-channel formats use the same precision in both paths.
    pub fn new_gemm(x: &[f32]) -> Result<Self, &'static str> {
        Self::new(x)
    }

    pub fn new(x: &[f32]) -> Result<Self, &'static str> {
        let mut b = vec![0; x.len() / 32 * 34];
        crate::q8::pack(x, &mut b)?;
        Ok(Self(b))
    }
    pub fn dot(&self, kind: Kind, w: &[u8]) -> Result<f32, &'static str> {
        let width = match kind {
            Kind::Q4_0 | Kind::IQ4NL => 18,
            Kind::Q4_1 => 20,
            Kind::Q5_1 => 24,
            Kind::F16 | Kind::BF16 => 64,
            Kind::F32 => 128,
            Kind::Q5_0 => 22,
            Kind::Q8_0 => 34,
            _ => return Err("not a 32-channel block"),
        };
        if w.len() != self.0.len() / 34 * width {
            return Err("invalid packed row length");
        }
        if extra::block32_width(kind).is_some() {
            crate::dispatch::record(kind, "scalar", 1, 1, w.len());
            return extra::block32(&self.0, kind, w);
        }
        if matches!(kind, Kind::IQ4NL | Kind::Q4_1) {
            crate::dispatch::record(kind, narrow::path(), 1, 1, w.len());
            return narrow::small(&self.0, kind, w, width);
        }
        #[cfg(target_arch = "x86_64")]
        if x86::enabled() {
            crate::dispatch::record(kind, "avx2_fma", 1, 1, w.len());
            // SAFETY: AVX2 and FMA detected, packed length checked above.
            let score = unsafe {
                if kind == Kind::Q4_0 {
                    x86::dot::<18>(&self.0, w)
                } else if kind == Kind::Q5_0 {
                    x86::dot::<22>(&self.0, w)
                } else {
                    x86::dot::<34>(&self.0, w)
                }
            };
            return score
                .is_finite()
                .then_some(score)
                .ok_or("nonfinite projection");
        }
        #[cfg(all(target_arch = "aarch64", target_endian = "little"))]
        if crate::arm_isa::capabilities().neon {
            crate::dispatch::record(kind, crate::dispatch::arm_dot(), 1, 1, w.len());
            // SAFETY: extension checked here and row width verified above.
            let score = unsafe {
                if kind == Kind::Q4_0 {
                    arm::dot::<18>(&self.0, w)
                } else if kind == Kind::Q5_0 {
                    arm::dot::<22>(&self.0, w)
                } else {
                    arm::dot::<34>(&self.0, w)
                }
            };
            return score
                .is_finite()
                .then_some(score)
                .ok_or("nonfinite projection");
        }
        crate::dispatch::record(kind, "scalar", 1, 1, w.len());
        self.scalar(kind, w, width)
    }

    /// Consume each score in order. Indices start at zero within this tile.
    /// Incomplete groups and CPUs without all extensions use single-row dot.
    pub fn dot_rows(
        &self,
        kind: Kind,
        rows: &[u8],
        stride: usize,
        mut consume: impl FnMut(usize, f32),
    ) -> Result<(), &'static str> {
        let chunks = checked_rows(rows, stride)?.enumerate();
        #[cfg(all(target_arch = "aarch64", target_endian = "little"))]
        let first = if kind == Kind::Q8_0 {
            let token = std::slice::from_ref(self);
            Self::q8_rows(token, rows, stride, &mut |r, v| consume(r, v[0]))?
        } else {
            0
        };
        #[cfg(not(all(target_arch = "aarch64", target_endian = "little")))]
        let first = 0;
        let rows = chunks.skip(first);
        #[cfg(target_arch = "x86_64")]
        let rows = {
            let mut rows = rows;
            if kind == Kind::Q5_0 && x86::enabled() && is_x86_feature_detected!("f16c") {
                if stride != self.0.len() / 34 * 22 {
                    return Err("invalid packed row length");
                }
                while rows.len() >= 4 {
                    crate::dispatch::record(kind, "avx2_fma_f16c", 4, 1, stride);
                    let first = rows.next().unwrap();
                    let group = [
                        first.1,
                        rows.next().unwrap().1,
                        rows.next().unwrap().1,
                        rows.next().unwrap().1,
                    ];
                    // SAFETY: runtime features and all four equal strides checked.
                    let scores = unsafe { x86::q5_rows(&self.0, group) };
                    for (offset, score) in scores.into_iter().enumerate() {
                        if !score.is_finite() {
                            return Err("nonfinite projection");
                        }
                        consume(first.0 + offset, score);
                    }
                }
            }
            rows
        };
        for (i, row) in rows {
            consume(i, self.dot(kind, row)?);
        }
        Ok(())
    }

    /// `dot` for every token in turn, matching the K-quant interface.
    pub fn dot_tokens(
        tokens: &[Self],
        kind: Kind,
        w: &[u8],
        out: &mut [f32],
    ) -> Result<(), &'static str> {
        if tokens.len() != out.len() {
            return Err("token count mismatch");
        }
        #[cfg(all(target_arch = "aarch64", target_endian = "little"))]
        if kind == Kind::Q5_0
            && tokens.len() == 4
            && four_token_enabled(kind)
            && crate::arm_isa::capabilities().neon
        {
            if tokens.iter().any(|t| w.len() != t.0.len() / 34 * 22) {
                return Err("invalid packed row length");
            }
            let x = std::array::from_fn(|i| tokens[i].0.as_chunks::<34>().0);
            crate::dispatch::record(kind, crate::dispatch::arm_dot(), 1, 4, w.len());
            // SAFETY: NEON, all four activation lengths and the row were checked.
            let scores = unsafe { arm::q5_four(x, w.as_chunks::<22>().0) };
            if !scores.iter().all(|v| v.is_finite()) {
                return Err("nonfinite projection");
            }
            out.copy_from_slice(&scores);
            return Ok(());
        }
        #[cfg(target_arch = "x86_64")]
        if kind == Kind::Q5_0
            && tokens.len() == 4
            && x86::enabled()
            && is_x86_feature_detected!("f16c")
        {
            if tokens.iter().any(|t| w.len() != t.0.len() / 34 * 22) {
                return Err("invalid packed row length");
            }
            let xs = std::array::from_fn(|i| tokens[i].0.as_slice());
            crate::dispatch::record(kind, "avx2_fma_f16c", 1, 4, w.len());
            // SAFETY: all target features and token widths checked above.
            let scores = unsafe { x86::dot_f16::<22, 4>(xs, w) };
            if !scores.iter().all(|v| v.is_finite()) {
                return Err("nonfinite projection");
            }
            out.copy_from_slice(&scores);
            return Ok(());
        }
        for (token, value) in tokens.iter().zip(out) {
            *value = token.dot(kind, w)?;
        }
        Ok(())
    }

    fn scalar(&self, kind: Kind, w: &[u8], width: usize) -> Result<f32, &'static str> {
        let blocks = self.0.as_chunks::<34>().0.iter().zip(w.chunks_exact(width));
        if matches!(kind, Kind::Q8_0 | Kind::Q4_0) {
            // One exact i32 sum and one FMA per block, as in every kernel of
            // these two formats.
            let mut sum = 0f32;
            for (x, b) in blocks {
                let d = decode_half([x[0], x[1]]) * decode_half([b[0], b[1]]);
                let value = |i: usize| {
                    if kind == Kind::Q8_0 {
                        b[2 + i] as i8
                    } else {
                        ((b[2 + i % 16] >> (4 * (i / 16))) & 15) as i8 - 8
                    }
                };
                let total: i32 = x[2..]
                    .iter()
                    .enumerate()
                    .map(|(i, &x)| i32::from(x as i8) * i32::from(value(i)))
                    .sum();
                sum = d.mul_add(total as f32, sum);
            }
            return sum.is_finite().then_some(sum).ok_or("nonfinite projection");
        }
        let mut sum = [0f32; 8];
        for (x, b) in blocks {
            let d = decode_half([x[0], x[1]]) * decode_half([b[0], b[1]]);
            let hi = u32::from_le_bytes(b[2..6].try_into().unwrap());
            for (g, lane) in sum.iter_mut().enumerate() {
                let mut partial = 0;
                for i in 4 * g..4 * g + 4 {
                    let low = (b[width - 16 + i % 16] >> (4 * (i / 16))) & 15;
                    let q = (low | (((hi >> i) & 1) as u8) << 4) as i8 - 16;
                    partial += i32::from(q) * i32::from(x[2 + i] as i8);
                }
                *lane = d.mul_add(partial as f32, *lane);
            }
        }
        let [a, b, c, d, e, f, g, h] = sum;
        let score = ((a + e) + (c + g)) + ((b + f) + (d + h));
        if score.is_finite() {
            Ok(score)
        } else {
            Err("nonfinite projection")
        }
    }
}
pub fn encode_half(v: f32) -> Result<u16, &'static str> {
    Ok(crate::q8::half(v.abs())? | if v.is_sign_negative() { 0x8000 } else { 0 })
}
/// `encode_half` of a whole row, to the same bits. On error `out` holds
/// unspecified values.
pub fn encode_halves(src: &[f32], out: &mut [u16]) -> Result<(), &'static str> {
    if src.len() != out.len() {
        return Err("half row length mismatch");
    }
    #[cfg(all(target_arch = "aarch64", target_endian = "little"))]
    let (src, out) = {
        let (wide, tail) = src.as_chunks::<8>();
        let (halves, rest) = out.as_chunks_mut::<8>();
        arm::encode_halves(wide, halves)?;
        (tail, rest)
    };
    for (x, y) in src.iter().zip(out) {
        *y = encode_half(*x)?;
    }
    Ok(())
}
#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn half_rows_match_single_values() {
        // Every half, its neighbours in f32 and the midpoints between halves.
        let mut x = Vec::new();
        for bits in 0..0x7bffu16 {
            let (a, b) = (
                decode_half(bits.to_le_bytes()),
                decode_half((bits + 1).to_le_bytes()),
            );
            let mid = (a + b) / 2.;
            x.extend([a, -a, mid, -mid, mid.next_up(), -mid.next_down()]);
        }
        x.extend([f32::MIN_POSITIVE, -f32::MIN_POSITIVE, 1e-40, 65519.]);
        let mut out = vec![0; x.len()];
        encode_halves(&x, &mut out).unwrap();
        for (x, y) in x.iter().zip(&out) {
            assert_eq!(*y, encode_half(*x).unwrap(), "{x:e}");
        }
        for bad in [65520., f32::INFINITY, f32::NEG_INFINITY, f32::NAN, f32::MAX] {
            for at in [0, 7, 12] {
                let mut x = [1.; 13];
                x[at] = bad;
                assert!(encode_halves(&x, &mut [0; 13]).is_err());
            }
        }
        assert!(encode_halves(&[1.; 3], &mut [0; 2]).is_err());
    }

    #[test]
    fn odd_panels_and_head_dispatch_respect_isa_ceiling() {
        use crate::{arm_isa, dispatch};
        let k: [PackedK; 4] = std::array::from_fn(|_| PackedK::new(&[1.; 256]).unwrap());
        let small: [Packed32; 4] = std::array::from_fn(|_| Packed32::new(&[1.; 32]).unwrap());
        let (_, profile) = dispatch::profile(|| {
            for (kind, width) in [(Kind::Q4K, 144), (Kind::Q6K, 210)] {
                PackedK::dot_tile(&k, kind, &vec![0; 3 * width], width, |_, _| {}).unwrap();
            }
            Packed32::dot_tile(&small, Kind::Q5_0, &[0; 3 * 22], 22, |_, _| {}).unwrap();
            dispatch::with_head(|| {
                small[0]
                    .dot_rows(Kind::Q8_0, &[0; 3 * 34], 34, |_, _| {})
                    .unwrap();
            });
        });
        let allowed = arm_isa::capabilities();
        let mut work = [0; 4];
        for entry in profile.entries() {
            if entry.path.starts_with("i8mm") {
                assert!(allowed.i8mm);
            } else if entry.path.starts_with("dotprod") {
                assert!(allowed.dotprod);
            } else if entry.path.starts_with("neon") {
                assert!(allowed.neon);
            }
            let index = match (entry.format, entry.operation) {
                ("Q4_K", "projection") => 0,
                ("Q6_K", "projection") => 1,
                ("Q5_0", "projection") => 2,
                ("Q8_0", "head") => 3,
                _ => panic!("unexpected dispatch {entry:?}"),
            };
            work[index] += entry.calls * entry.rows * entry.tokens;
        }
        assert_eq!(work, [12, 12, 12, 3]);
    }

    #[test]
    fn packed_projection_matches_scalar_lanes() {
        for (kind, width) in [(Kind::Q4_0, 18), (Kind::Q5_0, 22), (Kind::Q8_0, 34)] {
            for blocks in [1, 3, 18, 48] {
                let x: Vec<_> = (0..blocks * 32)
                    .map(|i| ((i * 71 % 293) as f32 - 147.) / 37.)
                    .collect();
                let x = Packed32::new(&x).unwrap();
                for seed in 0..32 {
                    let mut w: Vec<_> = (0..blocks * width)
                        .map(|i| (i * 53 + seed * 19) as u8)
                        .collect();
                    for (i, b) in w.chunks_exact_mut(width).enumerate() {
                        let scale = if i % 2 == 0 { 0x2137u16 } else { 0x9dc5u16 };
                        b[..2].copy_from_slice(&scale.to_le_bytes());
                        if kind == Kind::Q5_0 {
                            b[2..6].copy_from_slice(&(1u32 << seed).to_le_bytes());
                        }
                    }
                    assert_eq!(
                        x.dot(kind, &w).unwrap().to_bits(),
                        x.scalar(kind, &w, width).unwrap().to_bits()
                    );
                    w[..2].copy_from_slice(&0x7c00u16.to_le_bytes());
                    assert!(x.dot(kind, &w).is_err());
                }
            }
        }
    }
    #[cfg(all(target_arch = "aarch64", target_endian = "little"))]
    #[test]
    fn q5_pair_matches_scalar_bits_and_handles_tails() {
        if !crate::arm_isa::capabilities().neon || !arm::q5::standard_fp() {
            return;
        }
        for blocks in [1, 3, 18, 48] {
            let mut state = 0x971e7c6fu32;
            let mut next = || {
                state = state.wrapping_mul(1664525).wrapping_add(1013904223);
                (state >> 24) as u8
            };
            let tokens: [Packed32; 4] = std::array::from_fn(|i| {
                let data: Vec<_> = (0..blocks * 32)
                    .map(|_| (next() as f32 - 128.) * (i + 1) as f32 / 113.)
                    .collect();
                Packed32::new(&data).unwrap()
            });
            let mut rows = vec![[0u8; 22]; 5 * blocks];
            let scales = [0x3555u16, 0xb7af, 0x8001, 0x0000, 0x03ff, 0x0400, 0xa289];
            for (i, w) in rows.iter_mut().enumerate() {
                w[..2].copy_from_slice(&scales[i % scales.len()].to_le_bytes());
                w[2..].fill_with(&mut next);
            }
            let stride = blocks * 22;
            let expected: Vec<_> = rows
                .chunks_exact(blocks)
                .map(|row| {
                    tokens.each_ref().map(|x| {
                        x.scalar(Kind::Q5_0, row.as_flattened(), 22)
                            .unwrap()
                            .to_bits()
                    })
                })
                .collect();
            let xs = tokens.each_ref().map(|x| x.0.as_chunks::<34>().0);
            // SAFETY: caller FPCR and NEON checked, all block counts match.
            let pair = unsafe { arm::q5::pair(xs, [&rows[..blocks], &rows[blocks..2 * blocks]]) };
            assert_eq!(pair.map(|row| row.map(f32::to_bits)), expected[..2]);
            for n in 1..=4 {
                let mut count = 0;
                Packed32::dot_tile(
                    &tokens[..n],
                    Kind::Q5_0,
                    rows.as_flattened(),
                    stride,
                    |idx, scores| {
                        assert_eq!(idx, count);
                        assert_eq!(scores.len(), n);
                        for (i, value) in scores.iter().enumerate() {
                            assert_eq!(value.to_bits(), expected[idx][i]);
                        }
                        count += 1;
                    },
                )
                .unwrap();
                assert_eq!(count, 5);
            }
            assert!(
                Packed32::dot_tile(
                    &tokens,
                    Kind::Q5_0,
                    &rows.as_flattened()[..stride * 2],
                    stride * 2,
                    |_, _| panic!()
                )
                .is_err()
            );
            rows[blocks][..2].copy_from_slice(&0x7c00u16.to_le_bytes());
            assert!(
                Packed32::dot_tile(
                    &tokens,
                    Kind::Q5_0,
                    rows.as_flattened(),
                    stride,
                    |idx, _| assert_eq!(idx, 0)
                )
                .is_err()
            );
        }
    }

    #[cfg(all(target_arch = "aarch64", target_endian = "little"))]
    #[test]
    fn q5_four_unpacks_every_high_bit_once() {
        if !crate::arm_isa::capabilities().neon {
            return;
        }
        let tokens: [Packed32; 4] = std::array::from_fn(|i| {
            let data: Vec<_> = (0..32 * 32)
                .map(|j| ((j * 31 + i * 47) % 255) as f32 - 127.)
                .collect();
            Packed32::new(&data).unwrap()
        });
        let mut row = [[0u8; 22]; 32];
        for (i, b) in row.iter_mut().enumerate() {
            b[..2].copy_from_slice(&[0x51, if i % 2 == 0 { 0x39 } else { 0xbb }]);
            b[2..6].copy_from_slice(&(1u32 << i).to_le_bytes());
            b[6..].fill(i as u8 * 7);
        }
        let xs = tokens.each_ref().map(|t| t.0.as_chunks::<34>().0);
        // SAFETY: NEON was detected and every activation has 32 blocks.
        let actual = unsafe { arm::q5_four(xs, &row) };
        for (value, token) in actual.iter().zip(&tokens) {
            assert_eq!(
                value.to_bits(),
                token
                    .scalar(Kind::Q5_0, row.as_flattened(), 22)
                    .unwrap()
                    .to_bits()
            );
        }
        row[7][..2].copy_from_slice(&0x7c00u16.to_le_bytes());
        assert!(
            Packed32::dot_tokens(&tokens, Kind::Q5_0, row.as_flattened(), &mut [0.; 4]).is_err()
        );
    }

    #[test]
    fn q5_shared_unpack_matches_each_scalar_including_subnormals() {
        let mut tokens: Vec<_> = (1..=4)
            .map(|t| {
                let x: Vec<_> = (0..256)
                    .map(|i| ((i * 13 + t * 17) % 127) as f32 - 63.)
                    .collect();
                Packed32::new(&x).unwrap()
            })
            .collect();
        let mut w: Vec<u8> = (0..22 * 8).map(|i| (i * 151) as u8).collect();
        for (b, scale) in w
            .as_chunks_mut::<22>()
            .0
            .iter_mut()
            .zip([1u16, 0x8001, 0x03ff, 0xa13c, 0, 0x8000, 0x3400, 0x9854])
        {
            b[..2].copy_from_slice(&scale.to_le_bytes());
        }
        let mut out = [0.; 4];
        Packed32::dot_tokens(&tokens, Kind::Q5_0, &w, &mut out).unwrap();
        for (token, score) in tokens.iter().zip(out) {
            assert_eq!(
                score.to_bits(),
                token.scalar(Kind::Q5_0, &w, 22).unwrap().to_bits()
            );
        }
        tokens[3] = Packed32::new(&[1.; 32]).unwrap();
        assert!(Packed32::dot_tokens(&tokens, Kind::Q5_0, &w, &mut out).is_err());
    }

    #[test]
    fn q5_row_groups_match_scalar_for_every_tail_and_scale_sign() {
        for n in [1, 3, 18, 48] {
            let input: Vec<_> = (0..n * 32)
                .map(|i| ((i * 71 % 293) as f32 - 147.) / 37.)
                .collect();
            let x = Packed32::new(&input).unwrap();
            let stride = 22 * n;
            let mut storage: Vec<_> = (0..11 * stride + 1)
                .map(|i| (i as u32).wrapping_mul(2654435761).to_le_bytes()[3])
                .collect();
            let rows = &mut storage[1..];
            for (i, b) in rows.as_chunks_mut::<22>().0.iter_mut().enumerate() {
                let scale = [0x03ffu16, 0x98cb, 0x7bff, 0, 0x8001, 0x3c00][i % 6];
                b[..2].copy_from_slice(&scale.to_le_bytes());
            }
            for count in 1..=11 {
                let mut indices = Vec::new();
                x.dot_rows(Kind::Q5_0, &rows[..stride * count], stride, |i, v| {
                    indices.push(i);
                    let expected = x
                        .scalar(Kind::Q5_0, &rows[i * stride..][..stride], 22)
                        .unwrap();
                    assert_eq!(v.to_bits(), expected.to_bits());
                })
                .unwrap();
                assert!(indices.into_iter().eq(0..count));
            }
            for (bytes, width) in [
                (&rows[..], 0),
                (&rows[1..], stride),
                (&rows[..], stride / 2),
            ] {
                assert!(
                    x.dot_rows(Kind::Q5_0, bytes, width, |_, _| panic!())
                        .is_err()
                );
            }
            rows[3 * stride..][..2].copy_from_slice(&0x7c00u16.to_le_bytes());
            let mut calls = 0;
            assert!(
                x.dot_rows(Kind::Q5_0, rows, stride, |_, _| calls += 1)
                    .is_err()
            );
            assert_eq!(calls, 3);
        }
    }

    #[test]
    fn q8_groups_match_scalar_bits_and_handle_tails() {
        for blocks in [1, 3, 32] {
            let mut state = 0x51f0a3c9u32;
            let mut next = || {
                state = state.wrapping_mul(1664525).wrapping_add(1013904223);
                (state >> 24) as u8
            };
            let tokens: [Packed32; 4] = std::array::from_fn(|i| {
                let data: Vec<_> = (0..blocks * 32)
                    .map(|_| (next() as f32 - 128.) * (i + 1) as f32 / 113.)
                    .collect();
                Packed32::new(&data).unwrap()
            });
            let stride = blocks * 34;
            let mut rows = vec![0u8; 11 * stride];
            rows.fill_with(&mut next);
            let scales = [0x3555u16, 0xb7af, 0x8001, 0x0000, 0x03ff, 0x0400, 0xa289];
            for (i, b) in rows.as_chunks_mut::<34>().0.iter_mut().enumerate() {
                b[..2].copy_from_slice(&scales[i % scales.len()].to_le_bytes());
                if i % 5 == 0 {
                    b[2..].fill(0x80);
                }
            }
            let expected: Vec<_> = rows
                .chunks_exact(stride)
                .map(|w| {
                    tokens
                        .each_ref()
                        .map(|x| x.scalar(Kind::Q8_0, w, 34).unwrap().to_bits())
                })
                .collect();
            for count in [1, 3, 4, 5, 8, 11] {
                let part = &rows[..count * stride];
                for n in 1..=4 {
                    let mut seen = 0;
                    Packed32::dot_tile(&tokens[..n], Kind::Q8_0, part, stride, |r, scores| {
                        assert_eq!((r, scores.len()), (seen, n));
                        for (value, want) in scores.iter().zip(expected[r]) {
                            assert_eq!(value.to_bits(), want);
                        }
                        seen += 1;
                    })
                    .unwrap();
                    assert_eq!(seen, count);
                }
                let mut seen = 0;
                tokens[1]
                    .dot_rows(Kind::Q8_0, part, stride, |r, value| {
                        assert_eq!((r, value.to_bits()), (seen, expected[r][1]));
                        seen += 1;
                    })
                    .unwrap();
                assert_eq!(seen, count);
            }
            #[cfg(all(target_arch = "aarch64", target_endian = "little"))]
            {
                let isa = crate::arm_isa::capabilities();
                let x = tokens.each_ref().map(|t| t.0.as_chunks::<34>().0);
                let w = std::array::from_fn(|r| rows[r * stride..][..stride].as_chunks::<34>().0);
                if isa.i8mm {
                    // SAFETY: I8MM was detected.
                    let got = unsafe { arm::q8::tile(x, w) };
                    assert_eq!(got.map(|r| r.map(f32::to_bits)), expected[..4]);
                }
                if isa.dotprod {
                    // SAFETY: DOTPROD was detected.
                    let got = unsafe { arm::q8::rows(x[2], w) };
                    for (value, want) in got.iter().zip(&expected) {
                        assert_eq!(value.to_bits(), want[2]);
                    }
                }
            }
            // An infinite scale fails inside a group and in the tail.
            for at in [2, 10] {
                let mut bad = rows.clone();
                bad[at * stride..][..2].copy_from_slice(&0x7c00u16.to_le_bytes());
                let run = Packed32::dot_tile(&tokens, Kind::Q8_0, &bad, stride, |r, _| {
                    assert!(r < at);
                });
                assert!(run.is_err());
                let run = tokens[0].dot_rows(Kind::Q8_0, &bad, stride, |r, _| assert!(r < at));
                assert!(run.is_err());
            }
        }
    }

    #[test]
    fn packed_signed_rows() {
        let x: [f32; 32] = std::array::from_fn(|i| if i % 2 == 0 { 127. } else { -127. });
        let packed = Packed32::new(&x).unwrap();
        for (kind, n) in [(Kind::Q4_0, 18), (Kind::Q5_0, 22), (Kind::Q8_0, 34)] {
            let mut b: Vec<u8> = (0..n).map(|i| (i * 47) as u8).collect();
            b[..2].copy_from_slice(&[0, 60]);
            let mut row = [0.; 32];
            decode(kind, &b, &mut row).unwrap();
            let expected = x.iter().zip(row).map(|(a, b)| a * b).sum::<f32>();
            assert_eq!(packed.dot(kind, &b).unwrap(), expected);
            assert!(packed.dot(kind, &b[1..]).is_err());
        }
    }
    #[test]
    fn high_bits_and_signed_scales() {
        let mut y = [0.; 256];
        for kind in [Kind::Q4K, Kind::Q5K] {
            let mut b = vec![0; if kind == Kind::Q4K { 144 } else { 176 }];
            b[1] = 60;
            b[3] = 60;
            b[4] = 128;
            b[8] = 64;
            b[12] = 0x21;
            let at = b.len() - 64;
            b[at] = 3;
            if kind == Kind::Q5K {
                b[16] = 16;
            }
            decode(kind, &b, &mut y).unwrap();
            assert_eq!(y[128], 33. * if kind == Kind::Q4K { 3. } else { 19. } - 18.);
            assert!(decode(kind, &b[1..], &mut y).is_err());
        }
        let mut q = [0; 210];
        q[209] = 60;
        q[192] = 255;
        q[128] = 3;
        decode(Kind::Q6K, &q, &mut y).unwrap();
        assert_eq!(y[0], -16.);
        let mut b = [0; 34];
        b[1] = 60;
        b[2] = 128;
        decode(Kind::Q8_0, &b, &mut y[..32]).unwrap();
        assert_eq!(y[0], -128.);
    }
}
