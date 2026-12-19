//! Blockwise K-quants. Reuse one packed activation across every row.
mod lut;

/// CPU-only comparison against the Android baseline NEON ggml build.
/// The opt-in applies to all K rows in the process, including token tails.
#[inline]
pub fn arm_reference() -> bool {
    #[cfg(target_arch = "aarch64")]
    {
        static ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        *ENABLED.get_or_init(|| std::env::var_os("ML2_ARM_REFERENCE").is_some_and(|s| s == "1"))
    }
    #[cfg(not(target_arch = "aarch64"))]
    false
}

// The baseline Android NEON kernel applies the Q4_K minimum *before*
// the dot per superblock. Q5_K subtracts a rounded bias in the block
// FMA and only then adds that block to the running sum.
#[inline(always)]
pub(super) fn reference_affine(q4: bool, acc: f32, d: f32, m: f32, total: i32, min: i32) -> f32 {
    if q4 {
        d.mul_add(total as f32, (-m).mul_add(min as f32, acc))
    } else {
        acc + d.mul_add(total as f32, -m * (min as f32))
    }
}
use crate::{cpu::decode_half, gguf::Kind};
#[repr(C)]
pub(super) struct Block {
    pub(super) values: [i8; 256],
    pub(super) scale: f32,
    pub(super) sums: [i32; 8],
    // Sums of 16 adjacent values, for the Q6_K centering of many tokens.
    #[cfg_attr(
        not(any(
            target_arch = "x86_64",
            all(target_arch = "aarch64", target_endian = "little")
        )),
        allow(dead_code)
    )]
    pub(super) halves: [i16; 16],
}
// Align only the start of each activation row. Aligning Block itself
// would increase its stride from 324 to 384 bytes. Subsequent blocks
// remain densely packed, so SIMD kernels still use unaligned loads.
#[repr(C, align(64))]
#[derive(Clone, Copy)]
struct CacheLine([u8; 64]);

const _: () = {
    assert!(size_of::<Block>() == 324);
    assert!(align_of::<CacheLine>().is_multiple_of(align_of::<Block>()));
    assert!(size_of::<CacheLine>() == 64);
};

pub struct PackedK {
    lines: Box<[CacheLine]>,
    count: usize,
    gemm: bool,
}

#[cfg(any(ml2_cpp_q4, ml2_cpp_q6))]
const _: () = {
    assert!(size_of::<Block>() == 324);
    assert!(std::mem::offset_of!(Block, values) == 0);
    assert!(std::mem::offset_of!(Block, scale) == 256);
    assert!(std::mem::offset_of!(Block, sums) == 260);
    assert!(std::mem::offset_of!(Block, halves) == 292);
};

#[cfg(any(ml2_cpp_q4, ml2_cpp_q6))]
unsafe extern "C" {
    #[cfg(ml2_cpp_q4)]
    fn ml2_q4_prefill(weights: *const u8, tokens: *const *const u8, count: usize, out: *mut f32);
    #[cfg(ml2_cpp_q6)]
    fn ml2_q6_dot(weights: *const u8, activation: *const u8, count: usize) -> f32;
}
impl PackedK {
    /// Heap bytes for this activation, including the final partial cache line.
    pub fn storage_bytes(&self) -> usize {
        size_of_val(&*self.lines)
    }

    pub(super) fn is_gemm(&self) -> bool {
        self.gemm
    }

    pub(super) fn blocks(&self) -> &[Block] {
        // SAFETY: the constructor allocates enough aligned, initialized
        // lines for count blocks. Block has only numeric fields, no padding
        // or invalid bit patterns. No mutable access escapes construction.
        unsafe { std::slice::from_raw_parts(self.lines.as_ptr().cast(), self.count) }
    }

    fn input_blocks(x: &[f32]) -> Result<&[[f32; 256]], &'static str> {
        let (chunks, tail) = x.as_chunks::<256>();
        if chunks.is_empty() || !tail.is_empty() || !x.iter().all(|v| v.is_finite()) {
            return Err("invalid Q8_K input");
        }
        Ok(chunks)
    }

    // Keep the exact same signed peak, tie policy and scale rounding on both
    // paths. Computing -peak / 127 directly can give a different last bit.
    #[inline]
    fn quantize_block(chunk: &[f32; 256]) -> Result<([i8; 256], f32), &'static str> {
        let peak = chunk
            .iter()
            .copied()
            .fold(0f32, |a, b| if b.abs() > a.abs() { b } else { a });
        let inv = if peak == 0. { 0. } else { -127. / peak };
        if !inv.is_finite() {
            return Err("invalid Q8_K scale");
        }
        let values = chunk.map(|v| (v * inv).round_ties_even() as i8);
        let scale = if inv == 0. { 0. } else { inv.recip() };
        Ok((values, scale))
    }

    pub fn new(x: &[f32]) -> Result<Self, &'static str> {
        #[cfg(all(target_arch = "aarch64", target_endian = "little"))]
        if crate::arm_isa::capabilities().neon {
            let (chunks, tail) = x.as_chunks::<256>();
            if chunks.is_empty() || !tail.is_empty() {
                return Err("invalid Q8_K input");
            }
            return Self::fill(chunks, |block, chunk| {
                // SAFETY: NEON was detected.
                if unsafe { super::arm::pack::quantize(chunk, block) } {
                    Ok(())
                } else {
                    Err("invalid Q8_K input")
                }
            });
        }
        Self::portable(x)
    }

    fn portable(x: &[f32]) -> Result<Self, &'static str> {
        Self::fill(Self::input_blocks(x)?, |block, chunk| {
            let (values, scale) = Self::quantize_block(chunk)?;
            // At most 16 * 127 in magnitude.
            let halves: [i16; 16] = std::array::from_fn(|g| {
                values[16 * g..][..16].iter().copied().map(i16::from).sum()
            });
            let sums =
                std::array::from_fn(|g| i32::from(halves[2 * g]) + i32::from(halves[2 * g + 1]));
            *block = Block {
                values,
                scale,
                sums,
                halves,
            };
            Ok(())
        })
    }

    fn fill(
        chunks: &[[f32; 256]],
        mut quantize: impl FnMut(&mut Block, &[f32; 256]) -> Result<(), &'static str>,
    ) -> Result<Self, &'static str> {
        let count = chunks.len();
        // Each 256-float source block is larger than its packed form.
        let nlines = (count * size_of::<Block>()).div_ceil(size_of::<CacheLine>());
        let mut lines = vec![CacheLine([0; 64]); nlines].into_boxed_slice();
        // SAFETY: the exclusive borrow spans only full blocks inside this
        // aligned allocation. Zeros are valid for every Block field and a
        // Block assignment preserves the initialization of all line bytes.
        let blocks =
            unsafe { std::slice::from_raw_parts_mut::<Block>(lines.as_mut_ptr().cast(), count) };
        for (block, chunk) in blocks.iter_mut().zip(chunks) {
            quantize(block, chunk)?;
        }
        Ok(Self {
            lines,
            count,
            gemm: false,
        })
    }
    /// Match the 8x8 Q4_K GEMM used by the x86 repacker for complete
    /// groups of four prompts. For Q6_K, use the tiled batch reduction
    /// for every prompt at batch sizes of eight or more. Q8_K still
    /// rounds ties to even. The sign
    /// chosen for tied peaks cancels between integer products and scale.
    pub fn new_gemm(x: &[f32]) -> Result<Self, &'static str> {
        let mut packed = Self::new(x)?;
        packed.gemm = true;
        Ok(packed)
    }
    #[cfg(all(target_arch = "aarch64", target_endian = "little"))]
    pub(super) fn arm_tile(
        tokens: &[Self],
        kind: Kind,
        rows: &[u8],
        stride: usize,
        consume: &mut impl FnMut(usize, &[f32]),
    ) -> Result<usize, &'static str> {
        use super::arm::tile;
        let block = match kind {
            Kind::Q4K => 144,
            Kind::Q6K => 210,
            _ => return Ok(0),
        };
        if tokens.iter().any(|v| v.count * block != stride) {
            return Err("K width mismatch");
        }
        if (arm_reference() && kind == Kind::Q4K)
            || rows.len() / stride < 2
            || tokens.iter().any(|v| v.gemm)
            || !crate::arm_isa::capabilities().neon
        {
            return Ok(0);
        }
        let dot = crate::arm_isa::capabilities().dotprod;
        let i8mm = crate::arm_isa::capabilities().i8mm;
        let mut first = 0;
        let pair_len = stride.checked_mul(2).ok_or("row pair overflow")?;
        for panel in rows.chunks_exact(pair_len) {
            let (a, b) = panel.split_at(stride);
            // SAFETY: CPU capability checks guard each target-feature call.
            // The count checks guarantee equal block lengths across each pair.
            let mut emit = |scores: &[f32]| -> Result<(), &'static str> {
                if !scores.iter().all(|v| v.is_finite()) {
                    return Err("nonfinite K dot");
                }
                consume(first, scores);
                first += 1;
                Ok(())
            };
            unsafe {
                match (kind, tokens) {
                    (Kind::Q4K, [x]) if dot => {
                        crate::dispatch::record(kind, "dotprod_sdot", 2, 1, stride);
                        for v in tile::q4_decode([a.as_chunks().0, b.as_chunks().0], x.blocks()) {
                            emit(&[v])?;
                        }
                    }
                    (Kind::Q4K, [p, q, r, s]) if i8mm => {
                        crate::dispatch::record(kind, "i8mm_smmla", 2, 4, stride);
                        for v in tile::q4_gemm(
                            [a.as_chunks().0, b.as_chunks().0],
                            [p, q, r, s].map(Self::blocks),
                        ) {
                            emit(&v)?;
                        }
                    }
                    (Kind::Q6K, [p, q, r, s]) if i8mm && super::four_token_enabled(kind) => {
                        crate::dispatch::record(kind, "i8mm_smmla", 2, 4, stride);
                        let rows = [a.as_chunks().0, b.as_chunks().0];
                        for v in tile::q6_gemm(rows, [p, q, r, s].map(Self::blocks)) {
                            emit(&v)?;
                        }
                    }
                    (Kind::Q6K, [x]) => {
                        crate::dispatch::record(kind, crate::dispatch::arm_dot(), 2, 1, stride);
                        let w = [a.as_chunks().0, b.as_chunks().0];
                        let v = if dot {
                            tile::q6_dot(w, [x.blocks()])
                        } else {
                            tile::q6_neon(w, x.blocks())
                        };
                        for v in v {
                            emit(&v)?;
                        }
                    }
                    (Kind::Q6K, [x, y]) if dot => {
                        crate::dispatch::record(kind, "dotprod_sdot", 2, 2, stride);
                        for v in tile::q6_dot(
                            [a.as_chunks().0, b.as_chunks().0],
                            [x.blocks(), y.blocks()],
                        ) {
                            emit(&v)?;
                        }
                    }
                    _ => break,
                }
            }
        }
        Ok(first)
    }
    pub fn dot(&self, kind: Kind, row: &[u8]) -> Result<f32, &'static str> {
        self.dot_inner(kind, row, true)
    }
    /// `dot` of one weight row with every token, to the same bits. On ARM64
    /// with DOTPROD, Q4_K and Q6_K unpack each weight block once for up to four
    /// tokens. AVX2/FMA shares Q4_K unpacking across groups of four.
    pub fn dot_tokens(
        tokens: &[Self],
        kind: Kind,
        row: &[u8],
        out: &mut [f32],
    ) -> Result<(), &'static str> {
        if tokens.len() != out.len() {
            return Err("K token count mismatch");
        }
        #[cfg(target_arch = "x86_64")]
        if kind == Kind::Q4K
            && tokens.len() >= 4
            && super::x86::enabled()
            && tokens.iter().all(|t| t.gemm == tokens[0].gemm)
        {
            if tokens.iter().any(|t| row.len() != t.count * 144) {
                return Err("K width mismatch");
            }
            let (groups, tail) = tokens.as_chunks::<4>();
            let (outputs, rest) = out.as_chunks_mut::<4>();
            for (group, scores) in groups.iter().zip(outputs) {
                crate::dispatch::record(kind, "avx2_fma", 1, 4, row.len());
                let x: [&[Block]; 4] = std::array::from_fn(|i| group[i].blocks());
                // SAFETY: both features detected and all four widths validated.
                *scores = unsafe {
                    if group[0].gemm {
                        super::x86::q4k_gemm(x, row)
                    } else {
                        super::x86::q4k(x, row)
                    }
                };
                if !scores.iter().all(|score| score.is_finite()) {
                    return Err("nonfinite K dot");
                }
            }
            for (token, score) in tail.iter().zip(rest) {
                *score = token.dot(kind, row)?;
            }
            return Ok(());
        }
        #[cfg(all(target_arch = "aarch64", target_endian = "little"))]
        if matches!(kind, Kind::Q4K | Kind::Q6K)
            && !tokens.iter().any(|t| t.gemm)
            && crate::arm_isa::capabilities().neon
            && crate::arm_isa::capabilities().dotprod
        {
            let stride = if kind == Kind::Q4K { 144 } else { 210 };
            if tokens.iter().any(|t| row.len() != t.count * stride) {
                return Err("K width mismatch");
            }
            for (tokens, out) in tokens.chunks(4).zip(out.chunks_mut(4)) {
                #[cfg(ml2_cpp_q4)]
                if kind == Kind::Q4K && tokens.len() == 4 && !arm_reference() {
                    crate::dispatch::record(kind, "cpp_q4_sdot", 1, 4, row.len());
                    let x: [*const u8; 4] =
                        std::array::from_fn(|i| tokens[i].blocks().as_ptr().cast());
                    // SAFETY: four live block arrays match the checked weight width,
                    // out holds four disjoint results and NEON + SDOT were detected.
                    unsafe {
                        ml2_q4_prefill(row.as_ptr(), x.as_ptr(), tokens[0].count, out.as_mut_ptr());
                    }
                    continue;
                }
                crate::dispatch::record(kind, "dotprod_sdot", 1, tokens.len(), row.len());
                // SAFETY: feature detected, row length checked for every token.
                unsafe {
                    match tokens.len() {
                        4 => Self::group::<4>(tokens, kind, row, out),
                        3 => Self::group::<3>(tokens, kind, row, out),
                        2 => Self::group::<2>(tokens, kind, row, out),
                        _ => Self::group::<1>(tokens, kind, row, out),
                    }
                }
            }
            return if out.iter().all(|v| v.is_finite()) {
                Ok(())
            } else {
                Err("nonfinite K dot")
            };
        }
        for (token, value) in tokens.iter().zip(out) {
            *value = token.dot(kind, row)?;
        }
        Ok(())
    }
    /// The row must hold one Q4_K or Q6_K block per activation block.
    #[cfg(all(target_arch = "aarch64", target_endian = "little"))]
    #[target_feature(enable = "neon,dotprod")]
    unsafe fn group<const N: usize>(tokens: &[Self], kind: Kind, row: &[u8], out: &mut [f32]) {
        let x: [&[Block]; N] = std::array::from_fn(|i| tokens[i].blocks());
        // SAFETY: dot_tokens verified every block count and both features.
        if kind == Kind::Q6K {
            let [values] = unsafe { super::arm::tile::q6_dot([row.as_chunks().0], x) };
            out.copy_from_slice(&values);
        } else {
            let (acc, offset) = unsafe { super::arm::q4k_tokens(row.as_chunks().0, x) };
            for ((value, acc), offset) in out.iter_mut().zip(acc).zip(offset) {
                *value = finish(acc, offset);
            }
        }
    }
    pub(super) fn dot_inner(
        &self,
        kind: Kind,
        row: &[u8],
        _accelerate: bool,
    ) -> Result<f32, &'static str> {
        let stride = match kind {
            Kind::Q4K => 144,
            Kind::Q5K => 176,
            Kind::IQ4XS => 136,
            Kind::Q6K => 210,
            Kind::Q2K => 84,
            Kind::Q3K => 110,
            _ => return Err("not a K weight"),
        };
        if row.len() != self.count * stride {
            return Err("K width mismatch");
        }
        if matches!(kind, Kind::Q2K | Kind::Q3K) {
            crate::dispatch::record(kind, "scalar", 1, 1, row.len());
            return super::extra::k(self.blocks(), kind, row);
        }
        if kind == Kind::IQ4XS {
            crate::dispatch::record(kind, super::narrow::path(), 1, 1, row.len());
            return super::narrow::xs(self.blocks(), row);
        }
        if kind == Kind::Q4K && self.gemm {
            #[cfg(target_arch = "x86_64")]
            if _accelerate && super::x86::enabled() {
                crate::dispatch::record(kind, "avx2_fma", 1, 1, row.len());
                // SAFETY: runtime features and 144-byte block count checked.
                let score = unsafe { super::x86::q4k_gemm([self.blocks()], row)[0] };
                return score.is_finite().then_some(score).ok_or("nonfinite K dot");
            }
            crate::dispatch::record(kind, "scalar_gemm", 1, 1, row.len());
            let (mut acc, mut offset) = (0f32, 0f32);
            for (a, b) in self.blocks().iter().zip(row.as_chunks::<144>().0) {
                let d = decode_half([b[0], b[1]]) * a.scale;
                let m = decode_half([b[2], b[3]]) * a.scale;
                for (i, w) in b[16..].as_chunks::<32>().0.iter().enumerate() {
                    let mut sum = 0;
                    let mut min = 0;
                    for half in 0..2 {
                        let g = 2 * i + half;
                        let (sc, mi) = super::scale_min(&b[4..16], g);
                        min += i32::from(mi) * a.sums[g];
                        for (j, q) in w.iter().enumerate() {
                            sum += i32::from(sc)
                                * i32::from((q >> (4 * half)) & 15)
                                * i32::from(a.values[32 * g + j]);
                        }
                    }
                    acc = d.mul_add(sum as f32, acc);
                    offset = m.mul_add(min as f32, offset);
                }
            }
            let score = acc - offset;
            return score.is_finite().then_some(score).ok_or("nonfinite K dot");
        }
        #[cfg(all(target_arch = "aarch64", target_endian = "little"))]
        if _accelerate && !(self.gemm && kind == Kind::Q6K) && crate::arm_isa::capabilities().neon {
            use super::arm::{affine, tile};
            #[cfg(ml2_cpp_q6)]
            if kind == Kind::Q6K && crate::arm_isa::capabilities().dotprod && !arm_reference() {
                crate::dispatch::record(kind, "cpp_q6_sdot", 1, 1, row.len());
                // SAFETY: checked count * 210 row bytes, one complete repr(C)
                // Block per activation and runtime DOTPROD support. Read only.
                let score =
                    unsafe { ml2_q6_dot(row.as_ptr(), self.blocks().as_ptr().cast(), self.count) };
                return score.is_finite().then_some(score).ok_or("nonfinite K dot");
            }
            let path = if kind != Kind::Q6K && crate::arm_isa::capabilities().i8mm {
                "i8mm_usdot"
            } else {
                crate::dispatch::arm_dot()
            };
            crate::dispatch::record(kind, path, 1, 1, row.len());
            // Dispatch once per row. For Q6_K the shared kernel consumes the
            // activation's precomputed half sums and rounds once per block.
            // SAFETY: row width and NEON verified. SDOT has an additional guard.
            let score = unsafe {
                match kind {
                    Kind::Q4K => affine::<144>(row.as_chunks().0, self.blocks()),
                    Kind::Q5K => affine::<176>(row.as_chunks().0, self.blocks()),
                    Kind::Q6K => {
                        let weights = [row.as_chunks().0];
                        if crate::arm_isa::capabilities().dotprod {
                            tile::q6_dot(weights, [self.blocks()])[0][0]
                        } else {
                            tile::q6_neon(weights, self.blocks())[0][0]
                        }
                    }
                    _ => unreachable!(),
                }
            };
            return score.is_finite().then_some(score).ok_or("nonfinite K dot");
        }
        #[cfg(target_arch = "x86_64")]
        if _accelerate && matches!(kind, Kind::Q4K | Kind::Q6K) && super::x86::enabled() {
            crate::dispatch::record(kind, "avx2_fma", 1, 1, row.len());
            // SAFETY: both target features detected, block count and kind checked.
            let score = unsafe {
                if kind == Kind::Q4K {
                    super::x86::q4k([self.blocks()], row)[0]
                } else if self.gemm {
                    super::x86::q6k::<true>(self.blocks(), row)
                } else {
                    super::x86::q6k::<false>(self.blocks(), row)
                }
            };
            return score.is_finite().then_some(score).ok_or("nonfinite K dot");
        }
        let baseline = arm_reference() && !self.gemm;
        crate::dispatch::record(
            kind,
            if self.gemm { "scalar_gemm" } else { "scalar" },
            1,
            1,
            row.len(),
        );
        let mut acc = [0_f32; 8];
        let mut offset = 0f32;
        for (x, b) in self.blocks().iter().zip(row.chunks_exact(stride)) {
            let mut sums = [0i32; 8];
            let d = if kind == Kind::Q6K {
                for group in 0..16 {
                    let scale = i32::from(b[192 + group] as i8);
                    let g = group / 2 % 4;
                    let lane = group % 2 * 16;
                    let lo = group / 8 * 64 + 32 * (g % 2) + lane;
                    let hi = 128 + group / 8 * 32 + lane;
                    for j in 0..16 {
                        let q = ((b[lo + j] >> (4 * (g / 2))) & 15)
                            | (((b[hi + j] >> (2 * g)) & 3) << 4);
                        let v = scale * i32::from(x.values[group * 16 + j]);
                        sums[(lane + j) / 4] += i32::from(q) * v;
                        sums[group / 2] -= 32 * v;
                    }
                }
                decode_half([b[208], b[209]])
            } else {
                let mut min_sum = 0i32;
                for g in 0..8 {
                    let (sc, min) = super::scale_min(&b[4..16], g);
                    min_sum += i32::from(min) * x.sums[g];
                    let start = stride - 128 + 32 * (g / 2);
                    for j in 0..32 {
                        let low = (b[start + j] >> (4 * (g % 2))) & 15;
                        let high = if kind == Kind::Q5K {
                            ((b[16 + j] >> g) & 1) << 4
                        } else {
                            0
                        };
                        sums[j / 4] +=
                            i32::from(sc) * i32::from(low | high) * i32::from(x.values[32 * g + j]);
                    }
                }
                if baseline {
                    acc[0] = reference_affine(
                        kind == Kind::Q4K,
                        acc[0],
                        decode_half([b[0], b[1]]) * x.scale,
                        decode_half([b[2], b[3]]) * x.scale,
                        sums.iter().sum(),
                        min_sum,
                    );
                    continue;
                }
                // Affine K blocks have one scale and one offset. Reduce
                // their integer totals before rounding either contribution.
                offset = (decode_half([b[2], b[3]]) * x.scale).mul_add(min_sum as f32, offset);
                acc[0] = (decode_half([b[0], b[1]]) * x.scale)
                    .mul_add(sums.iter().sum::<i32>() as f32, acc[0]);
                continue;
            };
            if baseline {
                acc[0] = (d * x.scale).mul_add(sums.iter().sum::<i32>() as f32, acc[0]);
                continue;
            }
            if self.gemm {
                // ggml's tiled Q6_K reduces each 256-value integer block,
                // applies the weight scale, then fuses the activation scale.
                acc[0] = (d * sums.iter().sum::<i32>() as f32).mul_add(x.scale, acc[0]);
                continue;
            }
            fuse_q6(&mut acc, sums, d * x.scale);
        }
        let result = finish(acc, offset);
        if result.is_finite() {
            Ok(result)
        } else {
            Err("nonfinite K dot")
        }
    }
}
/// Add one Q6_K block. ARM64 reduces the integers of the block first and
/// rounds once, as its Q4_K kernels and the NEON kernels of ggml do, so SMMLA
/// can merge columns. x86 keeps the eight lanes of the AVX2 kernels of ggml.
/// Every kernel of an architecture follows its rule, to the bit.
pub(super) fn fuse_q6(acc: &mut [f32; 8], sums: [i32; 8], scale: f32) {
    if cfg!(target_arch = "aarch64") {
        acc[0] = scale.mul_add(sums.iter().sum::<i32>() as f32, acc[0]);
        return;
    }
    for (a, s) in acc.iter_mut().zip(sums) {
        *a = scale.mul_add(s as f32, *a);
    }
}
// Fixed pairwise reduction across four-column integer lanes.
pub(super) fn finish(acc: [f32; 8], offset: f32) -> f32 {
    let reduce = |[a, b, c, d]: [f32; 4]| (a + c) + (b + d);
    reduce(std::array::from_fn(|i| acc[i] + acc[i + 4])) - offset
}
#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn activations_match_the_portable_path_to_the_bit() {
        let bits = |p: &PackedK| -> Vec<_> {
            p.blocks()
                .iter()
                .map(|b| (b.values, b.scale.to_bits(), b.sums, b.halves))
                .collect()
        };
        let mut seed = 7u32;
        let mut next = || {
            seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
            seed >> 8
        };
        for round in 0..200 {
            let size = [1e-30, 0.03, 1., 4e4, 1e30][round % 5];
            let mut x: Vec<f32> = (0..768)
                .map(|_| (next() as f32 / 8388608. - 1.) * size)
                .collect();
            match round % 8 {
                // Ties for the largest magnitude, in both orders.
                0 => (x[40], x[300], x[7]) = (9. * size, 9. * size, -9. * size),
                1 => (x[40], x[200]) = (9. * size, -9. * size),
                2 => x[..256].fill(0.),
                3 => x[..256].fill(-0.),
                // Halves after scaling, which round to even.
                4 => {
                    for (i, v) in x.iter_mut().enumerate() {
                        *v = (i % 255) as f32 / 2. - 63.5;
                    }
                }
                _ => {}
            }
            let want = PackedK::portable(&x).unwrap();
            assert_eq!(bits(&PackedK::new(&x).unwrap()), bits(&want), "{round}");
        }
        for bad in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY, 1e-45] {
            for at in [0, 3, 100, 255] {
                let mut x = vec![0.; 256];
                x[at] = bad;
                assert!(PackedK::portable(&x).is_err());
                assert!(PackedK::new(&x).is_err());
            }
        }
        assert!(PackedK::new(&[]).is_err());
        assert!(PackedK::new(&[0.; 255]).is_err());
    }

    #[test]
    fn baseline_neon_k_reference_keeps_distinct_block_rounding() {
        // Independent fmaf fixtures. A change to either rounding point is
        // observable even though both orders are algebraically equivalent.
        let run = |q4| reference_affine(q4, 1000.1, 0.07821, 0.00123, 821259, 172433).to_bits();
        assert_eq!(run(true), 0x477d_faad);
        assert_eq!(run(false), 0x477d_faae);
    }

    #[cfg(all(target_arch = "aarch64", target_endian = "little"))]
    #[test]
    fn q6_matrix_matches_scalar_bits_at_signed_extrema() {
        if arm_reference()
            || !crate::arm_isa::capabilities().i8mm
            || !crate::arm_isa::capabilities().neon
        {
            return;
        }
        let tokens: [PackedK; 4] = std::array::from_fn(|t| {
            let data: Vec<_> = (0..256 * 7)
                .map(|i| ((i * 19 + t * 41) % 255) as f32 - 127.)
                .collect();
            PackedK::new(&data).unwrap()
        });
        let rows: [[[u8; 210]; 7]; 2] = std::array::from_fn(|r| {
            std::array::from_fn(|i| {
                let mut w = std::array::from_fn(|k| (k * 233 + i * 73 + r * 111) as u8);
                w[192..208].copy_from_slice(&std::array::from_fn::<_, 16, _>(|j| {
                    [128, 127, 0, 255][(j + i + r) % 4]
                }));
                w[208..].copy_from_slice(&[0x39, if i % 2 == r { 0xab } else { 0x31 }]);
                w
            })
        });
        // SAFETY: each row and each token has seven complete blocks.
        let actual = unsafe {
            super::super::arm::tile::q6_gemm(
                rows.each_ref().map(|r| r.as_slice()),
                tokens.each_ref().map(PackedK::blocks),
            )
        };
        for (scores, row) in actual.iter().zip(&rows) {
            for (score, token) in scores.iter().zip(&tokens) {
                assert_eq!(
                    score.to_bits(),
                    token
                        .dot_inner(Kind::Q6K, row.as_flattened(), false)
                        .unwrap()
                        .to_bits()
                );
            }
        }
    }

    #[test]
    fn k_output_tiles_match_scalar_on_misaligned_pairs_and_tails() {
        for (kind, width) in [(Kind::Q4K, 144), (Kind::Q6K, 210)] {
            for blocks in [1, 3, 8, 32] {
                let stride = width * blocks;
                let mut data: Vec<u8> = (0..stride * 5 + 1)
                    .map(|i| (i as u32).wrapping_mul(2654435761).to_le_bytes()[3])
                    .collect();
                let rows = &mut data[1..];
                for (i, b) in rows.chunks_exact_mut(width).enumerate() {
                    let d = [0xab, i as u8 % 16 + 24 + if i % 3 == 1 { 128 } else { 0 }];
                    if width == 144 {
                        b[..2].copy_from_slice(&d);
                        b[2..4].copy_from_slice(&[0x37, 0x1a]);
                    } else {
                        b[208..].copy_from_slice(&d);
                    }
                }
                let tokens: Vec<_> = (0..4)
                    .map(|t| {
                        let x: Vec<_> = (0..256 * blocks)
                            .map(|i| ((i * 53 + t * 71) % 255) as f32 - 127.)
                            .collect();
                        PackedK::new(&x).unwrap()
                    })
                    .collect();
                let mut decoded = 0;
                tokens[0]
                    .dot_rows(kind, rows, stride, |r, score| {
                        assert_eq!(r, decoded);
                        let row = &rows[r * stride..][..stride];
                        assert_eq!(
                            score.to_bits(),
                            tokens[0].dot_inner(kind, row, false).unwrap().to_bits()
                        );
                        decoded += 1;
                    })
                    .unwrap();
                assert_eq!(decoded, 5);
                for n in 1..=4 {
                    let mut seen = 0;
                    PackedK::dot_tile(&tokens[..n], kind, rows, stride, |r, scores| {
                        assert_eq!(seen, r);
                        assert_eq!(scores.len(), n);
                        let w = &rows[r * stride..][..stride];
                        for (x, v) in tokens.iter().zip(scores) {
                            assert_eq!(
                                x.dot_inner(kind, w, false).unwrap().to_bits(),
                                v.to_bits(),
                                "{kind:?} n={n} r={r} blocks={blocks}"
                            );
                        }
                        seen += 1;
                    })
                    .unwrap();
                    assert_eq!(seen, 5);
                }
                assert!(
                    PackedK::dot_tile(&tokens[..0], kind, rows, stride, |_, _| panic!()).is_err()
                );
                assert!(
                    PackedK::dot_tile(&tokens, kind, &rows[1..], stride, |_, _| panic!()).is_err()
                );
                assert!(
                    PackedK::dot_tile(&tokens, kind, rows, stride / 2, |_, _| panic!()).is_err()
                );
                let pos = if width == 144 { 0 } else { 208 };
                rows[pos..pos + 2].copy_from_slice(&0x7c00u16.to_le_bytes());
                assert!(PackedK::dot_tile(&tokens, kind, rows, stride, |_, _| panic!()).is_err());
            }
        }
    }
    #[test]
    fn q6_tiled_reduces_integers_before_scaling_even_on_last_token() {
        let packed: Vec<_> = (0..17)
            .map(|token| {
                let input: Vec<_> = (0..1536)
                    .map(|i| ((i * 37 + token * 101) % 251) as f32 / 19. - 6.)
                    .collect();
                PackedK::new_gemm(&input).unwrap()
            })
            .collect();
        let mut row: Vec<_> = (0..210 * 6)
            .map(|i| (i as u32).wrapping_mul(2654435761).to_le_bytes()[3])
            .collect();
        for (i, b) in row.as_chunks_mut::<210>().0.iter_mut().enumerate() {
            b[208..].copy_from_slice(&[0x6f + i as u8, if i % 2 == 0 { 0xa1 } else { 0x1f }]);
        }
        let mut out = [0.; 17];
        PackedK::dot_tokens(&packed, Kind::Q6K, &row, &mut out).unwrap();
        for (x, v) in packed.iter().zip(out) {
            let mut expected = 0f32;
            for (a, b) in x.blocks().iter().zip(row.as_chunks::<210>().0) {
                let mut sum = 0i32;
                for (i, &activation) in a.values.iter().enumerate() {
                    let group = i / 32 % 4;
                    let lo = b[i / 128 * 64 + group % 2 * 32 + i % 32] >> (4 * (group / 2));
                    let hi = b[128 + i / 128 * 32 + i % 32] >> (2 * group);
                    let w = i32::from((lo & 15) | ((hi & 3) << 4)) - 32;
                    sum += w * i32::from(activation) * i32::from(b[192 + i / 16] as i8);
                }
                expected = (decode_half([b[208], b[209]]) * sum as f32).mul_add(a.scale, expected);
            }
            assert_eq!(v.to_bits(), expected.to_bits());
            assert_eq!(
                x.dot_inner(Kind::Q6K, &row, false).unwrap().to_bits(),
                expected.to_bits()
            );
        }
    }

    #[test]
    fn q4_gemm_rounds_per_plane_and_keeps_gemv_tails() {
        let inputs: Vec<Vec<f32>> = (0..7)
            .map(|t| {
                (0..1536)
                    .map(|i| ((i * 29 + t * 43) % 251) as f32 / 17. - 7.)
                    .collect()
            })
            .collect();
        let mut weights: Vec<u8> = (0..144 * 6)
            .map(|i| (i as u32).wrapping_mul(2654435761).to_le_bytes()[3])
            .collect();
        for (i, b) in weights.as_chunks_mut::<144>().0.iter_mut().enumerate() {
            b[..4].copy_from_slice(&[0x37 + i as u8, 0x23, 0xca, 0x2e]);
        }
        let packed: Vec<_> = inputs
            .iter()
            .enumerate()
            .map(|(i, x)| {
                if i < 4 {
                    PackedK::new_gemm(x)
                } else {
                    PackedK::new(x)
                }
                .unwrap()
            })
            .collect();
        let mut differed = false;
        for n in [4, 7] {
            let mut scores = vec![0.; n];
            PackedK::dot_tokens(&packed[..n], Kind::Q4K, &weights, &mut scores).unwrap();
            for (i, &v) in scores.iter().enumerate() {
                let scalar = packed[i].dot_inner(Kind::Q4K, &weights, false).unwrap();
                assert_eq!(v.to_bits(), scalar.to_bits());
                assert_eq!(
                    packed[i].dot(Kind::Q4K, &weights).unwrap().to_bits(),
                    scalar.to_bits()
                );
                let single = PackedK::new(&inputs[i])
                    .unwrap()
                    .dot(Kind::Q4K, &weights)
                    .unwrap();
                if i < 4 {
                    differed |= v.to_bits() != single.to_bits()
                } else {
                    assert_eq!(v.to_bits(), single.to_bits())
                }
            }
        }
        assert!(differed);
        assert!(packed[0].dot(Kind::Q4K, &weights[1..]).is_err());
        weights[..2].copy_from_slice(&0x7c00u16.to_le_bytes());
        assert!(PackedK::dot_tokens(&packed[..4], Kind::Q4K, &weights, &mut [0.; 4]).is_err());
    }

    #[test]
    fn activation_base_is_aligned_and_padding_is_per_row() {
        // 16 blocks fill an exact number of cache lines. Cover every
        // possible trailing size and the transition to the next line.
        for n in 1..=33 {
            let packed = PackedK::new(&vec![1.; n * 256]).unwrap();
            let blocks = packed.blocks();
            assert_eq!(blocks.len(), n);
            assert_eq!(blocks[0].values.as_ptr().align_offset(64), 0);
            assert_eq!(size_of_val(blocks), n * 324);
            assert_eq!(packed.storage_bytes(), (n * 324).next_multiple_of(64));
            assert!(packed.storage_bytes() < n * 256 * size_of::<f32>());
        }
    }

    #[test]
    fn k_scale_boundaries_match_scalar_on_unaligned_rows() {
        let x: Vec<_> = (0..512)
            .map(|i| if i / 16 % 3 == 0 { -127. } else { 127. })
            .collect();
        let packed = PackedK::new(&x).unwrap();
        for (kind, width) in [(Kind::Q4K, 144), (Kind::Q6K, 210)] {
            for seed in 0..=255u8 {
                let mut raw = vec![0xff; width * 2 + 1];
                let row = &mut raw[1..];
                for (k, b) in row.chunks_exact_mut(width).enumerate() {
                    let scale = if k == 0 { 0x19d7u16 } else { 0x95abu16 };
                    let params = if kind == Kind::Q4K {
                        b[..2].copy_from_slice(&scale.to_le_bytes());
                        b[2..4].copy_from_slice(&0x1ce3u16.to_le_bytes());
                        &mut b[4..16]
                    } else {
                        b[208..].copy_from_slice(&scale.to_le_bytes());
                        &mut b[192..208]
                    };
                    for (i, p) in params.iter_mut().enumerate() {
                        *p = seed.wrapping_add((i * 97 + 13 * k) as u8);
                    }
                }
                assert_eq!(
                    packed.dot(kind, row).unwrap().to_bits(),
                    packed.dot_inner(kind, row, false).unwrap().to_bits(),
                    "seed={seed}"
                );
            }
        }
    }
    #[test]
    fn k_lanes_match_scalar_bits() {
        for (kind, width) in [(Kind::Q4K, 144), (Kind::Q6K, 210)] {
            for seed in 0..24 {
                let x: Vec<_> = (0..1536)
                    .map(|i| ((i * 31 + seed * 3) % 255) as f32 / 19. - 6.)
                    .collect();
                let packed = PackedK::new(&x).unwrap();
                let mut w: Vec<_> = (0..width * 6).map(|i| (i * 73 + seed * 17) as u8).collect();
                for (i, b) in w.chunks_exact_mut(width).enumerate() {
                    let scale = if i % 2 == 0 { 0x1753u16 } else { 0x9321u16 };
                    if kind == Kind::Q4K {
                        b[..2].copy_from_slice(&scale.to_le_bytes());
                        b[2..4].copy_from_slice(&0x2187u16.to_le_bytes());
                    } else {
                        b[208..].copy_from_slice(&scale.to_le_bytes());
                    }
                }
                assert_eq!(
                    packed.dot(kind, &w).unwrap().to_bits(),
                    packed.dot_inner(kind, &w, false).unwrap().to_bits()
                );
            }
        }
    }
    #[test]
    fn four_token_q4k_rejects_mismatched_width_and_nonfinite_weights() {
        let mut packed: Vec<_> = (0..4).map(|_| PackedK::new(&[1.; 256]).unwrap()).collect();
        let mut row = [0u8; 144];
        let mut out = [0.; 4];
        row[0..2].copy_from_slice(&0x7c00u16.to_le_bytes());
        assert!(PackedK::dot_tokens(&packed, Kind::Q4K, &row, &mut out).is_err());
        row.fill(0);
        packed[3] = PackedK::new(&[1.; 512]).unwrap();
        assert!(PackedK::dot_tokens(&packed, Kind::Q4K, &row, &mut out).is_err());
    }

    #[test]
    fn many_tokens_match_one_token_bits() {
        // Different magnitudes give every token its own scale.
        let inputs: Vec<Vec<f32>> = (0..11)
            .map(|t| {
                (0..1536)
                    .map(|i| {
                        let v = ((i * 37 + t * 101) % 251) as f32 - 125.;
                        if t == 7 {
                            0.
                        } else {
                            v * (0.001 + t as f32 * 0.37)
                        }
                    })
                    .collect()
            })
            .collect();
        let packed: Vec<_> = inputs.iter().map(|x| PackedK::new(x).unwrap()).collect();
        for (kind, width) in [(Kind::Q4K, 144), (Kind::Q5K, 176), (Kind::Q6K, 210)] {
            for seed in 0..32usize {
                let mut row: Vec<u8> = (0..width * 6)
                    .map(|i| {
                        ((i + seed * 977) as u32)
                            .wrapping_mul(2654435761)
                            .to_le_bytes()[3]
                    })
                    .collect();
                // The last seeds drive every nibble and scale to an extreme.
                if seed >= 29 {
                    row.fill([0, 255, 128][seed - 29]);
                }
                for (i, b) in row.chunks_exact_mut(width).enumerate() {
                    let scale = if (i + seed) % 2 == 0 {
                        0x1753u16
                    } else {
                        0x9321u16
                    };
                    if kind == Kind::Q6K {
                        b[208..].copy_from_slice(&scale.to_le_bytes());
                    } else {
                        b[..2].copy_from_slice(&scale.to_le_bytes());
                        b[2..4].copy_from_slice(&(scale ^ 0x0a10).to_le_bytes());
                    }
                }
                for n in 1..=packed.len() {
                    let mut out = vec![f32::NAN; n];
                    PackedK::dot_tokens(&packed[..n], kind, &row, &mut out).unwrap();
                    for (token, value) in packed[..n].iter().zip(&out) {
                        let portable = token.dot_inner(kind, &row, false).unwrap();
                        assert_eq!(value.to_bits(), portable.to_bits(), "{n} {seed}");
                        assert_eq!(value.to_bits(), token.dot(kind, &row).unwrap().to_bits());
                    }
                }
            }
            let mut out = [0.; 5];
            let mut row = vec![0u8; width * 6];
            assert!(PackedK::dot_tokens(&packed[..5], kind, &row[1..], &mut out).is_err());
            assert!(PackedK::dot_tokens(&packed[..4], kind, &row, &mut out).is_err());
            let at = if kind == Kind::Q6K { 208 } else { 0 };
            row[width * 5 + at..][..2].copy_from_slice(&0x7c00u16.to_le_bytes());
            assert!(PackedK::dot_tokens(&packed[..5], kind, &row, &mut out).is_err());
        }
    }
    #[test]
    fn integer_matches_decoded() {
        let x: Vec<_> = (0..512).map(|i| ((i * 39) % 255) as f32 - 127.).collect();
        let packed = PackedK::new(&x).unwrap();
        for (kind, n) in [(Kind::Q4K, 144), (Kind::Q5K, 176), (Kind::Q6K, 210)] {
            let mut b: Vec<u8> = (0..n * 2).map(|i| (i * 37 + 19) as u8).collect();
            for block in b.chunks_exact_mut(n) {
                if n == 210 {
                    block[208..].copy_from_slice(&[0, 32])
                } else {
                    block[..4].copy_from_slice(&[0, 32, 0, 36]);
                }
            }
            let mut y = vec![0.; 512];
            super::super::decode(kind, &b, &mut y).unwrap();
            let expected = x
                .iter()
                .zip(y)
                .map(|(a, b)| f64::from(*a) * f64::from(b))
                .sum::<f64>();
            let result = packed.dot(kind, &b).unwrap();
            assert!((f64::from(result) - expected).abs() <= 1e-5 * (expected.abs() + 1.));
            assert!(packed.dot(kind, &b[1..]).is_err());
        }
    }
}
