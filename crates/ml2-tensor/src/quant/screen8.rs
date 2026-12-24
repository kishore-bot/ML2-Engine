//! The Q8_0 form of the first pass in `screen`: the top four bits of each
//! weight with the block scales, 53% of the bytes.
use super::Packed32;
use super::screen::WIDE;
use crate::cpu::decode_half;

pub(super) const BLOCK: usize = 34;

/// One 32-column block of eight rows.
#[repr(C)]
pub(super) struct Coarse8 {
    /// Block scale of each row, half precision.
    pub(super) d: [[u8; 2]; WIDE],
    /// [four columns][four rows]: four rows of four columns. The low nibbles
    /// belong to columns 0..16, the high ones to columns 16..32.
    pub(super) top: [[[u8; 16]; 2]; 4],
}

const _: () = assert!(size_of::<Coarse8>() == 144 && align_of::<Coarse8>() == 1);

impl Coarse8 {
    pub(super) fn pack(rows: [&[u8; BLOCK]; WIDE]) -> Self {
        let mut out = Self {
            d: rows.map(|b| [b[0], b[1]]),
            top: [[[0; 16]; 2]; 4],
        };
        for (r, b) in rows.into_iter().enumerate() {
            let both: [u8; 16] = std::array::from_fn(|i| b[2 + i] >> 4 | b[18 + i] & 0xf0);
            for (quad, columns) in out.top.iter_mut().zip(both.as_chunks::<4>().0) {
                quad[r / 4][4 * (r % 4)..][..4].copy_from_slice(columns);
            }
        }
        out
    }
}

/// `4 |e|^2` and `|s|^2` of one GGUF block, see `screen::energies`. A weight is
/// `16 * top + low`, so its distance to the center is `low - 7.5`.
pub(super) fn energies(b: &[u8; BLOCK]) -> (f64, f64) {
    let sum: i32 = b[2..]
        .iter()
        .map(|v| {
            let e = 2 * i32::from(v & 15) - 15;
            e * e
        })
        .sum();
    let d = f64::from(decode_half([b[0], b[1]]));
    (d * d * f64::from(sum), d * d * 32.)
}

/// What the first pass drops from column `col` of a row, exact as a float.
pub(super) fn dropped(row: &[u8], col: usize) -> f32 {
    let b = &row[col / 32 * BLOCK..][..BLOCK];
    decode_half([b[0], b[1]]) * (f32::from(b[2 + col % 32] & 15) - 7.5)
}

/// One activation block of a single token.
pub(super) struct Block8 {
    pub(super) values: [i8; 32],
    /// Half the block scale, exact.
    pub(super) half: f32,
    /// 15 times the sum of the values.
    pub(super) offset: i32,
}

/// The activation of a token and the square of its norm.
pub(super) fn token(x: &Packed32) -> (Vec<Block8>, f64) {
    let mut square = 0f64;
    let blocks = x.0.as_chunks::<BLOCK>().0.iter().map(|b| {
        let values: [i8; 32] = std::array::from_fn(|i| b[2 + i] as i8);
        let scale = decode_half([b[0], b[1]]);
        let sum: i32 = values.iter().map(|&v| i32::from(v) * i32::from(v)).sum();
        square += f64::from(scale) * f64::from(scale) * f64::from(sum);
        Block8 {
            values,
            half: scale * 0.5,
            offset: 15 * values.iter().map(|&v| i32::from(v)).sum::<i32>(),
        }
    });
    (blocks.collect(), square)
}

/// Estimates of eight rows.
pub(super) fn reference(groups: &[Coarse8], x: &[Block8]) -> [f32; WIDE] {
    let mut out = [0f32; WIDE];
    for (w, a) in groups.iter().zip(x) {
        for (r, out) in out.iter_mut().enumerate() {
            let mut dot = 0i32;
            for (i, &x) in a.values.iter().enumerate() {
                let both = w.top[i % 16 / 4][r / 4][4 * (r % 4) + i % 4];
                // Sixteen times the signed top bits.
                let top = if i < 16 { both << 4 } else { both & 0xf0 } as i8;
                dot += i32::from(top) * i32::from(x);
            }
            // Twice the center is 32 * top + 15. Below 2^21, exact as a float.
            let total = 2 * dot + a.offset;
            *out = (decode_half(w.d[r]) * a.half).mul_add(total as f32, *out);
        }
    }
    out
}

pub(super) fn kernel(groups: &[Coarse8], x: &[Block8]) -> [f32; WIDE] {
    #[cfg(all(target_arch = "aarch64", target_endian = "little"))]
    if super::screen::dotprod() {
        // SAFETY: NEON and DOTPROD were detected. All loads cover whole arrays.
        return unsafe { super::arm::screen::coarse8_8x1(groups, x) };
    }
    reference(groups, x)
}
