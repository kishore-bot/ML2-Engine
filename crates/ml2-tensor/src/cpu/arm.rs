//! AArch64 Q4_0 x Q8_0 kernels. The public dispatcher checks extensions first.
use super::{Kernel, decode_half};
use std::arch::{aarch64::*, asm};

#[inline(always)]
unsafe fn unpack(w: &[u8; 18]) -> [int8x16_t; 2] {
    // The block starts with a 2-byte scale followed by 16 nibble pairs.
    unsafe {
        let b = vld1q_u8(w.as_ptr().add(2));
        let eight = vdupq_n_u8(8);
        [
            vreinterpretq_s8_u8(vsubq_u8(vandq_u8(b, vdupq_n_u8(15)), eight)),
            vreinterpretq_s8_u8(vsubq_u8(vshrq_n_u8::<4>(b), eight)),
        ]
    }
}
#[inline(always)]
unsafe fn load(a: &[u8; 34]) -> [int8x16_t; 2] {
    unsafe {
        [
            vld1q_s8(a.as_ptr().add(2).cast()),
            vld1q_s8(a.as_ptr().add(18).cast()),
        ]
    }
}

#[target_feature(enable = "dotprod")]
unsafe fn dotprod(w: &[u8], x: &[u8]) -> f32 {
    let mut sum = 0f32;
    for (w, a) in w.as_chunks::<18>().0.iter().zip(x.as_chunks::<34>().0) {
        unsafe {
            let [l, h] = unpack(w);
            let [u, v] = load(a);
            let mut z = vdupq_n_s32(0);
            asm!("sdot {z:v}.4s, {l:v}.16b, {u:v}.16b",
                 "sdot {z:v}.4s, {h:v}.16b, {v:v}.16b",
                 z=inout(vreg) z,l=in(vreg) l,h=in(vreg) h,u=in(vreg) u,v=in(vreg) v,
                 options(nomem,nostack,pure));
            sum = (decode_half([w[0], w[1]]) * decode_half([a[0], a[1]]))
                .mul_add(vaddvq_s32(z) as f32, sum);
        }
    }
    sum
}

// Each SMMLA produces the four products of two 8-channel weight rows and
// two token columns. Apply each block's individual scales before accumulating.
#[target_feature(enable = "i8mm")]
unsafe fn tile(w0: &[u8], w1: &[u8], x0: &[u8], x1: &[u8]) -> [f32; 4] {
    let mut acc = [0f32; 4];
    for (((a, b), c), d) in w0
        .as_chunks::<18>()
        .0
        .iter()
        .zip(w1.as_chunks::<18>().0)
        .zip(x0.as_chunks::<34>().0)
        .zip(x1.as_chunks::<34>().0)
    {
        unsafe {
            let l = unpack(a);
            let r = unpack(b);
            let u = load(c);
            let v = load(d);
            let mut z = vdupq_n_s32(0);
            for j in 0..2 {
                let wa = vcombine_s8(vget_low_s8(l[j]), vget_low_s8(r[j]));
                let wb = vcombine_s8(vget_high_s8(l[j]), vget_high_s8(r[j]));
                let xa = vcombine_s8(vget_low_s8(u[j]), vget_low_s8(v[j]));
                let xb = vcombine_s8(vget_high_s8(u[j]), vget_high_s8(v[j]));
                asm!("smmla {z:v}.4s, {wa:v}.16b, {xa:v}.16b",
                     "smmla {z:v}.4s, {wb:v}.16b, {xb:v}.16b",
                     z=inout(vreg) z,wa=in(vreg) wa,wb=in(vreg) wb,xa=in(vreg) xa,xb=in(vreg) xb,
                     options(nomem,nostack,pure));
            }
            let mut dots = [0i32; 4];
            vst1q_s32(dots.as_mut_ptr(), z);
            let ws = [decode_half([a[0], a[1]]), decode_half([b[0], b[1]])];
            let xs = [decode_half([c[0], c[1]]), decode_half([d[0], d[1]])];
            for k in 0..4 {
                acc[k] = (ws[k / 2] * xs[k % 2]).mul_add(dots[k] as f32, acc[k]);
            }
        }
    }
    acc
}

pub(super) fn run(kernel: Kernel, data: &[u8], x: &[u8], stride: usize, out: &mut [f32]) {
    let sx = stride / 18 * 34;
    let rows = data.len() / stride;
    let tokens = x.len() / sx;
    let tiled = kernel == Kernel::I8mm;
    let step = if tiled { 2 } else { 1 };
    for r in (0..rows).step_by(step) {
        let w = &data[r * stride..][..stride];
        for t in (0..tokens).step_by(step) {
            let a = &x[t * sx..][..sx];
            if tiled && r + 1 < rows && t + 1 < tokens {
                // Kernel selection already checked the runtime i8mm feature.
                let z = unsafe {
                    tile(
                        w,
                        &data[(r + 1) * stride..][..stride],
                        a,
                        &x[(t + 1) * sx..][..sx],
                    )
                };
                for j in 0..4 {
                    out[(t + j % 2) * rows + r + j / 2] = z[j];
                }
            } else {
                for i in r..(r + step).min(rows) {
                    for j in t..(t + step).min(tokens) {
                        let w = &data[i * stride..][..stride];
                        let a = &x[j * sx..][..sx];
                        out[j * rows + i] = if kernel == Kernel::Dotprod {
                            unsafe { dotprod(w, a) }
                        } else {
                            super::row(w, a, super::dot)
                        };
                    }
                }
            }
        }
    }
}
