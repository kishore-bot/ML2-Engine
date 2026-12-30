//! Runtime-gated SME2 outer-product tile kernels.
//!
//! Safety-gated behind `ML2_ARM_EXPERIMENTAL=1` until validated on SME2
//! silicon or QEMU.

/// True only when `ML2_ARM_EXPERIMENTAL=1` and hardware/kernel advertise SME2.
#[inline]
#[cfg_attr(not(test), allow(dead_code))]
pub(crate) fn available() -> bool {
    crate::arm_isa::capabilities().sme2_usable()
}

#[cfg(target_arch = "aarch64")]
#[cfg_attr(not(test), allow(dead_code))]
unsafe fn read_svl_bytes() -> usize {
    let vl: u64;
    // SAFETY: Caller verified SME/SME2 support before calling.
    unsafe {
        std::arch::asm!(
            ".arch_extension sme",
            "rdsvl {vl}, #1",
            vl = out(reg) vl,
            options(pure, nomem, nostack, preserves_flags),
        );
    }
    vl as usize
}

/// Streaming vector length (`SVL`) in bytes, or `0` when SME2 is unavailable.
#[cfg_attr(not(test), allow(dead_code))]
pub(crate) fn svl_bytes() -> usize {
    #[cfg(target_arch = "aarch64")]
    if available() {
        // SAFETY: Guarded by `available()` which requires SME2 + experimental opt-in.
        return unsafe { read_svl_bytes() };
    }
    0
}

/// Portable reference outer-product tile accumulation:
/// `out[r * cols + c] = sum_{p=0..k} lhs[r * k + p] * rhs[c * k + p]`.
#[cfg_attr(not(test), allow(dead_code))]
pub(crate) fn q8_tile_reference(
    lhs: &[i8],
    rhs: &[i8],
    rows: usize,
    cols: usize,
    k: usize,
    out: &mut [i32],
) {
    assert_eq!(lhs.len(), rows * k);
    assert_eq!(rhs.len(), cols * k);
    assert_eq!(out.len(), rows * cols);
    for r in 0..rows {
        let lrow = &lhs[r * k..(r + 1) * k];
        for c in 0..cols {
            let rrow = &rhs[c * k..(c + 1) * k];
            let acc: i32 = lrow
                .iter()
                .zip(rrow.iter())
                .map(|(&a, &b)| i32::from(a) * i32::from(b))
                .sum();
            out[r * cols + c] = acc;
        }
    }
}

/// Raw AArch64 SME2 `smopa` kernel computing one `svl_elems x svl_elems` tile
/// where `svl_elems = SVL_bytes / 4`.
///
/// `lhs_panels` and `rhs_panels` each hold `k_groups` contiguous panels of
/// `SVL_bytes` bytes laid out as `[elem][0..4]`.
///
/// # Safety
/// Caller must ensure SME2 is enabled on the current CPU/kernel, `svl_elems`
/// equals `svl_bytes() / 4`, input panels contain `k_groups * SVL_bytes` bytes,
/// and `out` can write `svl_elems` rows with row stride `out_stride` `i32`s.
#[cfg(target_arch = "aarch64")]
#[cfg_attr(not(test), allow(dead_code))]
pub(crate) unsafe fn q8_tile_sme2_raw(
    lhs_panels: *const i8,
    rhs_panels: *const i8,
    k_groups: usize,
    out: *mut i32,
    out_stride: usize,
    svl_elems: usize,
) {
    // SAFETY: Caller guarantees SME2 support and valid panel/output bounds.
    // `smstart` and `smstop` zero all `z0-z31` and `p0-p15` registers, so the
    // full vector and predicate banks are marked clobbered.
    unsafe {
        std::arch::asm!(
            ".arch_extension sme2",
            "smstart",
            "ptrue p0.b",
            "ptrue p1.s",
            "zero {{za}}",
            "mov {off}, #0",
            "2:",
            "cbz {rem}, 3f",
            "ld1b {{z0.b}}, p0/z, [{lhs}, {off}]",
            "ld1b {{z1.b}}, p0/z, [{rhs}, {off}]",
            "smopa za0.s, p0/m, p0/m, z0.b, z1.b",
            "incb {off}",
            "sub {rem}, {rem}, #1",
            "b 2b",
            "3:",
            "mov w12, #0",
            "mov {dst}, {out}",
            "4:",
            "cmp x12, {rows}",
            "b.hs 5f",
            "st1w {{za0h.s[w12, 0]}}, p1, [{dst}]",
            "add w12, w12, #1",
            "add {dst}, {dst}, {stride}, lsl #2",
            "b 4b",
            "5:",
            "smstop",
            lhs = in(reg) lhs_panels,
            rhs = in(reg) rhs_panels,
            rem = inout(reg) k_groups => _,
            out = in(reg) out,
            stride = in(reg) out_stride,
            rows = in(reg) svl_elems,
            off = out(reg) _,
            dst = out(reg) _,
            out("x12") _,
            out("p0") _, out("p1") _, out("p2") _, out("p3") _,
            out("p4") _, out("p5") _, out("p6") _, out("p7") _,
            out("p8") _, out("p9") _, out("p10") _, out("p11") _,
            out("p12") _, out("p13") _, out("p14") _, out("p15") _,
            out("z0") _, out("z1") _, out("z2") _, out("z3") _,
            out("z4") _, out("z5") _, out("z6") _, out("z7") _,
            out("z8") _, out("z9") _, out("z10") _, out("z11") _,
            out("z12") _, out("z13") _, out("z14") _, out("z15") _,
            out("z16") _, out("z17") _, out("z18") _, out("z19") _,
            out("z20") _, out("z21") _, out("z22") _, out("z23") _,
            out("z24") _, out("z25") _, out("z26") _, out("z27") _,
            out("z28") _, out("z29") _, out("z30") _, out("z31") _,
            options(nostack),
        );
    }
}

/// Runtime-gated SME2 outer-product tile multiply with portable fallback.
///
/// Uses `q8_tile_sme2_raw` for full `(SVL / 4) x (SVL / 4)` tiles when SME2 is
/// enabled and `k` is a multiple of 4, falling back to `q8_tile_reference`
/// otherwise (and for non-SME2 hosts).
#[cfg_attr(not(test), allow(dead_code))]
pub(crate) fn q8_tile_sme2(
    lhs: &[i8],
    rhs: &[i8],
    rows: usize,
    cols: usize,
    k: usize,
    out: &mut [i32],
) {
    #[cfg(target_arch = "aarch64")]
    if available() && k.is_multiple_of(4) {
        let svl = svl_bytes();
        let tile = svl / 4;
        if tile > 0 && rows == tile && cols == tile {
            assert_eq!(lhs.len(), rows * k);
            assert_eq!(rhs.len(), cols * k);
            assert_eq!(out.len(), rows * cols);
            let k_groups = k / 4;
            let mut lhs_panels = vec![0_i8; k_groups * svl];
            let mut rhs_panels = vec![0_i8; k_groups * svl];
            for g in 0..k_groups {
                for r in 0..tile {
                    let src = &lhs[r * k + g * 4..r * k + g * 4 + 4];
                    let dst = &mut lhs_panels[g * svl + r * 4..g * svl + r * 4 + 4];
                    dst.copy_from_slice(src);
                }
                for c in 0..tile {
                    let src = &rhs[c * k + g * 4..c * k + g * 4 + 4];
                    let dst = &mut rhs_panels[g * svl + c * 4..g * svl + c * 4 + 4];
                    dst.copy_from_slice(src);
                }
            }
            // SAFETY: `available()` verified SME2, `tile == svl / 4`, and buffers match.
            unsafe {
                q8_tile_sme2_raw(
                    lhs_panels.as_ptr(),
                    rhs_panels.as_ptr(),
                    k_groups,
                    out.as_mut_ptr(),
                    cols,
                    tile,
                );
            }
            return;
        }
    }
    q8_tile_reference(lhs, rhs, rows, cols, k, out);
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn q8_tile_matches_reference() {
        let rows = 4;
        let cols = 5;
        let k = 8;
        let lhs: Vec<i8> = (0..(rows * k))
            .map(|i| (((i * 13) % 251) as i16 - 125) as i8)
            .collect();
        let rhs: Vec<i8> = (0..(cols * k))
            .map(|i| (((i * 7 + 3) % 241) as i16 - 120) as i8)
            .collect();

        let mut expected = vec![0_i32; rows * cols];
        let mut got = vec![0_i32; rows * cols];
        q8_tile_reference(&lhs, &rhs, rows, cols, k, &mut expected);
        q8_tile_sme2(&lhs, &rhs, rows, cols, k, &mut got);
        assert_eq!(got, expected);
    }

    #[test]
    fn disabled_without_experimental_opt_in() {
        if std::env::var_os("ML2_ARM_EXPERIMENTAL").as_deref() != Some("1".as_ref()) {
            assert!(!available());
            assert_eq!(svl_bytes(), 0);
        }
    }
}
