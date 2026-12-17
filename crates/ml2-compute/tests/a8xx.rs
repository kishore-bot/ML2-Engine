//! Independent scalar model of the small encoded instruction subset. Checks
//! dataflow and every memory access, not real wave scheduling or timing.
use ml2_compute::kernel::{
    Arithmetic, CompileError, Input, Kernel, Layout, Op, Target,
    a8xx::{
        ElementwiseF32, GROUP_SIZE, Image, Inference, Layout as Bindings, LayoutError, MAX_ELEMENTS,
    },
};

const LEFT: u64 = 0x1_ffff_fff0;
const RIGHT: u64 = 0x3_0000_1000;
const OUT: u64 = 0x4_0000_2000;

fn run_lane(
    image: &Image,
    constants: &[u32; 8],
    group: u32,
    local: u32,
    a: i32,
    b: i32,
) -> Option<i32> {
    let index = group * 64 + local;
    let mut reads = 0;
    let mut output = None;
    execute(image, constants, group, local, |address, store| {
        let origin = address.checked_sub(u64::from(index) * 4).unwrap();
        if let Some(value) = store {
            assert_eq!(origin, OUT);
            assert!(output.replace(value as i32).is_none());
            0
        } else {
            reads += 1;
            match origin {
                LEFT => a as u32,
                RIGHT => b as u32,
                _ => panic!("bad load address"),
            }
        }
    });
    assert_eq!(reads, if index < constants[6] { 2 } else { 0 });
    output
}

fn execute(
    image: &Image,
    constants: &[u32],
    group: u32,
    local: u32,
    mut memory: impl FnMut(u64, Option<u32>) -> u32,
) {
    let index = group * 64 + local;
    let mut regs = [0u32; 32];
    regs[0] = local;
    // A group ID is shared across lanes. Poison the stale per-lane
    // location to catch an invalid compiler/driver register agreement.
    regs[4] = 0xdead_beef;
    let mut predicate = false;
    let mut pc = 0;
    for _ in 0..image.instruction_count() {
        let instruction = &image.bytes()[pc * 8..pc * 8 + 8];
        let w = u64::from_le_bytes(instruction.try_into().unwrap());
        let field = |shift: u32, mask: u64| ((w >> shift) & mask) as usize;
        let dst = field(32, 255);
        match w >> 61 {
            0 => match field(55, 15) {
                0 => (),
                1 if predicate => {
                    pc += field(0, 0xffff_ffff);
                    continue;
                }
                1 => (),
                6 => return,
                _ => panic!("unknown flow instruction"),
            },
            2 => {
                let x = match field(0, 0xffff) {
                    192 => group,
                    n => regs[n],
                };
                let y = match field(16, 0xffff) {
                    n @ 0..=31 => regs[n],
                    n @ 0x1000..=0x100b => constants[n - 0x1000],
                    n @ 0x2000..=0x21ff => (n - 0x2000) as u32,
                    _ => panic!("unknown operand"),
                };
                match field(53, 63) {
                    0 => regs[dst] = (f32::from_bits(x) + f32::from_bits(y)).to_bits(),
                    2 => regs[dst] = f32::from_bits(x).max(f32::from_bits(y)).to_bits(),
                    3 => regs[dst] = (f32::from_bits(x) * f32::from_bits(y)).to_bits(),
                    16 => regs[dst] = x.wrapping_add(y),
                    18 => regs[dst] = x.wrapping_sub(y),
                    20 => {
                        assert_eq!((dst, field(48, 7)), (248, 3));
                        predicate = x >= y;
                    }
                    54 => regs[dst] = x << y,
                    _ => panic!("unknown ALU operation"),
                }
            }
            4 => {
                let x = f32::from_bits(regs[field(0, 0xffff)]);
                regs[dst] = match field(53, 63) {
                    0 => x.recip(),
                    1 => x.sqrt().recip(),
                    3 => x.exp2(),
                    _ => panic!("unknown SFU operation"),
                }
                .to_bits();
            }
            6 => {
                assert!(index < constants[6], "memory access in a padded lane");
                let store = field(54, 31) == 3;
                let (base, offset, immediate) = if store {
                    (field(41, 255), regs[dst], field(14, 255))
                } else {
                    (field(14, 255), regs[field(1, 255)], field(41, 255))
                };
                let address = (u64::from(constants[base + 1]) << 32)
                    + u64::from(constants[base])
                    + u64::from(offset)
                    + immediate as u64;
                if store {
                    memory(address, Some(regs[field(1, 255)]));
                } else {
                    regs[dst] = memory(address, None);
                }
            }
            _ => panic!("unknown category"),
        }
        pc += 1;
    }
    panic!("missing END")
}

fn rows(op: Inference, width: usize, a: &[f32], b: &[f32]) -> Vec<f32> {
    let count = a.len() / width;
    let n = if matches!(op, Inference::MatVec { .. }) {
        count
    } else {
        a.len()
    };
    let range = |base, n: usize| base..base + 4 * n as u64;
    let d = op
        .emit_a8xx(
            count as u32,
            width as u32,
            range(LEFT, a.len()),
            (!b.is_empty()).then_some(range(RIGHT, b.len())),
            range(OUT, n),
        )
        .unwrap();
    let mut out = vec![None; n];
    for i in 0..d.groups * GROUP_SIZE {
        execute(&d.image, &d.constants, i / 64, i % 64, |address, store| {
            assert_eq!(address % 4, 0);
            if let Some(bits) = store {
                let k = ((address - OUT) / 4) as usize;
                assert_eq!(k / (n / count), i as usize);
                assert!(out[k].replace(f32::from_bits(bits)).is_none());
                0
            } else if address >= RIGHT {
                b[((address - RIGHT) / 4) as usize].to_bits()
            } else {
                let k = ((address - LEFT) / 4) as usize;
                assert_eq!(k / width, i as usize);
                a[k].to_bits()
            }
        });
    }
    out.into_iter().map(Option::unwrap).collect()
}

#[test]
fn rms_and_matvec_cover_two_workgroups_and_large_offsets() {
    for d in [1, 16, 64, 128] {
        let input: Vec<_> = (0..65 * d).map(|i| (i % 17) as f32 / 8. - 1.).collect();
        let weights: Vec<_> = (0..d).map(|i| (i % 11) as f32 / 4.).collect();
        let norm = rows(Inference::RmsNorm { epsilon: 1e-5 }, d, &input, &weights);
        let dot = rows(Inference::MatVec { scale: 0.5 }, d, &input, &weights);
        for (i, row) in input.chunks_exact(d).enumerate() {
            let sum = row.iter().map(|&x| x * x).sum::<f32>();
            let scale = (sum / d as f32 + 1e-5).sqrt().recip();
            for j in 0..d {
                assert_eq!(norm[i * d + j], row[j] * scale * weights[j]);
            }
            assert_eq!(
                dot[i],
                0.5 * row.iter().zip(&weights).map(|(x, y)| x * y).sum::<f32>()
            );
        }
    }
}

#[test]
fn causal_attention_over_visible_keys_uses_stable_softmax() {
    let q = [1000., 0., 1., 0.];
    let k = [
        1., 0., 1., 0., 1., 0., 0., 0., 1., 0., -1., 0., 10., 0., 0., 0.,
    ];
    let scores = rows(Inference::MatVec { scale: 0.5 }, 4, &k[..12], &q);
    let p = rows(Inference::Softmax, 3, &scores, &[]);
    let sum = 1. + (-0.5f32).exp() + (-1f32).exp();
    for (i, v) in p.iter().enumerate() {
        assert!((v - (-0.5 * i as f32).exp() / sum).abs() < 1e-6);
    }
    let value = rows(Inference::MatVec { scale: 1. }, 3, &[3., 4., 5.], &p);
    assert!((value[0] - (3. + 4. * (-0.5f32).exp() + 5. * (-1f32).exp()) / sum).abs() < 1e-6);
}

#[test]
fn row_programs_reject_bad_shapes_and_aliasing() {
    let op = Inference::MatVec { scale: 1. };
    let emit = |n, d, out| op.emit_a8xx(n, d, LEFT..LEFT + 1024, Some(RIGHT..RIGHT + 512), out);
    for (n, d) in [(0, 1), (2, 3), (1, 129), (MAX_ELEMENTS, 128), (1, 0)] {
        assert!(emit(n, d, OUT..OUT + 1024).is_err());
    }
    assert!(emit(2, 128, LEFT + 1020..LEFT + 1028).is_err());
    assert!(emit(2, 128, RIGHT - 4..RIGHT + 4).is_err());
    assert!(emit(2, 128, OUT..OUT + 7).is_err());
    assert!(
        Inference::RmsNorm { epsilon: f32::NAN }
            .emit_a8xx(1, 1, LEFT..LEFT + 4, Some(RIGHT..RIGHT + 4), OUT..OUT + 4)
            .is_err()
    );
}

fn expression(op: Arithmetic) -> Kernel {
    Kernel::new(
        Layout::LinearI32,
        vec![
            Op::GuardIndex,
            Op::Load {
                dst: 12,
                from: Input::Right,
            },
            Op::Load {
                dst: 44,
                from: Input::Left,
            },
            Op::Binary {
                dst: 9,
                op,
                lhs: 12,
                rhs: 44,
            },
            Op::Binary {
                dst: 10,
                op: Arithmetic::Sub,
                lhs: 44,
                rhs: 9,
            },
            Op::Store { src: 10 },
        ],
    )
}

#[test]
fn emitted_machine_words_match_source_and_skip_all_padded_accesses() {
    for (kernel, size) in [
        (Kernel::vector_add(), 17),
        (expression(Arithmetic::Sub), 19),
    ] {
        let image = kernel.emit_a8xx().unwrap();
        assert_eq!(image.instruction_count(), size);
        assert_eq!(image.bytes().len(), 256);
        assert!(image.bytes()[size * 8..].iter().all(|&v| v == 0));
        for n in [1, 63, 64, 65, 128, 1025, MAX_ELEMENTS] {
            let range = |addr: u64| addr..addr + u64::from(n) * 4;
            let layout = Bindings::new(n, range(LEFT), range(RIGHT), range(OUT)).unwrap();
            assert_eq!(layout.groups(), n.div_ceil(64));
            assert_eq!(layout.constants()[6], n);
            let first_group = if n == MAX_ELEMENTS {
                layout.groups() - 1
            } else {
                0
            };
            for group in first_group..layout.groups() {
                for lane in 0..GROUP_SIZE {
                    let index = group * GROUP_SIZE + lane;
                    let a = i32::MAX - index as i32;
                    let b = (index as i32).wrapping_mul(7919).wrapping_add(17);
                    let actual = run_lane(&image, layout.constants(), group, lane, a, b);
                    let expected = if index < n {
                        kernel.interpret(0, 1, &[a], &[b]).unwrap()
                    } else {
                        None
                    };
                    assert_eq!(actual, expected, "lane {index} of {n}");
                }
            }
        }
    }
}

#[test]
fn fp32_primitives_preserve_lane_guards_and_float_dataflow() {
    for op in [ElementwiseF32::ResidualAdd, ElementwiseF32::GateProduct] {
        let image = op.emit_a8xx();
        assert_eq!((image.instruction_count(), image.bytes().len()), (17, 256));
        for n in [1, 63, 64, 65, 576, 2048, 8193] {
            let range = |addr| addr..addr + u64::from(n) * 4;
            let layout = Bindings::new(n, range(LEFT), range(RIGHT), range(OUT)).unwrap();
            for g in 0..layout.groups() {
                for l in 0..GROUP_SIZE {
                    let i = g * GROUP_SIZE + l;
                    let (a, b) = match i {
                        0 => (-0f32, -0f32),
                        1 => (1., -1.),
                        2 => (f32::MAX, -0.5),
                        _ => ((i as f32 - 513.) / 91., (i % 23) as f32 / 11. - 1.),
                    };
                    let expected = match op {
                        ElementwiseF32::ResidualAdd => a + b,
                        ElementwiseF32::GateProduct => a * b,
                    };
                    let got = run_lane(
                        &image,
                        layout.constants(),
                        g,
                        l,
                        a.to_bits() as i32,
                        b.to_bits() as i32,
                    );
                    assert_eq!(got.map(|x| x as u32), (i < n).then_some(expected.to_bits()));
                }
            }
        }
    }
}

#[test]
fn layout_enforces_address_limits_and_store_isolation() {
    let check = |n, out| Bindings::new(n, 4..20, 4..20, out);
    assert_eq!(check(0, 20..36), Err(LayoutError::Length));
    assert_eq!(check(MAX_ELEMENTS + 1, 20..36), Err(LayoutError::Length));
    assert_eq!(check(4, 20..35), Err(LayoutError::Bounds));
    assert_eq!(check(4, 0..16), Err(LayoutError::Bounds));
    assert_eq!(check(4, 21..37), Err(LayoutError::Unaligned));
    assert_eq!(check(4, 16..32), Err(LayoutError::Overlap));
    assert_eq!(check(4, u64::MAX - 3..u64::MAX), Err(LayoutError::Bounds));
    assert!(check(4, 20..36).is_ok());
}

#[test]
fn offline_export_cannot_select_an_executable_gpu_target() {
    assert_eq!(
        Kernel::vector_add().compile(Target::Adreno).unwrap_err(),
        CompileError::UnsupportedTarget
    );
    for op in [Arithmetic::Mul, Arithmetic::Div] {
        assert_eq!(
            expression(op).emit_a8xx().unwrap_err(),
            CompileError::UnsupportedOperation
        );
    }
    assert_eq!(
        Kernel::new(Layout::LinearI32, vec![])
            .emit_a8xx()
            .unwrap_err(),
        CompileError::InvalidControlFlow
    );
}
