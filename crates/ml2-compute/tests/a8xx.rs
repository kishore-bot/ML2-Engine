//! Independent scalar model of the small encoded instruction subset. Checks
//! dataflow and every memory access, not real wave scheduling or timing.
use ml2_compute::kernel::{
    Arithmetic, CompileError, Input, Kernel, Layout, Op, Target,
    a8xx::{GROUP_SIZE, Image, Layout as Bindings, LayoutError, MAX_ELEMENTS},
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
    let mut regs = [0u32; 32];
    regs[0] = local;
    regs[4] = group;
    let mut predicate = false;
    let mut pc = 0;
    let mut reads = 0;
    let mut output = None;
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
                6 => {
                    assert_eq!(reads, if index < constants[6] { 2 } else { 0 });
                    return output;
                }
                _ => panic!("unknown flow instruction"),
            },
            2 => {
                let x = regs[field(0, 0xffff)];
                let y = match field(16, 0xffff) {
                    n @ 0..=31 => regs[n],
                    n @ 0x1000..=0x1007 => constants[n - 0x1000],
                    n @ 0x2000..=0x201f => (n - 0x2000) as u32,
                    _ => panic!("unknown operand"),
                };
                match field(53, 63) {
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
                let origin = address.checked_sub(u64::from(index) * 4).unwrap();
                if store {
                    assert_eq!(origin, OUT);
                    assert!(output.replace(regs[field(1, 255)] as i32).is_none());
                } else {
                    reads += 1;
                    regs[dst] = match origin {
                        LEFT => a as u32,
                        RIGHT => b as u32,
                        _ => panic!("bad load address"),
                    };
                }
            }
            _ => panic!("unknown category"),
        }
        pc += 1;
    }
    panic!("missing END")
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
