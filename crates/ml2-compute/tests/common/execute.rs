fn execute_lane(
    image: &Image,
    constants: &[u32],
    group: u32,
    local: u32,
    index: u32,
    mut memory: impl FnMut(u64, Option<u32>) -> u32,
) {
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
