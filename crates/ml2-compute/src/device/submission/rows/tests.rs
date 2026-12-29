use super::*;
use crate::device::{Activation, RowFormat};
use crate::kernel::a8xx::rows::block_words;
use ml_tensor::gguf::Kind;
use ml_tensor::quant::fill::Serial;
use ml_tensor::quant::{
    HeadActivation, HeadScreen, Packed32, PackedK, Q4kMatrix, Q4kRef, Q4kTokens, Q6kMatrix,
    Q8Tokens, Ref32,
};

#[test]
fn a_token_waits_once_per_job_and_resumes_wide_matrices() {
    let part = |offset, rows, cols| RowPart {
        format: RowFormat::Q8,
        offset,
        rows,
        cols,
    };
    let jobs = vec![
        vec![part(0, 128, 1536), part(1 << 20, 64, 1536)],
        vec![part(1 << 21, 192, 6912)],
    ];
    let at = Place {
        weights: 1 << 32,
        code: 2 << 32,
        table: 3 << 32,
        out: 4 << 32,
        go: 5 << 32,
        done: (5 << 32) + 256,
    };
    assert_eq!(launches(&jobs), 5);
    let programs = Programs::new(&jobs, Generation::A7xx);
    let t = token(&jobs, &programs, at);
    assert!(t.commands.len() * 4 <= command_space(5));
    // The wide matrix may keep a second sum per row between its slices.
    assert_eq!(t.out_words, 2 * 192);
    let (mut waits, mut marks, mut groups, mut idle) = (vec![], vec![], vec![], 0);
    let mut rest = &t.commands[..];
    while let Some((&h, next)) = rest.split_first() {
        let (count, id) = match h >> 28 {
            4 => (h & 127, 0),
            7 => (h & 0x7fff, (h >> 16) & 127),
            _ => panic!("unexpected header"),
        };
        let (data, next) = next.split_at(count as usize);
        rest = next;
        match id {
            0x3c => waits.push(data[3]),
            0x3d => marks.push(data[2]),
            0x33 => groups.push(data[1]),
            0x26 => idle += 1,
            0x34 if data[0] & (1 << 14) != 0 => {
                // Constants start and end on 16 words and stay in the table.
                assert!((data[0] & 0x3fff).is_multiple_of(4));
                assert!((data[0] >> 22).is_multiple_of(4));
                let end = data[1] as usize / 4 + (data[0] >> 22) as usize * 4;
                assert!(data[2] == 3 && end <= t.table.len());
            }
            _ => {}
        }
    }
    assert_eq!((waits, marks), (vec![1, 2], vec![1, 2]));
    assert_eq!(groups, [2, 1, 3, 3, 3]);
    // Two per job, and one before each launch that follows another.
    assert_eq!(idle, 7);
    // 48 blocks, 96, 96 resumed, and 24 resumed to the end (cols = 6912 = 216 blocks).
    let sizes: usize = [
        (48, false, true),
        (96, false, false),
        (96, true, false),
        (24, true, true),
    ]
    .map(|(blocks, resume, last)| {
        let format = RowFormat::Q8;
        let image = program(Shape {
            format,
            blocks,
            resume,
            last,
            lag: 3,
        });
        image.bytes().len()
    })
    .iter()
    .sum();
    assert_eq!(programs.code.len(), sizes);
}

/// Runs the commands of a token as the GPU would, on the instructions that the
/// row programs use.
struct Machine {
    generation: Generation,
    memory: Vec<(u64, Vec<u8>)>,
    constants: Vec<u32>,
}

impl Machine {
    fn bytes(&mut self, address: u64, count: usize) -> &mut [u8] {
        let (base, data) = self
            .memory
            .iter_mut()
            .find(|(base, data)| (*base..*base + data.len() as u64).contains(&address))
            .expect("address outside every buffer");
        let first = (address - *base) as usize;
        &mut data[first..first + count]
    }

    fn word(&mut self, address: u64) -> u32 {
        u32::from_le_bytes(self.bytes(address, 4).try_into().unwrap())
    }

    fn run(&mut self, commands: &[u32]) {
        let (mut program, mut lanes) = (0, 0);
        let mut rest = commands;
        while let Some((&h, next)) = rest.split_first() {
            let registers = h >> 28 == 4;
            let count = if registers { h & 127 } else { h & 0x7fff };
            let (data, next) = next.split_at(count as usize);
            rest = next;
            let wide = |lo: u32, hi: u32| u64::from(hi) << 32 | u64::from(lo);
            match (registers, h >> 8 & 0x3ffff, h >> 16 & 127) {
                (true, 0xa9b0, _) => program = wide(data[4], data[5]),
                (true, 0xa9d4, _) => lanes = data[1],
                (true, 0xab02 | 0xa9be | 0xa9c5, _) => {
                    assert_eq!(self.generation, Generation::A7xx);
                }
                (false, _, 0x34) if data[0] & (1 << 14) != 0 => {
                    let slot = (data[0] & 0x3fff) as usize * 4;
                    for i in 0..(data[0] >> 22) as usize * 4 {
                        self.constants[slot + i] = self.word(wide(data[1], data[2]) + 4 * i as u64);
                    }
                }
                (false, _, 0x33) => {
                    assert_eq!(data[1] * 64, lanes);
                    for lane in 0..lanes {
                        self.lane(program, lane);
                    }
                }
                _ => {}
            }
        }
    }

    fn lane(&mut self, program: u64, lane: u32) {
        let mut r = [0u32; 256];
        (r[0], r[192]) = (lane % 64, lane / 64);
        // Registers whose load no instruction has waited for.
        let mut loading = [false; 256];
        // First cycle in which an ALU instruction may read a register. Loads,
        // stores and branches read it three cycles later.
        let lag = self.generation.alu_lag();
        let mut ready = [0usize; 256];
        let (mut at, mut cycle) = (0u64, 0);
        loop {
            let code = self.bytes(program + 8 * at, 8);
            let w = u64::from_le_bytes(code.try_into().unwrap());
            let bits = |first: u32, count: u32| (w >> first & ((1 << count) - 1)) as usize;
            if bits(60, 1) == 1 {
                loading = [false; 256];
            }
            let kind = bits(61, 3);
            let extra = if matches!(kind, 0 | 6) { 3 } else { 0 };
            let constants = &self.constants;
            let read = |v: usize| -> u32 {
                match v {
                    _ if v & 0x2000 != 0 => (v & 0x7ff) as u32,
                    _ if v & 0x1000 != 0 => constants[v & 0x7ff],
                    _ => {
                        assert!(!loading[v & 255], "register read before its load");
                        assert!(cycle >= ready[v & 255] + extra, "register read too early");
                        r[v & 255]
                    }
                }
            };
            let base =
                |slot: usize| u64::from(constants[slot + 1]) << 32 | u64::from(constants[slot]);
            let float = f32::from_bits;
            at += 1;
            match kind {
                0 => match bits(55, 4) {
                    0 => cycle += bits(40, 3),
                    1 if read(248) != 0 => at += bits(0, 32) as u64 - 1,
                    1 => {}
                    6 => return,
                    _ => panic!("unknown control instruction"),
                },
                1 => {
                    let src = bits(0, 8);
                    let value = match bits(50, 3) {
                        0 => {
                            let half = (read(src / 2) >> (16 * (src % 2))) as u16;
                            ml_tensor::cpu::decode_half(half.to_le_bytes())
                        }
                        5 => read(src) as i32 as f32,
                        _ => panic!("unknown conversion"),
                    };
                    r[bits(32, 8)] = value.to_bits();
                }
                2 => {
                    let [a, b] = [bits(0, 14), bits(16, 14)].map(read);
                    let [x, y] =
                        [(a, 14), (b, 30)].map(|(v, sign)| float(v ^ (bits(sign, 1) as u32) << 31));
                    r[bits(32, 8)] = match bits(53, 6) {
                        0 => (x + y).to_bits(),
                        3 => (x * y).to_bits(),
                        16 | 17 => a.wrapping_add(b),
                        18 => a.wrapping_sub(b),
                        20 => u32::from(bits(48, 3) == 3 && a >= b),
                        22 => a.min(b),
                        28 => a & b,
                        29 => a | b,
                        31 => a ^ b,
                        48 => (a & 0xff_ffff).wrapping_mul(b & 0xff_ffff),
                        54 => a << b,
                        55 => a >> b,
                        56 => (a as i32 >> b) as u32,
                        _ => panic!("unknown operation"),
                    };
                }
                3 => {
                    let [a, b, c] = [bits(0, 13), bits(47, 8), bits(16, 13)].map(read);
                    r[bits(32, 8)] = match (bits(55, 4), bits(13, 1)) {
                        (5, 0) => {
                            let part = |v: u32| (v << 8) as i32 >> 8;
                            part(a).wrapping_mul(part(b)).wrapping_add(c as i32) as u32
                        }
                        (7, 0) => {
                            let c = float(c ^ (bits(31, 1) as u32) << 31);
                            (float(a) * float(b) + c).to_bits()
                        }
                        (13, 1) => {
                            let pairs = a.to_le_bytes().into_iter().zip(b.to_le_bytes());
                            let dot: i32 =
                                pairs.map(|(a, b)| i32::from(a as i8) * i32::from(b)).sum();
                            dot.wrapping_add(c as i32) as u32
                        }
                        _ => panic!("unknown operation"),
                    };
                }
                6 if bits(54, 5) == 0 => {
                    let from = base(bits(14, 8)) + u64::from(read(bits(1, 8)));
                    let (from, dst) = (from + bits(41, 8) as u64, bits(32, 8));
                    for i in 0..bits(24, 3) {
                        let (reg, value) = if bits(49, 3) == 0 {
                            let half = self.bytes(from + 2 * i as u64, 2).try_into().unwrap();
                            let shift = 16 * ((dst + i) % 2);
                            let reg = (dst + i) / 2;
                            let half = u32::from(u16::from_le_bytes(half));
                            (reg, r[reg] & !(0xffff << shift) | half << shift)
                        } else {
                            (dst + i, self.word(from + 4 * i as u64))
                        };
                        (r[reg], loading[reg]) = (value, true);
                    }
                }
                6 if bits(54, 5) == 3 => {
                    let to = base(bits(41, 8)) + u64::from(read(bits(32, 8)));
                    let value = read(bits(1, 8)).to_le_bytes();
                    self.bytes(to + bits(14, 8) as u64, 4)
                        .copy_from_slice(&value);
                }
                _ => panic!("unknown instruction"),
            }
            if matches!(kind, 1..=3) {
                ready[bits(32, 8)] = cycle + lag;
            }
            cycle += 1;
        }
    }
}

fn noise(seed: &mut u64) -> u64 {
    *seed ^= *seed << 13;
    *seed ^= *seed >> 7;
    *seed ^= *seed << 17;
    *seed
}

/// Scores of whole rows of raw Q6_K blocks by the rule of ARM64, which rounds
/// once per block. The portable kernels follow it only there.
fn q6_scores(data: &[u8], stride: usize, x: &PackedK) -> Vec<f32> {
    data.chunks(stride)
        .map(|row| {
            let blocks = row.as_chunks::<210>().0.iter().zip(x.activation());
            blocks.fold(0f32, |acc, (b, (values, scale, ..))| {
                let total: i32 = (0..256)
                    .map(|col| {
                        let (group, at) = (col / 32, col % 32);
                        let (tile, g) = (group / 4, group % 4);
                        let low = b[64 * tile + 32 * (g % 2) + at] >> (4 * (g / 2)) & 15;
                        let high = b[128 + 32 * tile + at] >> (2 * g) & 3;
                        let scale = i32::from(b[192 + col / 16] as i8);
                        scale * (i32::from(low | high << 4) - 32) * i32::from(values[col])
                    })
                    .sum();
                let d = ml_tensor::cpu::decode_half([b[208], b[209]]);
                (d * scale).mul_add(total as f32, acc)
            })
        })
        .collect()
}

/// Every program has to give the bits of the CPU, for random weights and
/// slices of a wide matrix.
#[test]
fn programs_give_the_bits_of_the_cpu_kernels() {
    let mut seed = 0x9e37_79b9_7f4a_7c15;
    // Finite half precision scales of both signs, some of them subnormal.
    let half = |seed: &mut u64| {
        let v = noise(seed);
        ((v % 0x3000) as u16 | (v >> 20 & 0x8000) as u16).to_le_bytes()
    };
    let cols = 27 * 256;
    let mut x: Vec<f32> = (0..cols)
        .map(|_| (noise(&mut seed) >> 40) as f32 / 8_388_608. - 1.)
        .collect();
    // The largest sums a block can have.
    x[..256].fill(1.);
    let k = PackedK::new(&x).unwrap();
    let small = Packed32::new(&x).unwrap();
    let small = Q8Tokens::single(&small).unwrap();

    let mut weights = vec![0u8; 16];
    let mut want: Vec<Vec<f32>> = Vec::new();
    let mut parts = Vec::new();
    let mut tops = Vec::new();
    for (format, block, rows) in [
        (RowFormat::Q4K, 144, 128),
        (RowFormat::Q6K, 210, 64),
        (RowFormat::Q8, 34, 64),
        (RowFormat::Q4_0, 18, 64),
    ] {
        let stride = cols / format.block_cols() * block;
        let mut data: Vec<u8> = (0..rows * stride).map(|_| noise(&mut seed) as u8).collect();
        for b in data.chunks_mut(block) {
            let at: &[usize] = match format {
                RowFormat::Q4K => &[0, 2],
                RowFormat::Q6K => &[208],
                _ => &[0],
            };
            for &at in at {
                b[at..at + 2].copy_from_slice(&half(&mut seed));
            }
        }
        if format == RowFormat::Q4K {
            data[4..144].fill(255);
        }
        let mut scores = vec![0f32; rows];
        let raw = data.clone();
        let top = match format {
            RowFormat::Q6K => Some((RowFormat::Q6Top, Kind::Q6K)),
            RowFormat::Q8 => Some((RowFormat::Q8Top, Kind::Q8_0)),
            _ => None,
        };
        if let Some((format, kind)) = top {
            let screen = HeadScreen::new_with(kind, &raw, stride, &mut Serial).unwrap();
            let x = HeadActivation::new(kind, &x).unwrap();
            let mut want = vec![0f32; rows];
            let token = screen.token(&x).unwrap();
            screen.estimate(&token, 0, &mut want).unwrap();
            tops.push((format, screen.groups().1.to_vec(), want));
        }
        match format {
            RowFormat::Q4K => {
                Q4kMatrix::place(&mut data, stride, &mut Serial).unwrap();
                let x = Q4kTokens::single(&k).unwrap();
                let matrix = Q4kRef::placed(&data, stride).unwrap();
                matrix.dot_one(&x, 0, rows, |i, v| scores[i] = v).unwrap();
            }
            RowFormat::Q6K => {
                Q6kMatrix::place(&mut data, stride, &mut Serial).unwrap();
                scores = q6_scores(&raw, stride, &k);
            }
            RowFormat::Q8 => {
                Ref32::place(Kind::Q8_0, &mut data, stride, &mut Serial).unwrap();
                let matrix = Ref32::placed(Kind::Q8_0, &data, stride).unwrap();
                matrix
                    .dot_one(&small, 0, rows, |i, v| scores[i] = v)
                    .unwrap();
            }
            _ => {
                Ref32::place(Kind::Q4_0, &mut data, stride, &mut Serial).unwrap();
                let matrix = Ref32::placed(Kind::Q4_0, &data, stride).unwrap();
                matrix
                    .dot_one(&small, 0, rows, |i, v| scores[i] = v)
                    .unwrap();
            }
        }
        parts.push(RowPart {
            format,
            offset: weights.len() as u64,
            rows: rows as u32,
            cols: cols as u32,
        });
        weights.extend(data);
        weights.resize(weights.len().next_multiple_of(16), 0);
        want.push(scores);
    }
    let mut top = |(format, data, want): (RowFormat, Vec<u8>, Vec<f32>)| {
        let part = RowPart {
            format,
            offset: weights.len() as u64,
            rows: want.len() as u32,
            cols: cols as u32,
        };
        weights.extend(data);
        weights.resize(weights.len().next_multiple_of(16), 0);
        (vec![part], want)
    };
    let q8_top = top(tops.pop().unwrap());
    let q6_top = top(tops.pop().unwrap());
    let q4_0 = parts.pop().unwrap();
    let q4_0_scores = want.pop().unwrap();
    let q8 = parts.pop().unwrap();
    let q8_scores = want.pop().unwrap();

    let of_k = k
        .activation()
        .map(|(values, scale, sums, halves)| Activation::K {
            values,
            scale,
            sums,
            halves,
        });
    let of_small = small
        .blocks()
        .map(|(values, scale)| Activation::Small { values, scale });
    let of_k: Vec<_> = of_k.collect();
    let of_small: Vec<_> = of_small.collect();
    let cases = [
        ((parts, want.concat()), &of_k),
        (q6_top, &of_k),
        ((vec![q8], q8_scores), &of_small),
        ((vec![q4_0], q4_0_scores), &of_small),
        (q8_top, &of_small),
    ];
    for (((job, want), x), generation) in cases
        .iter()
        .flat_map(|case| [Generation::A7xx, Generation::A8xx].map(|g| (case, g)))
    {
        let format = job[0].format;
        let jobs = [job.clone()];
        let programs = Programs::new(&jobs, generation);
        let at = Place {
            weights: 1 << 32,
            code: 2 << 32,
            table: 3 << 32,
            out: 4 << 32,
            go: 5 << 32,
            done: (5 << 32) + 256,
        };
        let t = token(&jobs, &programs, at);
        let mut table = Vec::new();
        for &block in *x {
            block_words(format, block, &mut table);
        }
        let own = table.len();
        table.extend(&t.table[own..]);
        let mut code: Vec<u8> = vec![0; command_space(launches(&jobs))];
        code.extend(&programs.code);
        let mut machine = Machine {
            generation,
            memory: vec![
                (at.weights, weights.clone()),
                (at.code, code),
                (
                    at.table,
                    table.iter().flat_map(|w| w.to_le_bytes()).collect(),
                ),
                (at.out, vec![0; 4 * t.out_words]),
            ],
            constants: vec![0; 1024],
        };
        machine.run(&t.commands);
        for (row, want) in want.iter().enumerate() {
            let got = f32::from_bits(machine.word(at.out + 4 * row as u64));
            assert_eq!(
                got.to_bits(),
                want.to_bits(),
                "{generation:?} {format:?} {row}: {got} {want}"
            );
        }
    }
}

#[test]
fn q4_0_matches_cpu_on_edge_cases_and_shares_input_with_q8() {
    assert!(RowFormat::Q4_0.shares_input(RowFormat::Q8));
    assert!(RowFormat::Q8.shares_input(RowFormat::Q4_0));
    assert!(!RowFormat::Q4_0.shares_input(RowFormat::Q8Top));
    assert!(!RowFormat::Q8.shares_input(RowFormat::Q8Top));

    let mut seed = 0x517c_c1b7_2722_0a95u64;
    let scales: [u16; 10] = [
        0x0000, // +0.0
        0x8000, // -0.0
        0x0001, // smallest +subnormal
        0x8001, // smallest -subnormal
        0x03ff, // largest +subnormal
        0x83ff, // largest -subnormal
        0x3c00, // +1.0
        0xbc00, // -1.0
        0x3555, // normal positive
        0xb7af, // normal negative
    ];
    let nibble_bytes: [u8; 5] = [0x00, 0xff, 0x0f, 0xf0, 0x88];
    let rows = 64;
    for blocks in [1usize, 3, 96, 161, 192] {
        let cols = blocks * 32;
        // Extreme activations: all-positive, all-negative, alternating, zero, random.
        let x: Vec<f32> = (0..cols)
            .map(|i| match (i / 32) % 5 {
                0 => 1.0,
                1 => -1.0,
                2 => {
                    if i % 2 == 0 {
                        1.0
                    } else {
                        -1.0
                    }
                }
                3 => 0.0,
                _ => (noise(&mut seed) >> 40) as f32 / 8_388_608. - 1.,
            })
            .collect();
        let small = Packed32::new(&x).unwrap();
        let small = Q8Tokens::single(&small).unwrap();
        let of_small: Vec<_> = small
            .blocks()
            .map(|(values, scale)| Activation::Small { values, scale })
            .collect();

        let stride4 = blocks * 18;
        let mut data4 = vec![0u8; rows * stride4];
        for (i, b) in data4.as_chunks_mut::<18>().0.iter_mut().enumerate() {
            b[..2].copy_from_slice(&scales[i % scales.len()].to_le_bytes());
            if i % 4 < 2 {
                b[2..].fill(nibble_bytes[i % nibble_bytes.len()]);
            } else {
                b[2..].fill_with(|| noise(&mut seed) as u8);
            }
        }
        let stride8 = blocks * 34;
        let mut data8 = vec![0u8; rows * stride8];
        for (i, b) in data8.as_chunks_mut::<34>().0.iter_mut().enumerate() {
            b[..2].copy_from_slice(&scales[(i + 3) % scales.len()].to_le_bytes());
            b[2..].fill_with(|| noise(&mut seed) as u8);
        }

        Ref32::place(Kind::Q4_0, &mut data4, stride4, &mut Serial).unwrap();
        Ref32::place(Kind::Q8_0, &mut data8, stride8, &mut Serial).unwrap();
        let mut want = vec![0f32; rows * 2];
        Ref32::placed(Kind::Q4_0, &data4, stride4)
            .unwrap()
            .dot_one(&small, 0, rows, |r, v| want[r] = v)
            .unwrap();
        Ref32::placed(Kind::Q8_0, &data8, stride8)
            .unwrap()
            .dot_one(&small, 0, rows, |r, v| want[rows + r] = v)
            .unwrap();

        let mut weights = vec![0u8; 16];
        let off4 = weights.len() as u64;
        weights.extend(data4);
        weights.resize(weights.len().next_multiple_of(16), 0);
        let off8 = weights.len() as u64;
        weights.extend(data8);
        weights.resize(weights.len().next_multiple_of(16), 0);

        // Run Q4_0 and Q8 together in one job, sharing the activation table.
        let job = vec![
            RowPart {
                format: RowFormat::Q4_0,
                offset: off4,
                rows: rows as u32,
                cols: cols as u32,
            },
            RowPart {
                format: RowFormat::Q8,
                offset: off8,
                rows: rows as u32,
                cols: cols as u32,
            },
        ];
        for generation in [Generation::A7xx, Generation::A8xx] {
            let jobs = [job.clone()];
            let programs = Programs::new(&jobs, generation);
            let at = Place {
                weights: 1 << 32,
                code: 2 << 32,
                table: 3 << 32,
                out: 4 << 32,
                go: 5 << 32,
                done: (5 << 32) + 256,
            };
            let t = token(&jobs, &programs, at);
            let mut table = Vec::new();
            for &block in &of_small {
                block_words(RowFormat::Q4_0, block, &mut table);
            }
            // Verify Q4_0 and Q8 produce byte-for-byte identical activation constants.
            let mut table_q8 = Vec::new();
            for &block in &of_small {
                block_words(RowFormat::Q8, block, &mut table_q8);
            }
            assert_eq!(table, table_q8);
            let own = table.len();
            table.extend(&t.table[own..]);
            let mut code = vec![0u8; command_space(launches(&jobs))];
            code.extend(&programs.code);
            let mut machine = Machine {
                generation,
                memory: vec![
                    (at.weights, weights.clone()),
                    (at.code, code),
                    (
                        at.table,
                        table.iter().flat_map(|w| w.to_le_bytes()).collect(),
                    ),
                    (at.out, vec![0; 4 * t.out_words]),
                ],
                constants: vec![0; 1024],
            };
            machine.run(&t.commands);
            for (row, &expected) in want.iter().enumerate() {
                let got = f32::from_bits(machine.word(at.out + 4 * row as u64));
                assert_eq!(
                    got.to_bits(),
                    expected.to_bits(),
                    "{generation:?} blocks={blocks} row={row}: got={got} want={expected}"
                );
            }
        }
    }
}
