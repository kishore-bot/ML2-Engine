//! Closed diagnostic for the chips in `generation`. The IB and shader occupy disjoint subranges of
//! a GPU-read-only allocation. Only a second private page is GPU-writable.
use super::*;
use crate::kernel::Kernel;
use crate::kernel::a8xx::{ElementwiseF32, Image, Inference, Layout};

const IMAGE_OFFSET: usize = 512;
const L: usize = 64;
const R: usize = 192;
const O: usize = 320;
const WORDS: usize = 1024;
// Mesa saw hangs when 128 units of 128 bytes are loaded ahead on an A7xx chip.
pub(super) const PRELOAD: u32 = 127;

pub(super) struct Test {
    pub input: Vec<u32>,
    pub code: Vec<u32>,
    pub command_bytes: u64,
    expected: Vec<u32>,
    tolerance: f32,
}

impl Test {
    pub fn validate(&self, values: &[u32]) -> Result<()> {
        let end = O + self.expected.len();
        if values.len() != WORDS
            || self.input[..O] != values[..O]
            || self.input[end..] != values[end..]
            || values[O..end]
                .iter()
                .zip(&self.expected)
                .any(|(&bits, &v)| {
                    if self.tolerance == 0. {
                        return bits == GUARD || bits != v;
                    }
                    let x = f32::from_bits(bits);
                    let reference = f32::from_bits(v);
                    bits == GUARD
                        || !x.is_finite()
                        || !reference.is_finite()
                        || (x - reference).abs() > self.tolerance
                })
        {
            // The diagnostic uses synthetic data only. Report counts, never
            // addresses or buffer contents, and never retry a failed dispatch.
            #[cfg(target_os = "android")]
            if values.len() == WORDS {
                let unchanged = values[O..end].iter().filter(|&&v| v == GUARD).count();
                let exact = values[O..end]
                    .iter()
                    .zip(&self.expected)
                    .filter(|(v, e)| v == e)
                    .count();
                let outside = values
                    .iter()
                    .zip(&self.input)
                    .enumerate()
                    .filter(|(i, (v, e))| !(O..end).contains(i) && v != e)
                    .count();
                eprintln!(
                    "output_words={} untouched={unchanged} exact={exact} outside_changes={outside}",
                    self.expected.len()
                );
            }
            return Err(error(Stage::Readback, 0));
        }
        Ok(())
    }
}

fn odd(value: u32) -> u32 {
    1 ^ (value.count_ones() & 1)
}

// Private packet constructors. Counts exclude the header.
pub(super) fn register(code: &mut Vec<u32>, first: u32, payload: &[u32]) {
    let n = payload.len() as u32;
    code.push(0x4000_0000 | (odd(first) << 27) | (first << 8) | (odd(n) << 7) | n);
    code.extend_from_slice(payload);
}
pub(super) fn packet(code: &mut Vec<u32>, opcode: u32, payload: &[u32]) {
    let n = payload.len() as u32;
    code.push(0x7000_0000 | (odd(opcode) << 23) | (opcode << 16) | (odd(n) << 15) | n);
    code.extend_from_slice(payload);
}

// One or two 64-lane workgroups, no GMEM, private memory, textures or descriptors.
// Shader register definitions and PM4 references in docs/ADRENO_RUNTIME.md.
pub(super) fn commands(
    generation: Generation,
    shader: u64,
    units: u32,
    constants: [u32; 12],
    groups: u32,
) -> Vec<u32> {
    let (lo, hi) = (shader as u32, (shader >> 32) as u32);
    let mut c = Vec::new();
    packet(&mut c, 0x17, &[1 | (1 << 27)]); // BR only, concurrent binning off
    if generation == Generation::A7xx {
        packet(&mut c, 0x46, &[0x33]); // CACHE_INVALIDATE7, CPU writes since
        // State another process may have left behind.
        register(&mut c, 0xab02, &[0]); // SP_HLSQ_MODE_CNTL, no shared constants
        register(&mut c, 0xa9be, &[0]); // SP_CS_HYSTERESIS
        register(&mut c, 0xa9c5, &[0]); // SP_CS_VGS_CNTL
    }
    register(&mut c, 0xab00, &[5]); // SP_MODE_CNTL
    register(&mut c, 0xab1f, &[0x3f]); // SP_UPDATE_CNTL
    register(&mut c, 0xa9cd, &[0x101]); // four vec4 constant slots
    register(&mut c, 0xa9bb, &[0x100, units]); // CS_CONFIG, INSTR_SIZE
    // Merged registers. Reserve six full vec4 registers, r0 to r5, and one
    // branch. The encoder uses scalar slots up to 21.
    register(
        &mut c,
        0xa9b0,
        &[(1 << 31) | (1 << 13) | (6 << 7), 1, 0, 0, lo, hi],
    );
    register(&mut c, 0xa9c6, &[0]); // wave64
    register(
        &mut c,
        0xa9c8,
        &[0xfcfcfcfc, 0xfcfcfcfc, 0xfcfcfcfc, 0xfc00],
    );
    // Per-lane local ID and shared workgroup ID. No linear index register.
    let group_id = crate::kernel::a8xx::GROUP_X as u32;
    register(&mut c, 0xa9c2, &[0x00fcfc00 | group_id, 0xfc]);
    register(&mut c, 0xa9db, &[0xfc]);
    // CP_LOAD_STATE6_FRAG. Instructions in 128-byte units, constants
    // inline in groups of four words.
    let block = 0xd << 18;
    packet(
        &mut c,
        0x34,
        &[block | (2 << 16) | (units.min(PRELOAD) << 22), lo, hi],
    );
    let mut state = vec![block | (1 << 14) | (3 << 22), 0, 0];
    state.extend(constants);
    packet(&mut c, 0x34, &state);
    packet(&mut c, 0x65, &[8]); // compute
    register(&mut c, 0xa9d4, &[1 | (63 << 2), 64 * groups, 0, 1, 0, 1, 0]);
    register(&mut c, 0xa9dc, &[1, 1, 1, 63 << 2]);
    packet(&mut c, 0x33, &[0, groups, 1, 1]); // CP_EXEC_CS
    packet(&mut c, 0x26, &[]); // wait for idle
    packet(&mut c, 0x46, &[0x32]); // CACHE_FLUSH7, no event address
    packet(&mut c, 0x26, &[]);
    c
}

pub(super) fn prepare(
    generation: Generation,
    kind: ShaderCheck,
    ib: Allocation,
    out: Allocation,
) -> Result<Test> {
    let invalid = || error(Stage::Submit, 0);
    if out.size < 4096
        || ib.size < 4096
        || ib.flags & READ_ONLY == 0
        || ib.gpu.checked_add(ib.size).is_none()
        || out.gpu.checked_add(out.size).is_none()
    {
        return Err(invalid());
    }
    let mut input = vec![GUARD; WORDS];
    let mut constants = [0; 12];
    let view = |i: usize| {
        let base = out.gpu + i as u64 * 4;
        base..base + 512
    };
    let mut expected = vec![];
    let mut tolerance = 0.;
    let image = match kind {
        ShaderCheck::Vector | ShaderCheck::VectorTail | ShaderCheck::VectorGroups => {
            let n = match kind {
                ShaderCheck::Vector => 64,
                ShaderCheck::VectorTail => 63,
                _ => 127,
            };
            let kernel = Kernel::vector_add();
            let a: Vec<_> = (0..n).map(|i| i32::MAX - i as i32 * 37).collect();
            let b: Vec<_> = (0..n).map(|i| i as i32 * 97 + 5).collect();
            let mut words = Vec::new();
            for i in 0..n {
                input[L + i] = a[i] as u32;
                input[R + i] = b[i] as u32;
                let v = kernel
                    .interpret(i as u32, n as u32, &a, &b)
                    .map_err(|_| invalid())?;
                words.push(v.ok_or_else(invalid)? as u32);
            }
            let layout = Layout::new(n as u32, view(L), view(R), view(O)).map_err(|_| invalid())?;
            constants[..8].copy_from_slice(layout.constants());
            let image = kernel.emit_a8xx().map_err(|_| invalid())?;
            return pack(generation, ib, input, words, 0., &[(image, constants)]);
        }
        ShaderCheck::Attention => return attention(generation, ib, out, input),
        ShaderCheck::Residual | ShaderCheck::Gate | ShaderCheck::Tail => {
            let n = if kind == ShaderCheck::Tail { 63 } else { 64 };
            let is_mul = kind == ShaderCheck::Gate;
            for i in 0..n {
                let a = (i as f32 - 31.) * 0.25;
                let b = ((i * 13 % 23) as f32 - 10.) * 0.5;
                input[L + i] = a.to_bits();
                input[R + i] = b.to_bits();
                expected.push(if is_mul { a * b } else { a + b });
            }
            let layout = Layout::new(n as u32, view(L), view(R), view(O)).map_err(|_| invalid())?;
            constants[..8].copy_from_slice(layout.constants());
            if is_mul {
                ElementwiseF32::GateProduct
            } else {
                ElementwiseF32::ResidualAdd
            }
            .emit_a8xx()
        }
        _ => {
            let weights = [1f32, -0.5, 0.25, 2.];
            for (i, w) in weights.iter().enumerate() {
                input[R + i] = w.to_bits();
            }
            let op = match kind {
                ShaderCheck::MatVec => Inference::MatVec { scale: 0.5 },
                ShaderCheck::RmsNorm => Inference::RmsNorm { epsilon: 1e-5 },
                ShaderCheck::Softmax => Inference::Softmax,
                _ => unreachable!(),
            };
            for i in 0..4 {
                let x = [i as f32, 1.25, -1., 0.5];
                for (j, v) in x.iter().enumerate() {
                    input[L + 4 * i + j] = v.to_bits();
                }
                match op {
                    Inference::MatVec { scale } => {
                        expected
                            .push(x.iter().zip(weights).map(|(a, b)| a * b).sum::<f32>() * scale);
                    }
                    Inference::RmsNorm { epsilon } => {
                        let norm = (x.iter().map(|v| v * v).sum::<f32>() / 4. + epsilon)
                            .sqrt()
                            .recip();
                        expected.extend(x.iter().zip(weights).map(|(v, w)| v * norm * w));
                        tolerance = 1e-5;
                    }
                    Inference::Softmax => {
                        let peak = x.into_iter().fold(f32::NEG_INFINITY, f32::max);
                        let p = x.map(|v| (v - peak).exp());
                        let sum = p.iter().sum::<f32>();
                        expected.extend(p.map(|v| v / sum));
                        tolerance = 1e-5;
                    }
                }
            }
            let rhs = (kind != ShaderCheck::Softmax).then(|| view(R));
            let d = op
                .emit_a8xx(4, 4, view(L), rhs, view(O))
                .map_err(|_| invalid())?;
            constants = d.constants;
            d.image
        }
    };
    pack(
        generation,
        ib,
        input,
        expected.into_iter().map(f32::to_bits).collect(),
        tolerance,
        &[(image, constants)],
    )
}

fn pack(
    generation: Generation,
    ib: Allocation,
    input: Vec<u32>,
    expected: Vec<u32>,
    tolerance: f32,
    programs: &[(Image, [u32; 12])],
) -> Result<Test> {
    let invalid = || error(Stage::Submit, 0);
    let offset = IMAGE_OFFSET * programs.len();
    let mut code = vec![0; offset / 4];
    let mut stream = Vec::new();
    for (image, constants) in programs {
        let bytes = image.bytes();
        let base = code.len() * 4;
        if !(1..=128).contains(&constants[6])
            || bytes.is_empty()
            || !bytes.len().is_multiple_of(128)
            || bytes.len() + base > ib.size as usize
        {
            return Err(invalid());
        }
        stream.extend(commands(
            generation,
            ib.gpu + base as u64,
            (bytes.len() / 128) as u32,
            *constants,
            constants[6].div_ceil(64),
        ));
        code.extend(
            bytes
                .as_chunks::<4>()
                .0
                .iter()
                .copied()
                .map(u32::from_le_bytes),
        );
    }
    let command_bytes = stream.len() * 4;
    if command_bytes == 0 || command_bytes > offset {
        return Err(invalid());
    }
    code[..stream.len()].copy_from_slice(&stream);
    Ok(Test {
        input,
        code,
        command_bytes: command_bytes as u64,
        expected,
        tolerance,
    })
}

// One query, four visible keys and four channels. All three results stay
// on the private data page. The CPU reference only verifies final readback.
fn attention(
    generation: Generation,
    ib: Allocation,
    out: Allocation,
    mut input: Vec<u32>,
) -> Result<Test> {
    let query = [0.25f32, -1., 2., 0.5];
    let mut scores = [0f32; 4];
    let mut values = [[0f32; 4]; 4];
    for i in 0..4 {
        input[R + i] = query[i].to_bits();
        for j in 0..4 {
            let key = ((5 * i + 3 * j) % 11) as f32 * 0.25 - 1.;
            values[i][j] = ((3 * i + 7 * j) % 13) as f32 * 0.125 - 0.5;
            input[L + 4 * i + j] = key.to_bits();
            input[L + 16 + 4 * i + j] = values[i][j].to_bits();
            scores[i] += key * query[j] * 0.5;
        }
    }
    let peak = scores.into_iter().fold(f32::NEG_INFINITY, f32::max);
    let exp = scores.map(|x| (x - peak).exp());
    let total = exp.iter().sum::<f32>();
    let prob = exp.map(|x| x / total);
    let result = values.map(|row| row.iter().zip(prob).map(|(v, p)| v * p).sum::<f32>());
    let range = |i: usize, n: u64| {
        let start = out.gpu + 4 * i as u64;
        start..start + 4 * n
    };
    let mut programs = Vec::new();
    for (op, rows, left, right, dest) in [
        (Inference::MatVec { scale: 0.5 }, 4, L, Some(R), O),
        (Inference::Softmax, 1, O, None, O + 4),
        (
            Inference::MatVec { scale: 1. },
            4,
            L + 16,
            Some(O + 4),
            O + 8,
        ),
    ] {
        let d = op
            .emit_a8xx(
                rows,
                4,
                range(left, u64::from(rows) * 4),
                right.map(|i| range(i, 4)),
                range(dest, 4),
            )
            .map_err(|_| error(Stage::Submit, 0))?;
        programs.push((d.image, d.constants));
    }
    let reference = scores
        .into_iter()
        .chain(prob)
        .chain(result)
        .map(f32::to_bits)
        .collect();
    pack(generation, ib, input, reference, 1e-5, &programs)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn fixture(generation: Generation, kind: ShaderCheck) -> Test {
        let ib = Allocation {
            size: 4096,
            gpu: 0x1_0000_2000,
            flags: READ_ONLY,
            ..Default::default()
        };
        let data = Allocation {
            size: 4096,
            gpu: 0x2_0000_3000,
            ..Default::default()
        };
        prepare(generation, kind, ib, data).unwrap()
    }

    #[test]
    fn commands_end_before_images_and_dispatch_once_per_image() {
        use ShaderCheck::*;
        for (generation, kind) in [
            Vector,
            VectorTail,
            VectorGroups,
            Residual,
            Gate,
            Tail,
            MatVec,
            Softmax,
            RmsNorm,
            Attention,
        ]
        .into_iter()
        .flat_map(|kind| [(Generation::A7xx, kind), (Generation::A8xx, kind)])
        {
            let t = fixture(generation, kind);
            let mut state = vec![];
            let mut cmd = &t.code[..t.command_bytes as usize / 4];
            let stages = if kind == Attention { 3 } else { 1 };
            let groups = if kind == VectorGroups { 2 } else { 1 };
            let mut image_offset = IMAGE_OFFSET * stages;
            assert!(t.command_bytes <= image_offset as u64);
            assert!(t.code.len() * 4 <= 4096);
            let mut launches = 0;
            let mut loads = 0;
            while let Some((&h, rest)) = cmd.split_first() {
                let (count, id) = match h >> 28 {
                    4 => (h & 127, (h >> 8) & 0x7ffff),
                    7 => (h & 0x7fff, (h >> 16) & 127),
                    _ => panic!("unexpected header"),
                };
                let (data, next) = rest.split_at(count as usize);
                cmd = next;
                if h >> 28 == 4 {
                    assert_eq!((h & 0xff).count_ones() % 2, 1);
                    assert_eq!(((h >> 8) & 0xfffff).count_ones() % 2, 1);
                    assert!(
                        (0xa9b0..=0xa9df).contains(&id) && id + count <= 0xa9e0
                            || matches!((id, count), (0xab00 | 0xab02 | 0xab1f, 1))
                    );
                    if matches!(id, 0xab02 | 0xa9be | 0xa9c5) {
                        assert_eq!(data, [0]);
                        state.push(id);
                    }
                    if id == 0xa9b0 {
                        assert_eq!(&data[4..], &[0x2000 + image_offset as u32, 1]);
                    }
                    if id == 0xa9c2 {
                        assert_eq!(data, [0x00fc_fcc0, 0xfc]);
                    }
                    if id == 0xa9d4 {
                        assert_eq!(data[1], 64 * groups);
                    }
                } else {
                    assert_eq!((h & 0xffff).count_ones() % 2, 1);
                    assert_eq!(((h >> 16) & 0xff).count_ones() % 2, 1);
                    match id {
                        0x33 => {
                            assert_eq!(data, [0, groups, 1, 1]);
                            launches += 1;
                        }
                        0x34 => {
                            if loads % 2 == 0 {
                                assert_eq!(&data[1..], &[0x2000 + image_offset as u32, 1]);
                                let size = (data[0] >> 22) as usize * 128;
                                assert!(size > 0);
                                image_offset += size;
                            } else {
                                assert_eq!(count, 15);
                                assert_eq!(&data[1..3], &[0, 0]);
                                if kind == Attention {
                                    let l = [L, O, L + 16][launches];
                                    let r = [Some(R), None, Some(O + 4)][launches];
                                    let addr = |i| [0x3000 + 4 * i as u32, 2];
                                    assert_eq!(&data[3..5], &addr(l));
                                    assert_eq!(&data[5..7], &r.map_or([0, 0], addr));
                                    assert_eq!(&data[7..9], &addr(O + 4 * launches));
                                }
                            }
                            loads += 1;
                        }
                        0x46 if data == [0x33] => state.push(0x33),
                        0x46 => assert_eq!(data, [0x32]),
                        0x17 | 0x65 | 0x26 => (),
                        _ => panic!("unexpected opcode"),
                    }
                }
            }
            assert_eq!((loads, launches), (stages * 2, stages));
            assert_eq!(image_offset, t.code.len() * 4);
            // An A7xx launch sets what the last user of the GPU may have left.
            let clean = [0x33, 0xab02, 0xa9be, 0xa9c5].repeat(stages);
            assert_eq!(
                state,
                if generation == Generation::A7xx {
                    clean
                } else {
                    vec![]
                }
            );
        }
    }

    #[test]
    fn every_output_must_be_written_even_when_zero_is_expected() {
        for kind in [
            ShaderCheck::RmsNorm,
            ShaderCheck::Tail,
            ShaderCheck::VectorTail,
            ShaderCheck::Attention,
        ] {
            let t = fixture(Generation::A7xx, kind);
            let mut data = t.input.clone();
            for (i, value) in t.expected.iter().enumerate() {
                data[O + i] = *value;
            }
            t.validate(&data).unwrap();
            for i in 0..WORDS {
                let previous = data[i];
                data[i] = if i >= O && i < O + t.expected.len() {
                    GUARD
                } else {
                    !previous
                };
                assert!(t.validate(&data).is_err());
                data[i] = previous;
            }
            data[O] = f32::NAN.to_bits();
            assert!(t.validate(&data).is_err());
            assert!(t.validate(&data[..WORDS - 1]).is_err());
        }
    }
}
