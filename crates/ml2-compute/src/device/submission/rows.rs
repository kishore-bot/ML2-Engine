//! Commands for the row products of one generated token.
//!
//! All launches of a token go to the GPU in one submission. Each job waits
//! until the CPU has written its activation, which costs a few microseconds
//! where a submission per job costs 60 to 90.
use super::Generation;
use super::shader::{PRELOAD, packet, register};
use crate::device::RowPart;
use crate::kernel::a8xx::rows::{
    Head, Shape, block_len, head_words, max_blocks, program, registers,
};

/// Where the buffers of a token are in GPU memory.
#[derive(Clone, Copy)]
pub(super) struct Place {
    pub weights: u64,
    pub code: u64,
    pub table: u64,
    pub out: u64,
    /// Written by the CPU: jobs that may run.
    pub go: u64,
    /// Written by the GPU: jobs that are done.
    pub done: u64,
}

/// Contents of the buffers. The table starts with the activation.
pub(super) struct Token {
    pub commands: Vec<u32>,
    pub table: Vec<u32>,
    /// Scores of the largest job, then what its matrices keep between slices.
    pub out_words: usize,
}

/// Bytes the commands get at the start of `code`.
pub(super) const fn command_space(launches: usize) -> usize {
    (launches * 96 * 4).next_multiple_of(4096)
}

pub(super) fn launches(jobs: &[Vec<RowPart>]) -> usize {
    jobs.iter().flatten().map(slice_count).sum()
}

fn slice_count(p: &RowPart) -> usize {
    (p.cols as usize / p.format.block_cols()).div_ceil(max_blocks(p.format))
}

/// Programs of a token, for `code` after the commands.
pub(super) struct Programs {
    generation: Generation,
    pub code: Vec<u8>,
    /// Shape, first byte, bytes.
    known: Vec<(Shape, usize, usize)>,
}

impl Programs {
    pub fn new(jobs: &[Vec<RowPart>], generation: Generation) -> Self {
        let mut programs = Self {
            generation,
            code: Vec::new(),
            known: Vec::new(),
        };
        for part in jobs.iter().flatten() {
            for key in slices(part, generation).map(|(_, key)| key) {
                if programs.known.iter().all(|&(k, ..)| k != key) {
                    let image = program(key);
                    let first = programs.code.len();
                    programs.known.push((key, first, image.bytes().len()));
                    programs.code.extend_from_slice(image.bytes());
                }
            }
        }
        programs
    }
}

/// First block of each launch of a matrix, and the program it needs.
fn slices(p: &RowPart, generation: Generation) -> impl Iterator<Item = (usize, Shape)> {
    let format = p.format;
    let blocks = p.cols as usize / format.block_cols();
    let most = max_blocks(format);
    (0..blocks).step_by(most).map(move |first| {
        let shape = Shape {
            format,
            blocks: most.min(blocks - first),
            resume: first > 0,
            last: first + most >= blocks,
            lag: generation.alu_lag(),
        };
        (first, shape)
    })
}

fn constants(c: &mut Vec<u32>, slot: usize, address: u64, words: usize) {
    // CP_LOAD_STATE6_FRAG from memory. Slots and counts in steps of 16 words.
    let units = (words.next_multiple_of(16) / 4) as u32;
    let kind = (slot / 4) as u32 | (1 << 14) | (2 << 16) | (0xd << 18);
    let (lo, hi) = (address as u32, (address >> 32) as u32);
    packet(c, 0x34, &[kind | (units << 22), lo, hi]);
}

/// Compute state for a program at `address`.
fn state(c: &mut Vec<u32>, generation: Generation, address: u64, bytes: usize, shape: Shape) {
    let (lo, hi) = (address as u32, (address >> 32) as u32);
    let units = (bytes / 128) as u32;
    let words = head_words(shape.format, shape.blocks) + block_len(shape.format) * shape.blocks;
    if generation == Generation::A7xx {
        // As in `shader::commands`. A8xx has another layout for some of them.
        for first in [0xab02, 0xa9be, 0xa9c5] {
            register(c, first, &[0]);
        }
    }
    register(c, 0xab00, &[5]);
    register(c, 0xab1f, &[0x3f]);
    // Constant length in units of 16 words.
    register(c, 0xa9cd, &[0x100 | words.div_ceil(16) as u32]);
    register(c, 0xa9bb, &[0x100, units]);
    // Merged registers, one branch. 256 constant vectors.
    let control = (1 << 31) | (1 << 13) | (registers(shape.format) << 7);
    register(c, 0xa9b0, &[control, 1 | (2 << 5), 0, 0, lo, hi]);
    register(c, 0xa9c6, &[0]);
    register(c, 0xa9c8, &[0xfcfcfcfc, 0xfcfcfcfc, 0xfcfcfcfc, 0xfc00]);
    let group_id = crate::kernel::a8xx::GROUP_X as u32;
    register(c, 0xa9c2, &[0x00fc_fc00 | group_id, 0xfc]);
    register(c, 0xa9db, &[0xfc]);
    let load = (0xd << 18) | (2 << 16) | (units.min(PRELOAD) << 22);
    packet(c, 0x34, &[load, lo, hi]);
    packet(c, 0x65, &[8]);
}

pub(super) fn token(jobs: &[Vec<RowPart>], programs: &Programs, at: Place) -> Token {
    let input = |p: &RowPart| p.cols as usize / p.format.block_cols() * block_len(p.format);
    let widest = jobs.iter().flatten().map(input).max();
    let mut table = vec![0; widest.unwrap_or(0).next_multiple_of(16)];
    let rows = |job: &Vec<RowPart>| job.iter().map(|p| p.rows as usize).sum::<usize>();
    let out_rows = jobs.iter().map(rows).max().unwrap_or(0);
    let spills = jobs.iter().flatten().any(|p| slice_count(p) > 1);
    let first_program = at.code + command_space(launches(jobs)) as u64;
    let mut c = Vec::new();
    let mut current = None;
    packet(&mut c, 0x17, &[1 | (1 << 27)]);
    for (i, job) in jobs.iter().enumerate() {
        let number = i as u32 + 1;
        // CP_WAIT_REG_MEM until *go >= number. A larger value releases all.
        let (lo, hi) = (at.go as u32, (at.go >> 32) as u32);
        packet(&mut c, 0x3c, &[5 | (1 << 4), lo, hi, number, u32::MAX, 16]);
        packet(&mut c, 0x46, &[0x33]);
        let (mut rows_before, mut running) = (0, false);
        for part in job {
            let format = part.format;
            let block = format.block_bytes();
            let lanes = part.rows / (format.group_rows() / 64) as u32;
            let out = at.out + 4 * rows_before;
            for (first, key) in slices(part, programs.generation) {
                // Also between matrices with the same program. If another app
                // takes the GPU while one launch runs and the constants of the
                // next are loaded, that next launch computes wrong rows.
                if running {
                    packet(&mut c, 0x26, &[]);
                }
                if current != Some(key)
                    && let Some(&(_, offset, bytes)) =
                        programs.known.iter().find(|&&(k, ..)| k == key)
                {
                    let address = first_program + offset as u64;
                    state(&mut c, programs.generation, address, bytes, key);
                    current = Some(key);
                }
                let fixed = at.table + 4 * table.len() as u64;
                let head = Head {
                    weights: at.weights + part.offset + (8 * block * first) as u64,
                    out,
                    spill: out + 4 * out_rows as u64,
                    lanes,
                    stride: part.cols as usize / format.block_cols() * block,
                };
                table.extend(head.words(key));
                let (words, len) = (head_words(format, key.blocks), block_len(format));
                constants(&mut c, 0, fixed, words);
                let x = at.table + (4 * len * first) as u64;
                constants(&mut c, words, x, len * key.blocks);
                register(&mut c, 0xa9d4, &[1 | (63 << 2), lanes, 0, 1, 0, 1, 0]);
                register(&mut c, 0xa9dc, &[1, 1, 1, 63 << 2]);
                packet(&mut c, 0x33, &[0, lanes / 64, 1, 1]);
                running = true;
            }
            rows_before += u64::from(part.rows);
        }
        packet(&mut c, 0x26, &[]);
        packet(&mut c, 0x46, &[0x32]);
        packet(&mut c, 0x26, &[]);
        let (lo, hi) = (at.done as u32, (at.done >> 32) as u32);
        packet(&mut c, 0x3d, &[lo, hi, number]);
    }
    Token {
        commands: c,
        table,
        out_words: out_rows * (1 + usize::from(spills)),
    }
}

#[cfg(test)]
mod tests;
