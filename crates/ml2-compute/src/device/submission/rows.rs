//! Commands for the row products of one generated token.
//!
//! All launches of a token go to the GPU in one submission. Each job waits
//! until the CPU has written its activation, which costs a few microseconds
//! where a submission per job costs 60 to 90.
use super::shader::{PRELOAD, packet, register};
use crate::device::{RowFormat, RowPart};
use crate::kernel::a8xx::rows::{BLOCK_WORDS, MAX_BLOCKS, REGISTERS, head, head_words, program};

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
    pub out_rows: usize,
}

/// Bytes the commands get at the start of `code`.
pub(super) const fn command_space(launches: usize) -> usize {
    (launches * 96 * 4).next_multiple_of(4096)
}

pub(super) fn launches(jobs: &[Vec<RowPart>]) -> usize {
    jobs.iter().flatten().map(|p| slices(p).count()).sum()
}

/// Programs of a token, for `code` after the commands.
pub(super) struct Programs {
    pub code: Vec<u8>,
    format: RowFormat,
    /// Blocks, whether it resumes, first byte, bytes.
    known: Vec<((usize, bool), usize, usize)>,
}

impl Programs {
    pub fn new(jobs: &[Vec<RowPart>], format: RowFormat) -> Self {
        let mut programs = Self {
            code: Vec::new(),
            format,
            known: Vec::new(),
        };
        for part in jobs.iter().flatten() {
            for key in slices(part).map(|(_, key)| key) {
                if programs.known.iter().all(|&(k, ..)| k != key) {
                    let image = program(format, key.0, key.1);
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
fn slices(p: &RowPart) -> impl Iterator<Item = (usize, (usize, bool))> {
    let blocks = p.cols as usize / 32;
    (0..blocks)
        .step_by(MAX_BLOCKS)
        .map(move |first| (first, (MAX_BLOCKS.min(blocks - first), first > 0)))
}

fn constants(c: &mut Vec<u32>, slot: usize, address: u64, words: usize) {
    // CP_LOAD_STATE6_FRAG from memory. Slots and counts in steps of 16 words.
    let units = (words.next_multiple_of(16) / 4) as u32;
    let kind = (slot / 4) as u32 | (1 << 14) | (2 << 16) | (0xd << 18);
    let (lo, hi) = (address as u32, (address >> 32) as u32);
    packet(c, 0x34, &[kind | (units << 22), lo, hi]);
}

/// Compute state for a program at `address`, for A7xx.
fn state(c: &mut Vec<u32>, address: u64, bytes: usize, blocks: usize) {
    let (lo, hi) = (address as u32, (address >> 32) as u32);
    let units = (bytes / 128) as u32;
    let words = head_words(blocks) + BLOCK_WORDS * blocks;
    for (first, value) in [
        (0xab02, 0),
        (0xa9be, 0),
        (0xa9c5, 0),
        (0xab00, 5),
        (0xab1f, 0x3f),
    ] {
        register(c, first, &[value]);
    }
    // Constant length in units of 16 words.
    register(c, 0xa9cd, &[0x100 | words.div_ceil(16) as u32]);
    register(c, 0xa9bb, &[0x100, units]);
    // Merged registers, one branch. 256 constant vectors.
    let control = (1 << 31) | (1 << 13) | (REGISTERS << 7);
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
    let widest = jobs.iter().flatten().map(|p| p.cols as usize / 32).max();
    let mut table = vec![0; (widest.unwrap_or(0) * BLOCK_WORDS).next_multiple_of(16)];
    let first_program = at.code + command_space(launches(jobs)) as u64;
    let mut c = Vec::new();
    let mut current = None;
    let mut out_rows = 0;
    packet(&mut c, 0x17, &[1 | (1 << 27)]);
    for (i, job) in jobs.iter().enumerate() {
        let number = i as u32 + 1;
        // CP_WAIT_REG_MEM until *go >= number. A larger value releases all.
        let (lo, hi) = (at.go as u32, (at.go >> 32) as u32);
        packet(&mut c, 0x3c, &[5 | (1 << 4), lo, hi, number, u32::MAX, 16]);
        packet(&mut c, 0x46, &[0x33]);
        let (mut rows_before, mut running) = (0, false);
        for part in job {
            let block = programs.format.block_bytes();
            let stride = part.cols as usize / 32 * block;
            for (first, key) in slices(part) {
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
                    state(&mut c, first_program + offset as u64, bytes, key.0);
                    current = Some(key);
                }
                let fixed = at.table + 4 * table.len() as u64;
                let weights = at.weights + part.offset + (8 * block * first) as u64;
                table.extend(head(
                    programs.format,
                    key.0,
                    weights,
                    at.out + 4 * rows_before,
                    part.rows,
                    stride,
                ));
                constants(&mut c, 0, fixed, head_words(key.0));
                let x = at.table + (4 * BLOCK_WORDS * first) as u64;
                constants(&mut c, head_words(key.0), x, BLOCK_WORDS * key.0);
                register(&mut c, 0xa9d4, &[1 | (63 << 2), part.rows, 0, 1, 0, 1, 0]);
                register(&mut c, 0xa9dc, &[1, 1, 1, 63 << 2]);
                packet(&mut c, 0x33, &[0, part.rows / 64, 1, 1]);
                running = true;
            }
            rows_before += u64::from(part.rows);
        }
        out_rows = out_rows.max(rows_before as usize);
        packet(&mut c, 0x26, &[]);
        packet(&mut c, 0x46, &[0x32]);
        packet(&mut c, 0x26, &[]);
        let (lo, hi) = (at.done as u32, (at.done >> 32) as u32);
        packet(&mut c, 0x3d, &[lo, hi, number]);
    }
    Token {
        commands: c,
        table,
        out_rows,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_token_waits_once_per_job_and_resumes_wide_matrices() {
        let part = |offset, rows, cols| RowPart { offset, rows, cols };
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
        let programs = Programs::new(&jobs, RowFormat::Q8);
        let t = token(&jobs, &programs, at);
        assert!(t.commands.len() * 4 <= command_space(5));
        assert_eq!(t.out_rows, 192);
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
        // 48, 80, 80 resumed and 56 resumed blocks.
        let sizes: usize = [(48, false), (80, false), (80, true), (56, true)]
            .map(|(b, r)| program(RowFormat::Q8, b, r).bytes().len())
            .iter()
            .sum();
        assert_eq!(programs.code.len(), sizes);
    }
}
