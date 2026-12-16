//! Experimental A8xx offline encoder. No KGSL submission or CPU execution API.
//! Layout sources and assumed dispatch state are recorded in docs/PHASE_66.md.
use super::{CompileError, Input, Instruction, Kernel};
use std::ops::Range;

pub const GROUP_SIZE: u32 = 64;
// The byte offset is a 32-bit register. Keep it nonnegative even if sign-extended.
pub const MAX_ELEMENTS: u32 = 1 << 29;

/// Proposed 1D dispatch state. Addresses describe byte ranges in a synthetic
/// GPU address space. This does not establish device mappings or permissions.
#[derive(Debug, PartialEq, Eq)]
pub struct Layout {
    groups: u32,
    constants: [u32; 8],
}

#[derive(Debug, PartialEq, Eq)]
pub enum LayoutError {
    Length,
    Unaligned,
    Bounds,
    Overlap,
}

impl Layout {
    pub fn new(
        length: u32,
        left: Range<u64>,
        right: Range<u64>,
        output: Range<u64>,
    ) -> Result<Self, LayoutError> {
        if !(1..=MAX_ELEMENTS).contains(&length) {
            return Err(LayoutError::Length);
        }
        let bytes = u64::from(length) * 4;
        let mut constants = [0; 8];
        for (i, range) in [&left, &right, &output].into_iter().enumerate() {
            if range.start % 4 != 0 {
                return Err(LayoutError::Unaligned);
            }
            if range.start == 0 || range.end.saturating_sub(range.start) < bytes {
                return Err(LayoutError::Bounds);
            }
            constants[2 * i] = range.start as u32;
            constants[2 * i + 1] = (range.start >> 32) as u32;
        }
        if [&left, &right]
            .iter()
            .any(|r| r.start.abs_diff(output.start) < bytes)
        {
            return Err(LayoutError::Overlap);
        }
        constants[6] = length;
        Ok(Self {
            groups: length.div_ceil(GROUP_SIZE),
            constants,
        })
    }

    pub fn groups(&self) -> u32 {
        self.groups
    }

    /// c0.xy, c0.zw and c1.xy hold little-endian base pairs. c1.z is length.
    pub fn constants(&self) -> &[u32; 8] {
        &self.constants
    }
}

/// Little-endian instructions including final alignment NOPs. A shader alone
/// does not set up the system registers, constants, or a dispatch packet.
#[derive(Debug)]
pub struct Image {
    bytes: Vec<u8>,
    instruction_count: usize,
}

impl Image {
    pub fn bytes(&self) -> &[u8] {
        &self.bytes
    }

    /// Includes END, excludes alignment padding.
    pub fn instruction_count(&self) -> usize {
        self.instruction_count
    }
}

// Registers are numbered by scalar component. r0.xyz and r1.xyz are reserved
// for the local invocation ID and workgroup ID. r2 holds address calculations.
const LOCAL_X: u64 = 0;
const GROUP_X: u64 = 4;
const GROUP_BASE: u64 = 8;
const INDEX: u64 = 9;
const OFFSET: u64 = 10;
const PREDICATE: u64 = 62 * 4;
const LENGTH: u64 = 0x1000 | 6; // c1.z
const IMMEDIATE: u64 = 0x2000;

const SS: u64 = 1 << 44;
const SY: u64 = 1 << 60;
const JP: u64 = 1 << 59;
const EOLM: u64 = 1 << 32;
const EOGM: u64 = 1 << 33;
const BRANCH_P0_X: u64 = 1 << 55;
const END: u64 = 6 << 55;
// Repeat counts exclude the first NOP.
const ALU_DELAY: u64 = 2 << 40;
const NON_ALU_DELAY: u64 = 5 << 40;

const ADD: u64 = 16;
const SUB: u64 = 18;
const CMP: u64 = 20;
const SHL: u64 = 54;
const GE: u64 = 3 << 48;

fn alu(op: u64, dst: u64, a: u64, b: u64) -> u64 {
    (2 << 61) | (op << 53) | (1 << 52) | (dst << 32) | (b << 16) | a
}

fn temp(slot: usize) -> u64 {
    12 + slot as u64
}

// One u32, base from a pair of constant registers, byte offset from r2.z.
const GLOBAL: u64 = (6 << 61) | (3 << 49) | (1 << 24) | (1 << 23) | (1 << 13);
fn load(dst: usize, input: Input) -> u64 {
    let base = match input {
        Input::Left => 0,  // c0.xy
        Input::Right => 2, // c0.zw
    };
    GLOBAL | (temp(dst) << 32) | (1 << 22) | (base << 14) | (OFFSET << 1) | 1
}

fn store(src: usize) -> u64 {
    let base = 4; // c1.xy
    GLOBAL | (3 << 54) | (1 << 52) | (base << 41) | (1 << 40) | (OFFSET << 32) | (temp(src) << 1)
}

impl Kernel {
    /// Emit a candidate A8xx binary offline. Restrict memory operations to two
    /// initial loads, followed by integer add/subtract and one guarded store.
    pub fn emit_a8xx(&self) -> Result<Image, CompileError> {
        use Instruction::*;
        let code = self.lower()?;
        let [
            ReturnIfOutside,
            Load(x, a),
            Load(y, b),
            ops @ ..,
            Store(result),
        ] = code.as_slice()
        else {
            return Err(CompileError::UnsupportedOperation);
        };
        if x == y || ops.is_empty() {
            return Err(CompileError::UnsupportedOperation);
        }

        let mut words = vec![
            alu(
                SHL,
                GROUP_BASE,
                GROUP_X,
                IMMEDIATE | u64::from(GROUP_SIZE.ilog2()),
            ),
            ALU_DELAY,
            alu(ADD, INDEX, GROUP_BASE, LOCAL_X),
            ALU_DELAY,
            alu(CMP, PREDICATE, INDEX, LENGTH) | GE,
            NON_ALU_DELAY,
        ];
        let branch = words.len();
        words.extend([
            BRANCH_P0_X,
            alu(SHL, OFFSET, INDEX, IMMEDIATE | 2),
            NON_ALU_DELAY,
            load(*x, *a),
            load(*y, *b),
        ]);
        for (i, &op) in ops.iter().enumerate() {
            let (opcode, dst, lhs, rhs) = match op {
                Add(dst, lhs, rhs) => (ADD, dst, lhs, rhs),
                Sub(dst, lhs, rhs) => (SUB, dst, lhs, rhs),
                _ => return Err(CompileError::UnsupportedOperation),
            };
            let wait = if i == 0 { SY | SS } else { 0 };
            words.push(alu(opcode, temp(dst), temp(lhs), temp(rhs)) | wait);
            words.push(if i + 1 == ops.len() {
                NON_ALU_DELAY
            } else {
                ALU_DELAY
            });
        }
        words.extend([store(*result), SY | SS]);
        // The displacement counts instructions from the branch itself.
        let join = words.len();
        words[branch] |= (join - branch) as u64;
        words.extend([JP | EOLM | EOGM, END]);
        let instruction_count = words.len();
        words.resize(instruction_count.next_multiple_of(16), 0);
        Ok(Image {
            bytes: words.into_iter().flat_map(u64::to_le_bytes).collect(),
            instruction_count,
        })
    }
}
