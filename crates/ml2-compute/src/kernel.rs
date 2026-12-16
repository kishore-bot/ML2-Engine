//! A bounded, straight-line integer kernel language for CPU simulation.
//! Each invocation addresses one 1D lane. The only branch exits padded lanes.
//! Both offline encoding and CPU simulation use the same register allocation.

pub mod a8xx;

const REGISTERS: usize = 8;
const VALUES: usize = 256;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Target {
    CpuSimulator,
    Adreno,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Layout {
    LinearI32,
    StridedI32(u32),
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Input {
    Left,
    Right,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Arithmetic {
    Add,
    Sub,
    Mul,
    Div,
}

/// Each u8 operand names a single-assignment i32 value. Index and length
/// are implicit u32 parameters and cannot be used as data or modified.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Op {
    GuardIndex,
    Load {
        dst: u8,
        from: Input,
    },
    Binary {
        dst: u8,
        op: Arithmetic,
        lhs: u8,
        rhs: u8,
    },
    Store {
        src: u8,
    },
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CompileError {
    UnsupportedTarget,
    UnsupportedLayout,
    UnsupportedOperation,
    InvalidControlFlow,
    UndefinedValue(u8),
    RedefinedValue(u8),
    RegisterPressure,
    OutOfBounds,
}

#[derive(Debug, Clone)]
pub struct Kernel {
    layout: Layout,
    ops: Vec<Op>,
}

#[derive(Debug, Clone, Copy)]
enum Instruction {
    ReturnIfOutside,
    Load(usize, Input),
    Add(usize, usize, usize),
    Sub(usize, usize, usize),
    Mul(usize, usize, usize),
    Store(usize),
}

#[derive(Debug, Clone)]
pub struct Program {
    code: Vec<Instruction>,
}

impl Kernel {
    pub fn new(layout: Layout, ops: Vec<Op>) -> Self {
        Self { layout, ops }
    }

    pub fn vector_add() -> Self {
        Self::new(
            Layout::LinearI32,
            vec![
                Op::GuardIndex,
                Op::Load {
                    dst: 0,
                    from: Input::Left,
                },
                Op::Load {
                    dst: 1,
                    from: Input::Right,
                },
                Op::Binary {
                    dst: 2,
                    op: Arithmetic::Add,
                    lhs: 0,
                    rhs: 1,
                },
                Op::Store { src: 2 },
            ],
        )
    }

    fn validate(&self) -> Result<(&[Op], u8), CompileError> {
        if self.layout != Layout::LinearI32 {
            return Err(CompileError::UnsupportedLayout);
        }
        let [Op::GuardIndex, body @ .., Op::Store { src }] = self.ops.as_slice() else {
            return Err(CompileError::InvalidControlFlow);
        };

        let mut defined = [false; VALUES];
        for &op in body {
            let dst = match op {
                Op::Load { dst, .. } => dst,
                Op::Binary { dst, lhs, rhs, op } => {
                    for value in [lhs, rhs] {
                        if !defined[value as usize] {
                            return Err(CompileError::UndefinedValue(value));
                        }
                    }
                    if op == Arithmetic::Div {
                        return Err(CompileError::UnsupportedOperation);
                    }
                    dst
                }
                _ => return Err(CompileError::InvalidControlFlow),
            };
            if defined[dst as usize] {
                return Err(CompileError::RedefinedValue(dst));
            }
            defined[dst as usize] = true;
        }
        if !defined[*src as usize] {
            return Err(CompileError::UndefinedValue(*src));
        }
        Ok((body, *src))
    }

    /// Reference semantics for one lane. Validate even on padded lanes.
    /// Keep every SSA value, evaluating in i64 and truncating to i32 per op.
    pub fn interpret(
        &self,
        index: u32,
        length: u32,
        left: &[i32],
        right: &[i32],
    ) -> Result<Option<i32>, CompileError> {
        let (body, src) = self.validate()?;
        if index >= length {
            return Ok(None);
        }
        let mut values = [0i32; VALUES];
        for &op in body {
            match op {
                Op::Load { dst, from } => {
                    let lane = match from {
                        Input::Left => left.get(index as usize),
                        Input::Right => right.get(index as usize),
                    };
                    values[dst as usize] = *lane.ok_or(CompileError::OutOfBounds)?;
                }
                Op::Binary { dst, op, lhs, rhs } => {
                    let a = i64::from(values[lhs as usize]);
                    let b = i64::from(values[rhs as usize]);
                    values[dst as usize] = match op {
                        Arithmetic::Add => a + b,
                        Arithmetic::Sub => a - b,
                        Arithmetic::Mul => a * b,
                        Arithmetic::Div => return Err(CompileError::UnsupportedOperation),
                    } as i32;
                }
                _ => return Err(CompileError::InvalidControlFlow),
            }
        }
        Ok(Some(values[src as usize]))
    }

    pub fn compile(&self, target: Target) -> Result<Program, CompileError> {
        if target != Target::CpuSimulator {
            return Err(CompileError::UnsupportedTarget);
        }
        self.lower().map(|code| Program { code })
    }

    fn lower(&self) -> Result<Vec<Instruction>, CompileError> {
        let (body, src) = self.validate()?;
        // An operand is read before its destination is written. A dying
        // source can donate its register. Unused destinations expire at once.
        let mut last = [0; VALUES];
        for (pc, &op) in body.iter().enumerate() {
            if let Op::Binary { lhs, rhs, .. } = op {
                last[lhs as usize] = pc;
                last[rhs as usize] = pc;
            }
        }
        last[src as usize] = body.len();

        let mut code = Vec::with_capacity(self.ops.len());
        code.push(Instruction::ReturnIfOutside);
        let mut live_until = [0; REGISTERS];
        let mut reg = [0; VALUES];
        for (pc, &op) in body.iter().enumerate() {
            let out = live_until
                .iter()
                .position(|&end| end <= pc)
                .ok_or(CompileError::RegisterPressure)?;
            let (dst, instruction) = match op {
                Op::Load { dst, from } => (dst, Instruction::Load(out, from)),
                Op::Binary { dst, op, lhs, rhs } => {
                    let a = reg[lhs as usize];
                    let b = reg[rhs as usize];
                    let inst = match op {
                        Arithmetic::Add => Instruction::Add(out, a, b),
                        Arithmetic::Sub => Instruction::Sub(out, a, b),
                        Arithmetic::Mul => Instruction::Mul(out, a, b),
                        Arithmetic::Div => return Err(CompileError::UnsupportedOperation),
                    };
                    (dst, inst)
                }
                _ => return Err(CompileError::InvalidControlFlow),
            };
            reg[dst as usize] = out;
            live_until[out] = last[dst as usize];
            code.push(instruction);
        }
        code.push(Instruction::Store(reg[src as usize]));
        Ok(code)
    }
}

impl Program {
    /// Some(value) is a store to output[index]. The runtime owns the output
    /// buffer and checks its capacity at launch. Padded lanes touch no memory.
    pub fn execute(
        &self,
        index: u32,
        length: u32,
        left: &[i32],
        right: &[i32],
    ) -> Result<Option<i32>, CompileError> {
        let mut r = [0i32; REGISTERS];
        for &inst in &self.code {
            match inst {
                Instruction::ReturnIfOutside => {
                    if index >= length {
                        return Ok(None);
                    }
                }
                Instruction::Load(dst, from) => {
                    let input = match from {
                        Input::Left => left,
                        Input::Right => right,
                    };
                    r[dst] = *input.get(index as usize).ok_or(CompileError::OutOfBounds)?;
                }
                Instruction::Add(dst, a, b) => r[dst] = r[a].wrapping_add(r[b]),
                Instruction::Sub(dst, a, b) => r[dst] = r[a].wrapping_sub(r[b]),
                Instruction::Mul(dst, a, b) => r[dst] = r[a].wrapping_mul(r[b]),
                Instruction::Store(src) => return Ok(Some(r[src])),
            }
        }
        Err(CompileError::InvalidControlFlow)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn load(dst: u8) -> Op {
        Op::Load {
            dst,
            from: Input::Left,
        }
    }
    fn math(dst: u8, op: Arithmetic, lhs: u8, rhs: u8) -> Op {
        Op::Binary { dst, op, lhs, rhs }
    }
    fn compile(ops: Vec<Op>) -> Result<Program, CompileError> {
        Kernel::new(Layout::LinearI32, ops).compile(Target::CpuSimulator)
    }

    fn rejected(k: &Kernel, error: CompileError) {
        assert_eq!(k.compile(Target::CpuSimulator).unwrap_err(), error);
        assert_eq!(k.interpret(0, 1, &[], &[]), Err(error));
        assert_eq!(k.interpret(0, 0, &[], &[]), Err(error));
    }

    #[test]
    fn source_and_bytecode_agree_across_lifetimes_and_lanes() {
        let left = [i32::MIN, -1, 0, i32::MAX, 123456789];
        let right = [-1, i32::MIN, 17, i32::MAX, -4321];
        for width in 1..=REGISTERS {
            for depth in [1, 7, 31, VALUES - width] {
                // Permute all 256 SSA names and repeatedly replace one live
                // operand, including operations that read the same value twice.
                let id = |i: usize| (255 - (i * 71 % VALUES)) as u8;
                let mut live: Vec<_> = (0..width).map(id).collect();
                let mut ops = vec![Op::GuardIndex];
                for (i, &dst) in live.iter().enumerate() {
                    let from = if i % 2 == 0 {
                        Input::Left
                    } else {
                        Input::Right
                    };
                    ops.push(Op::Load { dst, from });
                }
                for i in 0..depth {
                    let slot = i % width;
                    let op = [Arithmetic::Mul, Arithmetic::Sub, Arithmetic::Add][(i + width) % 3];
                    let dst = id(width + i);
                    ops.push(math(dst, op, live[slot], live[(i * 3 + 1) % width]));
                    live[slot] = dst;
                }
                ops.push(Op::Store {
                    src: live[(depth - 1) % width],
                });
                let k = Kernel::new(Layout::LinearI32, ops);
                let p = k.compile(Target::CpuSimulator).unwrap();
                for length in [0, 1, 5, 7, u32::MAX] {
                    for index in [0, 1, 2, 3, 4, 5, 6, u32::MAX - 1, u32::MAX] {
                        assert_eq!(
                            k.interpret(index, length, &left, &right),
                            p.execute(index, length, &left, &right),
                            "width={width} depth={depth} index={index} length={length}"
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn vector_add_stops_before_padded_loads_and_wraps() {
        let p = Kernel::vector_add().compile(Target::CpuSimulator).unwrap();
        assert_eq!(p.execute(0, 0, &[], &[]), Ok(None));
        assert_eq!(p.execute(u32::MAX, 2, &[], &[]), Ok(None));
        assert_eq!(p.execute(1, 2, &[1, i32::MAX], &[2, 1]), Ok(Some(i32::MIN)));
        assert_eq!(
            p.execute(1, 2, &[1], &[2, 1]),
            Err(CompileError::OutOfBounds)
        );
        assert_eq!(
            p.execute(1, 2, &[1, 2], &[1]),
            Err(CompileError::OutOfBounds)
        );
    }

    #[test]
    fn rejects_unverified_targets_layouts_and_operations() {
        let mut k = Kernel::vector_add();
        assert_eq!(
            k.compile(Target::Adreno).unwrap_err(),
            CompileError::UnsupportedTarget
        );
        k.layout = Layout::StridedI32(2);
        rejected(&k, CompileError::UnsupportedLayout);
        rejected(
            &Kernel::new(
                Layout::LinearI32,
                vec![
                    Op::GuardIndex,
                    load(0),
                    math(1, Arithmetic::Div, 0, 0),
                    Op::Store { src: 1 },
                ],
            ),
            CompileError::UnsupportedOperation,
        );
    }

    #[test]
    fn validation_precedes_execution() {
        let guard = Op::GuardIndex;
        let store = Op::Store { src: 0 };
        for ops in [
            vec![],
            vec![load(0), store],
            vec![guard, load(0)],
            vec![guard, guard, store],
            vec![guard, load(0), store, store],
        ] {
            rejected(
                &Kernel::new(Layout::LinearI32, ops),
                CompileError::InvalidControlFlow,
            );
        }
        rejected(
            &Kernel::new(Layout::LinearI32, vec![guard, store]),
            CompileError::UndefinedValue(0),
        );
        rejected(
            &Kernel::new(Layout::LinearI32, vec![guard, load(0), load(0), store]),
            CompileError::RedefinedValue(0),
        );
        rejected(
            &Kernel::new(
                Layout::LinearI32,
                vec![
                    guard,
                    load(0),
                    math(1, Arithmetic::Add, 0, 2),
                    load(2),
                    store,
                ],
            ),
            CompileError::UndefinedValue(2),
        );
    }

    #[test]
    fn reuses_dead_operands_and_rejects_excess_simultaneous_values() {
        let mut ops = vec![Op::GuardIndex, load(0)];
        for i in 1..=20 {
            ops.push(math(i, Arithmetic::Mul, i - 1, 0));
        }
        ops.push(math(21, Arithmetic::Sub, 20, 0));
        ops.push(Op::Store { src: 21 });
        let p = compile(ops).unwrap();
        assert_eq!(
            p.execute(0, 1, &[3], &[]),
            Ok(Some(3i32.wrapping_pow(21).wrapping_sub(3)))
        );
        let mut ops = vec![Op::GuardIndex];
        ops.extend((0..=8).map(load));
        for i in 1..=8 {
            ops.push(math(8 + i, Arithmetic::Add, 0, i));
        }
        ops.push(Op::Store { src: 16 });
        let k = Kernel::new(Layout::LinearI32, ops);
        assert_eq!(k.interpret(0, 1, &[3], &[]), Ok(Some(6)));
        assert_eq!(
            k.compile(Target::CpuSimulator).unwrap_err(),
            CompileError::RegisterPressure
        );
    }
}
