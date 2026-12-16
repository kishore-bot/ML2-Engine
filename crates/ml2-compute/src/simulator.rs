//! Deterministic CPU reference queue. Waiting drives execution on the caller.
//! A single FIFO gives all simulated streams a consistent submission order.
use crate::kernel::{CompileError, Program};
use std::{
    cell::{Cell, RefCell},
    collections::VecDeque,
    rc::Rc,
    sync::{
        Arc,
        atomic::{AtomicBool, Ordering},
    },
};

#[derive(Debug, Copy, Clone, PartialEq, Eq)]
pub enum Error {
    BadShape,
    Bounds,
    AliasedOutput,
    ForeignResource,
    Budget,
    Busy,
    QueueFull,
    DependencyFailed,
    Cancelled,
    Kernel(CompileError),
}

type Result<T> = std::result::Result<T, Error>;
const QUEUE_LIMIT: usize = 64;

struct Budget {
    limit: usize,
    used: Cell<usize>,
}

struct Storage<T> {
    owner: Rc<Budget>,
    values: RefCell<Vec<T>>,
    pending: Cell<usize>,
}

impl<T> Drop for Storage<T> {
    fn drop(&mut self) {
        let bytes = self.values.get_mut().capacity() * size_of::<T>();
        self.owner.used.set(self.owner.used.get() - bytes);
    }
}

/// Views retain their allocation. A queued command holds its own views.
#[derive(Clone)]
pub struct Buffer<T> {
    storage: Rc<Storage<T>>,
    start: usize,
    len: usize,
}

impl<T: Copy> Buffer<T> {
    pub fn view(&self, offset: usize, len: usize) -> Result<Self> {
        if len == 0 || offset > self.len || len > self.len - offset {
            return Err(Error::Bounds);
        }
        Ok(Self {
            storage: self.storage.clone(),
            start: self.start + offset,
            len,
        })
    }
    fn range(&self) -> std::ops::Range<usize> {
        self.start..self.start + self.len
    }
    fn check_transfer(&self, len: usize) -> Result<()> {
        if len != self.len {
            return Err(Error::Bounds);
        }
        if self.storage.pending.get() != 0 {
            return Err(Error::Busy);
        }
        Ok(())
    }
    pub fn write(&self, source: &[T]) -> Result<()> {
        self.check_transfer(source.len())?;
        self.storage.values.borrow_mut()[self.range()].copy_from_slice(source);
        Ok(())
    }
    pub fn read(&self, output: &mut [T]) -> Result<()> {
        self.check_transfer(output.len())?;
        output.copy_from_slice(&self.storage.values.borrow()[self.range()]);
        Ok(())
    }
}

pub struct Stream {
    owner: Rc<Budget>,
    last: Option<Event>,
}

#[derive(Clone)]
pub struct Event {
    owner: Rc<Budget>,
    result: Rc<Cell<Option<Result<()>>>>,
    cancel: Arc<AtomicBool>,
}

impl Event {
    pub fn poll(&self) -> Option<Result<()>> {
        self.result.get()
    }
    /// This flag may also be set from another thread during execution.
    pub fn cancellation(&self) -> Arc<AtomicBool> {
        self.cancel.clone()
    }
}

#[derive(Clone, Copy)]
pub struct Launch {
    pub length: u32,
    pub group_size: u32,
}

impl Launch {
    fn padded(self) -> Result<u32> {
        if self.length == 0 || !(1..=256).contains(&self.group_size) {
            return Err(Error::BadShape);
        }
        self.length
            .checked_next_multiple_of(self.group_size)
            .ok_or(Error::BadShape)
    }
}

pub struct Arguments {
    pub left: Buffer<i32>,
    pub right: Buffer<i32>,
    pub output: Buffer<i32>,
}

impl Arguments {
    fn buffers(&self) -> [&Buffer<i32>; 3] {
        [&self.left, &self.right, &self.output]
    }
}

struct Command {
    program: Program,
    args: Arguments,
    shape: Launch,
    staged: Buffer<i32>,
    dependencies: Vec<Event>,
    done: Event,
}

impl Command {
    fn execute(&self) -> Result<()> {
        if self
            .dependencies
            .iter()
            .any(|dep| dep.poll() != Some(Ok(())))
        {
            return Err(Error::DependencyFailed);
        }
        let args = &self.args;
        let left = args.left.storage.values.borrow();
        let right = args.right.storage.values.borrow();
        let mut staged = self.staged.storage.values.borrow_mut();
        for i in 0..self.shape.padded()? {
            if i.is_multiple_of(self.shape.group_size) && self.done.cancel.load(Ordering::Relaxed) {
                return Err(Error::Cancelled);
            }
            let value = self
                .program
                .execute(
                    i,
                    self.shape.length,
                    &left[args.left.range()],
                    &right[args.right.range()],
                )
                .map_err(Error::Kernel)?;
            match (staged.get_mut(i as usize), value) {
                (Some(slot), Some(value)) => *slot = value,
                (None, None) => (),
                _ => return Err(Error::Bounds),
            }
        }
        if self.done.cancel.load(Ordering::Relaxed) {
            return Err(Error::Cancelled);
        }
        // Commit only after all lanes and guards succeeded.
        let mut output = args.output.storage.values.borrow_mut();
        output[args.output.start..args.output.start + staged.len()].copy_from_slice(&staged);
        Ok(())
    }
}

impl Drop for Command {
    fn drop(&mut self) {
        for b in self.args.buffers() {
            b.storage.pending.set(b.storage.pending.get() - 1);
        }
        if self.done.poll().is_none() {
            self.done.result.set(Some(Err(Error::Cancelled)));
        }
    }
}

pub struct CpuSimulator {
    owner: Rc<Budget>,
    queue: VecDeque<Command>,
}

impl CpuSimulator {
    pub fn new(memory_bytes: usize) -> Self {
        Self {
            owner: Rc::new(Budget {
                limit: memory_bytes,
                used: Cell::new(0),
            }),
            queue: VecDeque::new(),
        }
    }
    pub fn allocated_bytes(&self) -> usize {
        self.owner.used.get()
    }
    pub fn stream(&self) -> Stream {
        Stream {
            owner: self.owner.clone(),
            last: None,
        }
    }
    pub fn allocate<T: Copy + Default>(&self, len: usize) -> Result<Buffer<T>> {
        let remaining = self.owner.limit - self.allocated_bytes();
        if len == 0 || size_of::<T>() == 0 {
            return Err(Error::BadShape);
        }
        if len > remaining / size_of::<T>() {
            return Err(Error::Budget);
        }
        let mut values = Vec::new();
        values.try_reserve_exact(len).map_err(|_| Error::Budget)?;
        let bytes = values.capacity() * size_of::<T>();
        if bytes > remaining {
            return Err(Error::Budget);
        }
        // Default can call back into this simulator. Charge the allocation
        // before running user code and let Storage roll it back on unwind.
        self.owner.used.set(self.allocated_bytes() + bytes);
        let mut storage = Storage {
            owner: self.owner.clone(),
            values: RefCell::new(values),
            pending: Cell::new(0),
        };
        storage.values.get_mut().resize(len, T::default());
        Ok(Buffer {
            storage: Rc::new(storage),
            start: 0,
            len,
        })
    }

    /// At most 64 explicit dependencies, all previously issued here.
    /// Unfinished work in the same stream is an implicit dependency.
    /// After a failure completes, new work can retry on the same stream.
    pub fn submit(
        &mut self,
        stream: &mut Stream,
        program: &Program,
        shape: Launch,
        args: Arguments,
        after: &[Event],
    ) -> Result<Event> {
        shape.padded()?;
        if self.queue.len() >= QUEUE_LIMIT || after.len() > QUEUE_LIMIT {
            return Err(Error::QueueFull);
        }
        if !Rc::ptr_eq(&self.owner, &stream.owner)
            || after.iter().any(|e| !Rc::ptr_eq(&self.owner, &e.owner))
            || args
                .buffers()
                .iter()
                .any(|b| !Rc::ptr_eq(&self.owner, &b.storage.owner))
        {
            return Err(Error::ForeignResource);
        }
        if args.buffers().iter().any(|b| b.len < shape.length as usize) {
            return Err(Error::Bounds);
        }
        if [&args.left, &args.right]
            .iter()
            .any(|b| Rc::ptr_eq(&b.storage, &args.output.storage))
        {
            return Err(Error::AliasedOutput);
        }
        let staged = self.allocate(shape.length as usize)?;
        // A completed failure must still propagate. Successful events need
        // no retention and the pending stream tail may be listed explicitly.
        let mut dependencies: Vec<_> = after
            .iter()
            .filter(|event| event.poll() != Some(Ok(())))
            .cloned()
            .collect();
        if let Some(last) = &stream.last
            && last.poll().is_none()
            && !dependencies
                .iter()
                .any(|e| Rc::ptr_eq(&e.result, &last.result))
        {
            dependencies.push(last.clone());
        }
        let done = Event {
            owner: self.owner.clone(),
            result: Rc::new(Cell::new(None)),
            cancel: Arc::new(AtomicBool::new(false)),
        };
        for b in args.buffers() {
            b.storage.pending.set(b.storage.pending.get() + 1);
        }
        self.queue.push_back(Command {
            program: program.clone(),
            shape,
            args,
            staged,
            dependencies,
            done: done.clone(),
        });
        stream.last = Some(done.clone());
        Ok(done)
    }

    pub fn wait(&mut self, event: &Event) -> Result<()> {
        if !Rc::ptr_eq(&self.owner, &event.owner) {
            return Err(Error::ForeignResource);
        }
        loop {
            if let Some(outcome) = event.poll() {
                return outcome;
            }
            let job = self.queue.pop_front().ok_or(Error::ForeignResource)?;
            job.done.result.set(Some(job.execute()));
        }
    }
}
