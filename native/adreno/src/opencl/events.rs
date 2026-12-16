//! One GPU flight owns the host memory until every command is terminal.
//! The queue can outlive a cancelled request, but no caller buffer is lent to it.
use super::{Handle, Object, Status, check, null, null_mut};
use std::cell::Cell;

pub(super) type Wait = unsafe extern "C" fn(u32, *const Handle) -> Status;
pub(super) type Query = unsafe extern "C" fn(Handle, u32, usize, Handle, *mut usize) -> Status;
const CL_EXEC_STATUS_ERROR_FOR_EVENTS_IN_WAIT_LIST: i32 = -14;
const QUEUED: u32 = 0x1280;
const START: u32 = 0x1282;
const END: u32 = 0x1283;

#[derive(Clone, Copy)]
pub(super) enum Op {
    Upload,
    Kernel,
    Read,
}
#[derive(Clone, Copy, Default)]
struct Timing {
    count: u64,
    unavailable: u64,
    queue_ns: u64,
    run_ns: u64,
}
#[derive(Default)]
pub(super) struct Profile(Cell<[Timing; 3]>);
impl Profile {
    fn record(&self, op: Op, event: Handle, query: Query) {
        let timestamp = |key| {
            let mut n = 0u64;
            // SAFETY: event is a completed, live command and n holds a cl_ulong.
            let code = unsafe {
                query(
                    event,
                    key,
                    size_of::<u64>(),
                    (&raw mut n).cast(),
                    null_mut(),
                )
            };
            (code == 0).then_some(n)
        };
        let mut totals = self.0.get();
        let t = &mut totals[op as usize];
        if let (Some(q), Some(s), Some(e)) = (timestamp(QUEUED), timestamp(START), timestamp(END))
            && q <= s
            && s <= e
        {
            t.queue_ns = t.queue_ns.saturating_add(s - q);
            t.run_ns = t.run_ns.saturating_add(e - s);
            t.count += 1;
        } else {
            t.unavailable += 1;
        }
        self.0.set(totals);
    }
}
impl Drop for Profile {
    fn drop(&mut self) {
        use std::io::Write;
        for (label, t) in ["upload", "kernel", "read"].into_iter().zip(self.0.get()) {
            let _ = writeln!(
                std::io::stderr().lock(),
                "adreno_event op={label} count={} unavailable={} queued_to_start_ns={} execution_ns={}",
                t.count,
                t.unavailable,
                t.queue_ns,
                t.run_ns
            );
        }
    }
}

pub(in crate::opencl) struct Hooks {
    pub wait: Wait,
    pub release: super::Release,
    pub query: Query,
}
pub(crate) struct Slot {
    packed: Vec<u8>,
    output: Vec<f32>,
    commands: Vec<(Op, Object)>,
    hooks: Hooks,
    tracked: bool,
    active_input: usize,
    pending_read: usize,
}
impl Slot {
    pub(super) fn new(input: usize, readback: usize, tracked: bool, hooks: Hooks) -> Self {
        Self {
            packed: vec![0; input],
            output: vec![0.; readback],
            commands: Vec::with_capacity(6),
            hooks,
            tracked: tracked || readback != 0,
            active_input: 0,
            pending_read: 0,
        }
    }
    pub(crate) fn capacity(&self) -> usize {
        self.packed.len()
    }
    pub(crate) fn bytes(&self) -> usize {
        self.packed.len() + self.output.len() * 4
    }
    pub(crate) fn pack(&mut self, n: usize) -> Result<&mut [u8], String> {
        if !self.commands.is_empty() || self.pending_read != 0 {
            return Err("GPU staging is busy".into());
        }
        let input = self.packed.get_mut(..n).ok_or("invalid GPU input extent")?;
        self.active_input = n;
        Ok(input)
    }
    pub(super) fn input(&self) -> (*const std::ffi::c_void, usize) {
        (self.packed.as_ptr().cast(), self.active_input)
    }
    pub(super) fn async_target(&mut self, rows: usize) -> Result<Handle, String> {
        if rows == 0 || self.pending_read != 0 || rows > self.output.len() {
            return Err("invalid asynchronous read extent".into());
        }
        self.pending_read = rows;
        Ok(self.output.as_mut_ptr().cast())
    }
    pub(super) fn enqueue(
        &mut self,
        op: Op,
        submit: impl FnOnce(u32, *const Handle, *mut Handle) -> Status,
    ) -> Result<(), String> {
        // Reserve before submission. No allocation is allowed between the
        // driver accepting a host pointer and recording its lifetime fence.
        if self.commands.len() >= 6 {
            return Err("too many commands in Adreno flight".into());
        }
        let mut event = null_mut();
        let (n, list) = self
            .commands
            .last()
            .map_or((0, null()), |(_, e)| (1, std::ptr::from_ref(&e.0)));
        let status = submit(
            n,
            list,
            if self.tracked {
                &raw mut event
            } else {
                null_mut()
            },
        );
        check(
            status,
            match op {
                Op::Upload => "activation",
                Op::Kernel => "dispatch",
                Op::Read => "readback",
            },
        )?;
        if self.tracked {
            if event.is_null() {
                // A broken driver accepted a pointer without a completion fence.
                self.quarantine();
                return Err("missing OpenCL completion event".into());
            }
            self.commands.push((op, Object(event, self.hooks.release)));
        }
        Ok(())
    }
    fn quarantine(&mut self) {
        // If the driver cannot prove completion, never recycle memory it may still touch.
        std::mem::forget(std::mem::take(&mut self.packed));
        std::mem::forget(std::mem::take(&mut self.output));
    }
    pub(super) fn complete(&mut self, profile: Option<&Profile>) -> Result<(), String> {
        // Commands form an explicit dependency chain. Wait on the last command
        // first so profiling normally needs only one host synchronization.
        // Draining a failed or cancelled flight also abandons any reserved read.
        self.pending_read = 0;
        let Some((_, last)) = self.commands.last() else {
            return Ok(());
        };
        // SAFETY: the slot holds all references, including the last one.
        let status = unsafe { (self.hooks.wait)(1, &last.0) };
        if status != 0 {
            // A failed consumer may have been cancelled before its producer
            // stopped. Confirm every host transfer individually on this path.
            for (_, e) in &self.commands {
                // SAFETY: one live event retained through this call.
                let code = unsafe { (self.hooks.wait)(1, &e.0) };
                if !matches!(code, 0 | CL_EXEC_STATUS_ERROR_FOR_EVENTS_IN_WAIT_LIST) {
                    self.quarantine();
                    break;
                }
            }
            self.commands.clear();
            return check(status, "Adreno completion");
        }
        if let Some(p) = profile {
            for (op, e) in &self.commands {
                p.record(*op, e.0, self.hooks.query);
            }
        }
        self.commands.clear();
        Ok(())
    }
    pub(super) fn collect(
        &mut self,
        dst: &mut [f32],
        profile: Option<&Profile>,
    ) -> Result<(), String> {
        // async_target reserves storage before submission. Only a successful
        // read enqueue gives us a fence for the bytes we are about to expose.
        if dst.is_empty()
            || self.pending_read != dst.len()
            || !matches!(self.commands.last(), Some((Op::Read, _)))
        {
            return Err("unexpected asynchronous read".into());
        }
        self.complete(profile)?;
        dst.copy_from_slice(&self.output[..dst.len()]);
        Ok(())
    }
}
impl Drop for Slot {
    fn drop(&mut self) {
        let _ = self.complete(None);
    }
}
#[cfg(test)]
mod tests {
    use super::*;
    use std::cell::RefCell;
    #[derive(Default)]
    struct State {
        waits: Vec<usize>,
        releases: Vec<usize>,
        copy: Option<(*const u8, *mut f32)>,
        fail: bool,
    }
    thread_local! {static TRACE: RefCell<State> = RefCell::default();}
    fn prepare(readback: usize, profile: bool) -> Slot {
        TRACE.with_borrow_mut(|t| *t = State::default());
        Slot::new(
            16,
            readback,
            profile,
            Hooks {
                wait,
                release,
                query,
            },
        )
    }
    unsafe extern "C" fn release(event: Handle) -> i32 {
        TRACE.with_borrow_mut(|t| t.releases.push(event as usize));
        0
    }
    unsafe extern "C" fn wait(_: u32, list: *const Handle) -> i32 {
        // SAFETY: tests retain these simulated event and transfer pointers
        // until completion, as required by a real OpenCL implementation.
        unsafe {
            TRACE.with_borrow_mut(|t| {
                t.waits.push(*list as usize);
                if t.fail {
                    return CL_EXEC_STATUS_ERROR_FOR_EVENTS_IN_WAIT_LIST;
                }
                if let Some((x, y)) = t.copy.take() {
                    *y = f32::from(*x);
                }
                0
            })
        }
    }
    unsafe extern "C" fn query(
        event: Handle,
        key: u32,
        _: usize,
        out: Handle,
        _: *mut usize,
    ) -> i32 {
        if event as usize == 1 {
            return -7;
        } // CL_PROFILING_INFO_NOT_AVAILABLE
        let stamp = match key {
            QUEUED => 4,
            START => 10,
            END => 25,
            _ => return -1,
        };
        // SAFETY: record passes a valid, aligned u64 destination.
        unsafe {
            *out.cast::<u64>() = stamp;
        }
        0
    }
    fn submit(slot: &mut Slot, op: Op, index: usize) {
        slot.enqueue(op, |n, list, out| {
            assert!(!out.is_null());
            // SAFETY: Slot provides one previous handle if n is one and
            // receives an opaque tag in the event out-parameter.
            unsafe {
                if index == 1 {
                    assert!(list.is_null());
                    assert_eq!(n, 0);
                } else {
                    assert_eq!(n, 1);
                    assert_eq!(*list as usize, index - 1);
                }
                *out = std::ptr::without_provenance_mut(index);
            }
            0
        })
        .unwrap()
    }
    #[test]
    fn readback_becomes_visible_only_after_wait_and_buffers_are_reusable() {
        let mut s = prepare(2, true);
        let p = Profile::default();
        assert_eq!(s.bytes(), 24);
        for i in [1u8, 7] {
            s.pack(8).unwrap()[0] = i;
            let x = s.input().0.cast::<u8>();
            submit(&mut s, Op::Upload, 1);
            submit(&mut s, Op::Kernel, 2);
            let y = s.async_target(1).unwrap().cast::<f32>();
            TRACE.with_borrow_mut(|t| t.copy = Some((x, y)));
            submit(&mut s, Op::Read, 3);
            assert!(s.pack(8).is_err());
            assert!(s.collect(&mut [0., 0.], Some(&p)).is_err());
            let mut output = [0.];
            s.collect(&mut output, Some(&p)).unwrap();
            assert_eq!(output, [f32::from(i)]);
            assert!(s.collect(&mut output, Some(&p)).is_err());
        }
        TRACE.with_borrow(|t| {
            assert_eq!(t.waits, [3, 3]);
            assert_eq!(t.releases, [1, 2, 3, 1, 2, 3]);
        });
        let [upload, kernel, read] = p.0.get();
        assert_eq!(upload.unavailable, 2);
        assert_eq!((kernel.count, kernel.queue_ns, kernel.run_ns), (2, 12, 30));
        assert_eq!(read.run_ns, 30);
    }
    #[test]
    fn cancellation_after_partial_enqueue_drains_owned_host_memory() {
        let mut s = prepare(2, false);
        submit(&mut s, Op::Upload, 1);
        assert!(s.enqueue(Op::Kernel, |_, _, _| -5).is_err());
        drop(s);
        TRACE.with_borrow(|t| {
            assert_eq!(t.waits, [1]);
            assert_eq!(t.releases, [1]);
        });
    }
    #[test]
    fn rejected_read_cannot_publish_stale_output() {
        let mut s = prepare(2, false);
        s.pack(8).unwrap();
        assert!(s.pack(17).is_err());
        assert_eq!(s.input().1, 8);
        submit(&mut s, Op::Upload, 1);
        submit(&mut s, Op::Kernel, 2);
        s.async_target(2).unwrap();
        assert!(s.enqueue(Op::Read, |_, _, _| -5).is_err());
        let mut out = [12., 13.];
        assert!(s.collect(&mut out, None).is_err());
        assert_eq!(out, [12., 13.]);
        assert!(s.pack(8).is_err());
        s.complete(None).unwrap();
        assert!(s.pack(8).is_ok());
        TRACE.with_borrow(|t| {
            assert_eq!(t.waits, [2]);
            assert_eq!(t.releases, [1, 2]);
        });
    }
    #[test]
    fn failed_completion_never_exposes_data() {
        let mut s = prepare(2, false);
        submit(&mut s, Op::Upload, 1);
        assert!(s.async_target(3).is_err());
        s.async_target(2).unwrap();
        submit(&mut s, Op::Read, 2);
        TRACE.with_borrow_mut(|t| t.fail = true);
        let mut out = [12., 13.];
        assert!(s.collect(&mut out, None).is_err());
        assert_eq!(out, [12., 13.]);
        TRACE.with_borrow(|t| {
            assert_eq!(t.waits, [2, 1, 2]);
            assert_eq!(t.releases, [1, 2]);
        });
    }
    #[test]
    fn no_driver_event_in_unprofiled_blocking_mode() {
        let mut s = prepare(0, false);
        assert_eq!(s.bytes(), 16);
        s.enqueue(Op::Upload, |n, list, out| {
            assert_eq!(n, 0);
            assert!(list.is_null() && out.is_null());
            0
        })
        .unwrap();
        s.complete(None).unwrap();
        TRACE.with_borrow(|t| assert!(t.waits.is_empty() && t.releases.is_empty()));
    }
    #[test]
    fn resident_chain_is_bounded_to_six_events() {
        let mut s = prepare(2, false);
        submit(&mut s, Op::Upload, 1);
        for i in 2..=5 {
            submit(&mut s, Op::Kernel, i);
        }
        submit(&mut s, Op::Read, 6);
        assert!(
            s.enqueue(Op::Kernel, |_, _, _| panic!("excess dispatch"))
                .is_err()
        );
        drop(s);
        TRACE.with_borrow(|t| assert_eq!(t.waits, [6]));
    }
}
