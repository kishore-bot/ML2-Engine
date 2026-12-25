//! Android ARM64 only. UAPI layouts checked in native/abi/check_kgsl.c.
use super::*;
use std::{
    cell::Cell,
    ffi::{c_int, c_void},
    fs::{File, OpenOptions},
    io,
    os::{fd::AsRawFd, unix::fs::FileTypeExt},
    ptr::{self, NonNull},
};

#[repr(C)]
struct Object {
    offset: u64,
    gpu: u64,
    bytes: u64,
    flags: u32,
    id: u32,
}

#[repr(C)]
#[derive(Default)]
struct Command {
    flags: u64,
    commands: u64,
    command_size: u32,
    command_count: u32,
    objects: u64,
    object_size: u32,
    object_count: u32,
    sync: u64,
    sync_size: u32,
    sync_count: u32,
    context: u32,
    timestamp: u32,
}

const _: () = {
    assert!(size_of::<Allocation>() == 48 && std::mem::offset_of!(Allocation, gpu) == 24);
    assert!(size_of::<Object>() == 32 && std::mem::offset_of!(Object, id) == 28);
    assert!(size_of::<Command>() == 64 && std::mem::offset_of!(Command, context) == 56);
};

unsafe extern "C" {
    fn getpagesize() -> c_int;
    fn ioctl(fd: c_int, request: c_int, ...) -> c_int;
    fn mmap(
        addr: *mut c_void,
        len: usize,
        prot: c_int,
        flags: c_int,
        fd: c_int,
        offset: i64,
    ) -> *mut c_void;
    fn munmap(addr: *mut c_void, len: usize) -> c_int;
}

fn os(stage: Stage, err: io::Error) -> SubmissionError {
    error(stage, err.raw_os_error().unwrap_or(0))
}

struct Kgsl {
    file: File,
    page: u64,
    in_flight: Cell<bool>,
}

struct Mapping {
    base: NonNull<u32>,
    len: usize,
}

pub(in crate::device) fn check(kernel: Option<ShaderCheck>) -> Result<Submission> {
    run(&open()?, kernel)
}
#[cfg(feature = "smol")]
pub(super) mod resident;
fn open() -> Result<Kgsl> {
    let file = OpenOptions::new()
        .read(true)
        .write(true)
        .open("/dev/kgsl-3d0")
        .map_err(|e| os(Stage::Open, e))?;
    if !file
        .metadata()
        .map_err(|e| os(Stage::Open, e))?
        .file_type()
        .is_char_device()
    {
        return Err(error(Stage::Open, 0));
    }
    // SAFETY: libc reports the process page size, including 16 KiB Android.
    let page = unsafe { getpagesize() };
    if !matches!(page, 4096 | 16384 | 65536) {
        return Err(error(Stage::Map, 0));
    }
    Ok(Kgsl {
        file,
        page: page as u64,
        in_flight: Cell::new(false),
    })
}

// Each call site supplies the exact repr(C) object or fixed u32 array checked
// against the LP64 ioctl number. Pointers in Command are copied synchronously.
macro_rules! request {
    ($d:expr, $stage:expr, $number:expr, $arg:ident) => {{
        let number: u32 = $number;
        assert_eq!(size_of_val(&$arg), ((number >> 16) & 0x3fff) as usize);
        // SAFETY: ioctl owns a mutable pointer to this initialized local only
        // until return. No caller can provide a request or embedded pointer.
        match unsafe { ioctl($d.file.as_raw_fd(), number as c_int, &raw mut $arg) } {
            0 => Ok(()),
            -1 => Err(os($stage, io::Error::last_os_error())),
            _ => Err(error($stage, 0)),
        }
    }};
}

pub(super) mod rows;

impl Driver for Kgsl {
    type Map = Mapping;

    fn identity(&self) -> Identity {
        crate::device::kgsl::read(&self.file)
    }
    fn page(&self) -> u64 {
        self.page
    }

    fn allocate(&self, flags: u32, size: u64) -> Result<Allocation> {
        let mut a = Allocation {
            flags,
            size,
            ..Allocation::default()
        };
        request!(self, Stage::Allocate, 0xc0300934, a)?;
        Ok(a)
    }

    fn map(&self, a: Allocation, offset: i64) -> Result<Mapping> {
        let len = a.map_size as usize;
        // SAFETY: validated id * actual page size and driver footprint, fresh
        // shared read/write mapping with no fixed address. No Rust slice aliases.
        let base = unsafe { mmap(ptr::null_mut(), len, 3, 1, self.file.as_raw_fd(), offset) };
        if base as isize == -1 {
            return Err(os(Stage::Map, io::Error::last_os_error()));
        }
        let Some(base) = NonNull::new(base.cast::<u32>()) else {
            // SAFETY: release even an unexpected successful address-zero mapping.
            unsafe {
                munmap(base, len);
            }
            return Err(error(Stage::Map, 0));
        };
        Ok(Mapping { base, len })
    }

    fn write(&self, map: &mut Mapping, words: &[u32]) {
        assert!(size_of_val(words) <= self.page as usize && self.page as usize <= map.len);
        for (i, word) in words.iter().copied().enumerate() {
            // SAFETY: owning, page-aligned live mapping before GPU submission.
            unsafe {
                map.base.as_ptr().add(i).write_volatile(word);
            }
        }
    }

    fn read(&self, map: &Mapping, words: &mut [u32]) {
        assert!(size_of_val(words) <= self.page as usize && self.page as usize <= map.len);
        // SAFETY: the successful timestamp wait precedes reads of the
        // write-combined result mapping. The GPU performs no more writes.
        unsafe {
            std::arch::asm!("dsb sy", options(nostack, preserves_flags));
            for (i, word) in words.iter_mut().enumerate() {
                *word = map.base.as_ptr().add(i).read_volatile();
            }
        }
    }

    fn create(&self) -> Result<(u32, u32)> {
        let mut args = [CONTEXT_FLAGS, 0];
        request!(self, Stage::Context, 0xc0080913, args)?;
        Ok((args[1], args[0]))
    }

    fn submit(&self, context: u32, ib: Allocation, out: Allocation, bytes: u64) -> Result<u32> {
        if bytes == 0 || bytes > ib.size || !bytes.is_multiple_of(4) {
            return Err(error(Stage::Submit, 0));
        }
        let commands = Object {
            offset: 0,
            gpu: ib.gpu,
            bytes,
            flags: 1,
            id: ib.id,
        };
        let objects = Object {
            offset: 0,
            gpu: out.gpu,
            bytes: out.size,
            flags: 8,
            id: out.id,
        };
        let mut cmd = Command {
            commands: ptr::from_ref(&commands) as u64,
            command_size: size_of::<Object>() as u32,
            command_count: 1,
            objects: ptr::from_ref(&objects) as u64,
            object_size: size_of::<Object>() as u32,
            object_count: 1,
            context,
            ..Command::default()
        };
        self.in_flight.set(true);
        // SAFETY: complete host writes to both WC mappings before publication.
        unsafe {
            std::arch::asm!("dsb sy", options(nostack, preserves_flags));
        }
        request!(self, Stage::Submit, 0xc040094a, cmd)?;
        Ok(cmd.timestamp)
    }

    fn wait(&self, context: u32, timestamp: u32, timeout_ms: u32) -> Result<()> {
        let mut args = [context, timestamp, timeout_ms];
        request!(self, Stage::Wait, 0x400c0907, args)?;
        self.in_flight.set(false);
        Ok(())
    }

    fn destroy(&self, context: u32) -> Result<()> {
        let mut id = context;
        request!(self, Stage::Cleanup, 0x40040914, id)?;
        self.in_flight.set(false);
        Ok(())
    }

    fn unmap(&self, map: Mapping) -> Result<()> {
        // SAFETY: consume the entire host mapping exactly once.
        if unsafe { munmap(map.base.as_ptr().cast(), map.len) } == 0 {
            Ok(())
        } else {
            Err(os(Stage::Cleanup, io::Error::last_os_error()))
        }
    }

    fn free(&self, id: u32) -> Result<()> {
        if self.in_flight.get() {
            // A failed wait AND failed detach make GPU lifetime uncertain.
            // Leave teardown to KGSL on close instead of recycling a live VA.
            return Err(error(Stage::Cleanup, 0));
        }
        let mut args = [id, 0];
        request!(self, Stage::Cleanup, 0xc0080935, args)
    }
}
