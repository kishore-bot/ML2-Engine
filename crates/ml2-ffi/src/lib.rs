//! Versioned, asynchronous CPU session ABI. See include/ml2.h.
#![deny(unsafe_op_in_unsafe_fn)]

use std::{
    collections::HashMap,
    panic::{AssertUnwindSafe, catch_unwind},
    sync::{Arc, LazyLock, Mutex},
    thread::JoinHandle,
};
mod worker;
use worker::{Job, Shared};

const OK: i32 = 0;
const AGAIN: i32 = 1;
const BUSY: i32 = 2;
const INVALID: i32 = 3;
const CLOSED: i32 = 4;
const INTERNAL: i32 = 5;
const VERSION: u32 = 1;
const BYTES: usize = 4096;
const READY: u32 = 1;
const PIECE: u32 = 2;
const FINISHED: u32 = 3;
const CANCELLED: u32 = 4;
const ERROR: u32 = 5;

#[repr(C)]
pub struct Options {
    pub size: u32,
    pub version: u32,
    pub context: u32,
    pub threads: u32,
    pub batch: u32,
}
#[repr(C)]
pub struct Request {
    pub size: u32,
    pub version: u32,
    pub mode: u32,
    pub limit: u32,
    pub request_id: u64,
}
#[repr(C)]
pub struct Event {
    pub size: u32,
    pub version: u32,
    pub request_id: u64,
    pub kind: u32,
    pub length: u32,
    pub generated: u32,
    pub prompt_tokens: u32,
    pub ended: u32,
    pub reserved: u32,
    pub elapsed_us: u64,
    pub first_token_us: u64,
    pub bytes: [u8; BYTES],
}
impl Event {
    fn new(request_id: u64, kind: u32, data: &[u8]) -> Self {
        let mut bytes = [0; BYTES];
        bytes[..data.len()].copy_from_slice(data);
        Self {
            size: size_of::<Self>() as u32,
            version: VERSION,
            request_id,
            kind,
            length: data.len() as u32,
            generated: 0,
            prompt_tokens: 0,
            ended: 0,
            reserved: 0,
            elapsed_us: 0,
            first_token_us: 0,
            bytes,
        }
    }
}

struct Owner {
    shared: Arc<Shared>,
    join: JoinHandle<()>,
}

#[derive(Default)]
struct Registry {
    last: u64,
    owners: HashMap<u64, Owner>,
}
static REGISTRY: LazyLock<Mutex<Registry>> = LazyLock::new(Mutex::default);

fn boundary(action: impl FnOnce() -> Result<(), i32>) -> i32 {
    match catch_unwind(AssertUnwindSafe(action)) {
        Ok(Ok(())) => OK,
        Ok(Err(code)) => code,
        Err(_) => INTERNAL,
    }
}
fn find(handle: u64) -> Result<Arc<Shared>, i32> {
    REGISTRY
        .lock()
        .map_err(|_| INTERNAL)?
        .owners
        .get(&handle)
        .map(|owner| owner.shared.clone())
        .ok_or(CLOSED)
}

// Read only the initialized header, never the uninitialized fields of an output.
unsafe fn check<T>(p: *const T) -> Result<(), i32> {
    if p.is_null() || !p.is_aligned() {
        return Err(INVALID);
    }
    let header = p.cast::<u32>();
    // SAFETY: the caller supplies an aligned two-word header, even for older versions.
    if unsafe { header.read() } < size_of::<T>() as u32
        || unsafe { header.add(1).read() } != VERSION
    {
        return Err(INVALID);
    }
    Ok(())
}
unsafe fn copy_text(bytes: *const u8, length: u32, max: u32) -> Result<String, i32> {
    if bytes.is_null() || !(1..=max).contains(&length) {
        return Err(INVALID);
    }
    // SAFETY: caller supplies length readable bytes for this call.
    std::str::from_utf8(unsafe { std::slice::from_raw_parts(bytes, length as usize) })
        .map(str::to_owned)
        .map_err(|_| INVALID)
}

/// Start verification on a dedicated session owner.
/// # Safety
/// Supply valid non-overlapping typed objects and length readable path bytes.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn ml2_open_v1(
    options: *const Options,
    path: *const u8,
    length: u32,
    out: *mut u64,
) -> i32 {
    boundary(|| {
        if out.is_null() || !out.is_aligned() {
            return Err(INVALID);
        }
        unsafe {
            out.write(0);
            check(options)?;
        }
        let opt = unsafe { &*options };
        let path = unsafe { copy_text(path, length, 4096)? };
        if path.contains('\0') || opt.context == 1 || opt.context > 8192 || opt.threads > 64 {
            return Err(INVALID);
        }
        let mut config = ml2_runtime::Config::default();
        if opt.context != 0 {
            config.context = opt.context as usize;
            config.batch = config.batch.min(config.context);
        }
        if opt.threads != 0 {
            config.threads = opt.threads as usize;
        }
        if opt.batch != 0 {
            config.batch = opt.batch as usize;
            if config.batch > config.context.min(128) {
                return Err(INVALID);
            }
        }
        let shared = Arc::new(Shared::new(config.context));
        let worker = shared.clone();
        let mut registry = REGISTRY.lock().map_err(|_| INTERNAL)?;
        let id = registry.last.checked_add(1).ok_or(INTERNAL)?;
        let join = std::thread::Builder::new()
            .name("ml2-session".into())
            .spawn(move || worker.run(path, config))
            .map_err(|_| INTERNAL)?;
        registry.last = id;
        registry.owners.insert(id, Owner { shared, join });
        unsafe {
            out.write(id);
        }
        Ok(())
    })
}

/// Submit a completion or chat turn.
/// # Safety
/// The request must be initialized and text readable for length bytes.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn ml2_submit_v1(
    handle: u64,
    request: *const Request,
    text: *const u8,
    length: u32,
) -> i32 {
    boundary(|| {
        let shared = find(handle)?;
        unsafe {
            check(request)?;
        }
        let r = unsafe { &*request };
        if r.mode > 1 || r.limit == 0 || r.limit as usize >= shared.context || r.request_id == 0 {
            return Err(INVALID);
        }
        let text = unsafe { copy_text(text, length, 1 << 20)? };
        if r.mode != 0 && text.trim().is_empty() {
            return Err(INVALID);
        }
        shared.submit(Job {
            id: r.request_id,
            mode: r.mode,
            limit: r.limit as usize,
            text,
        })
    })
}

/// Copy one event without waiting for inference.
/// # Safety
/// The caller must initialize size and version and provide writable event storage.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn ml2_poll_v1(handle: u64, event: *mut Event) -> i32 {
    boundary(|| {
        unsafe {
            check(event)?;
        }
        let next = find(handle)?.poll()?;
        unsafe {
            event.write(next);
        }
        Ok(())
    })
}

#[unsafe(no_mangle)]
pub extern "C" fn ml2_cancel_v1(handle: u64, request_id: u64) -> i32 {
    boundary(|| find(handle)?.cancel(request_id))
}
#[unsafe(no_mangle)]
pub extern "C" fn ml2_trim_v1(handle: u64) -> i32 {
    boundary(|| find(handle)?.trim())
}
#[unsafe(no_mangle)]
pub extern "C" fn ml2_close_v1(handle: u64) -> i32 {
    boundary(|| {
        let owner = REGISTRY
            .lock()
            .map_err(|_| INTERNAL)?
            .owners
            .remove(&handle)
            .ok_or(CLOSED)?;
        owner.shared.shutdown();
        owner.join.join().map_err(|_| INTERNAL)
    })
}

#[cfg(test)]
mod tests;
