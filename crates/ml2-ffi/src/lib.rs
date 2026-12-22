//! Versioned, asynchronous CPU session ABI. See include/ml2.h.
#![deny(unsafe_op_in_unsafe_fn)]

use std::{
    collections::HashMap,
    panic::{AssertUnwindSafe, catch_unwind},
    sync::{Arc, LazyLock, Mutex},
    thread::JoinHandle,
};
mod worker;
use worker::{Chat, HostCondition, Job, Shared, Task};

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
const CALIBRATED: u32 = 6;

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
pub struct Condition {
    pub size: u32,
    pub version: u32,
    /// Android levels 0..=6, or -1 to let the library read AThermal.
    pub thermal_status: i32,
    /// 0 or 1, from the host's power manager.
    pub power_saver: u32,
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

#[repr(C)]
pub struct GpuProbe {
    pub size: u32,
    pub version: u32,
    pub access: u32,
    pub os_error: i32,
    pub label_length: u32,
    pub label: [u8; 96],
    pub info_error: i32,
    pub version_error: i32,
    pub device_id: u32,
    pub chip_id: u32,
    pub compatibility: [u32; 4],
}

/// Probe the calling process without changing inference routing.
/// # Safety
/// Provide a writable GpuProbe with size and version initialized.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn ml2_gpu_probe_v1(out: *mut GpuProbe) -> i32 {
    boundary(|| {
        unsafe {
            check(out)?;
        }
        let probe = ml2_compute::device::probe();
        let bytes = probe.model_label.as_deref().unwrap_or("").as_bytes();
        let mut label = [0; 96];
        label[..bytes.len()].copy_from_slice(bytes);
        let mut result = GpuProbe {
            size: size_of::<GpuProbe>() as u32,
            version: VERSION,
            access: probe.access as u32,
            os_error: probe.os_error.unwrap_or(0),
            label_length: bytes.len() as u32,
            label,
            info_error: 0,
            version_error: 0,
            device_id: 0,
            chip_id: 0,
            compatibility: [0; 4],
        };
        if let Some(identity) = probe.identity {
            match identity.info {
                Ok(info) => {
                    result.device_id = info.device_id;
                    result.chip_id = info.chip_id;
                }
                Err(e) => result.info_error = e,
            }
            match identity.compatibility {
                Ok(version) => result.compatibility = version,
                Err(e) => result.version_error = e,
            }
        }
        unsafe {
            out.write(result);
        }
        Ok(())
    })
}

#[repr(C)]
pub struct GpuSubmission {
    pub size: u32,
    pub version: u32,
    pub stage: u32,
    pub os_error: i32,
    pub chip_id: u32,
    pub timestamp: u32,
}

/// Explicitly test one command-processor write independently of model routing.
/// # Safety
/// Provide a writable GpuSubmission with size and version initialized.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn ml2_gpu_check_submission_v1(out: *mut GpuSubmission) -> i32 {
    boundary(|| {
        unsafe {
            check(out)?;
        }
        let (stage, os_error, chip_id, timestamp) = match ml2_compute::device::check_submission() {
            Ok(s) => (0, 0, s.chip_id, s.timestamp),
            Err(e) => (e.stage as u32, e.errno, 0, 0),
        };
        unsafe {
            out.write(GpuSubmission {
                size: size_of::<GpuSubmission>() as u32,
                version: VERSION,
                stage,
                os_error,
                chip_id,
                timestamp,
            });
        }
        Ok(())
    })
}

// Copy a host condition after validating its header and ranges.
unsafe fn read_condition(p: *const Condition) -> Result<HostCondition, i32> {
    unsafe {
        check(p)?;
    }
    let c = unsafe { &*p };
    if !(-1..=6).contains(&c.thermal_status) || c.power_saver > 1 {
        return Err(INVALID);
    }
    Ok(HostCondition {
        thermal_status: (c.thermal_status >= 0).then_some(c.thermal_status),
        power_saver: c.power_saver == 1,
    })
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
    boundary(|| unsafe { open(options, None, path, length, out) })
}

/// Open under a device condition. The load fails with an ERROR event if the
/// condition refuses the model. The condition also applies to later requests.
/// # Safety
/// As ml2_open_v1, with an initialized condition.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn ml2_open_v2(
    options: *const Options,
    condition: *const Condition,
    path: *const u8,
    length: u32,
    out: *mut u64,
) -> i32 {
    boundary(|| unsafe {
        if !out.is_null() && out.is_aligned() {
            out.write(0);
        }
        let condition = read_condition(condition)?;
        open(options, Some(condition), path, length, out)
    })
}

/// Replace the device condition. It takes effect when the next queued request
/// starts and never raises the width above the value given at open.
/// # Safety
/// Provide an initialized condition.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn ml2_set_condition_v1(handle: u64, condition: *const Condition) -> i32 {
    boundary(|| {
        let condition = unsafe { read_condition(condition)? };
        find(handle)?.set_condition(condition)
    })
}

/// Turn prompt-prefix reuse on (1) or off (0, the default). It takes effect
/// when the next queued request starts.
#[unsafe(no_mangle)]
pub extern "C" fn ml2_set_prefix_reuse_v1(handle: u64, enabled: u32) -> i32 {
    boundary(|| {
        if enabled > 1 {
            return Err(INVALID);
        }
        find(handle)?.set_prefix_reuse(enabled == 1)
    })
}

unsafe fn open(
    options: *const Options,
    condition: Option<HostCondition>,
    path: *const u8,
    length: u32,
    out: *mut u64,
) -> Result<(), i32> {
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
    if let Some(condition) = condition {
        shared.set_condition(condition)?;
    }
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
    boundary(|| unsafe { submit(handle, request, text, length, Task::Generate) })
}

/// Opt in to kernel calibration on a representative prompt. It runs on the
/// session worker, occupies the session like a request and ends with one
/// CALIBRATED, CANCELLED or ERROR event. request.limit must be in 2..=32.
/// # Safety
/// As ml2_submit_v1.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn ml2_calibrate_v1(
    handle: u64,
    request: *const Request,
    text: *const u8,
    length: u32,
) -> i32 {
    boundary(|| unsafe { submit(handle, request, text, length, Task::Calibrate) })
}

/// Make the shared start of later prompts ready, such as a system prompt, from
/// the file at `path` or by evaluating `text` and writing that file. It turns
/// prompt-prefix reuse on, occupies the session like a request and ends with
/// FINISHED, CANCELLED or ERROR. FINISHED has the tokens later requests can
/// skip in prompt_tokens, 0 if none, and `ended` 1 if the file held them.
/// # Safety
/// As ml2_submit_v1, with the same rules for the path bytes.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn ml2_prepare_prefix_v1(
    handle: u64,
    request: *const Request,
    text: *const u8,
    length: u32,
    path: *const u8,
    path_length: u32,
) -> i32 {
    boundary(|| unsafe {
        let path = copy_text(path, path_length, 4096)?;
        if path.is_empty() || path.contains('\0') {
            return Err(INVALID);
        }
        submit(handle, request, text, length, Task::Prefix(path))
    })
}

/// Multi-turn chat on one session. request.mode picks the action: 0 starts an
/// empty conversation, 1 ends it, and 2 sends `text` as the next user message
/// with request.limit as the reply budget. Starting and ending ignore text and
/// limit. Each action occupies the session like a request and ends with
/// FINISHED, CANCELLED or ERROR. A turn's FINISHED has generated, ended and
/// prompt_tokens (the whole transcript this turn evaluated). A turn that would
/// not fit the context is an ERROR and leaves the transcript unchanged.
/// # Safety
/// As ml2_submit_v1. For modes 0 and 1, text may be null with length 0.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn ml2_conversation_v1(
    handle: u64,
    request: *const Request,
    text: *const u8,
    length: u32,
) -> i32 {
    boundary(|| unsafe { conversation(handle, request, text, length) })
}

unsafe fn conversation(
    handle: u64,
    request: *const Request,
    text: *const u8,
    length: u32,
) -> Result<(), i32> {
    let shared = find(handle)?;
    unsafe {
        check(request)?;
    }
    let r = unsafe { &*request };
    if r.request_id == 0 {
        return Err(INVALID);
    }
    let (action, limit, text) = match r.mode {
        0 => (Chat::Begin, 0, String::new()),
        1 => (Chat::End, 0, String::new()),
        2 => {
            if r.limit == 0 || r.limit as usize >= shared.context {
                return Err(INVALID);
            }
            let text = unsafe { copy_text(text, length, 1 << 20)? };
            if text.trim().is_empty() {
                return Err(INVALID);
            }
            (Chat::Turn, r.limit as usize, text)
        }
        _ => return Err(INVALID),
    };
    shared.submit(Job {
        id: r.request_id,
        mode: 1,
        limit,
        text,
        task: Task::Chat(action),
    })
}

unsafe fn submit(
    handle: u64,
    request: *const Request,
    text: *const u8,
    length: u32,
    task: Task,
) -> Result<(), i32> {
    let shared = find(handle)?;
    unsafe {
        check(request)?;
    }
    let r = unsafe { &*request };
    if r.mode > 1 || r.limit == 0 || r.limit as usize >= shared.context || r.request_id == 0 {
        return Err(INVALID);
    }
    if matches!(task, Task::Calibrate) && !(2..=32).contains(&r.limit) {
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
        task,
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

/// Copy one event, waiting up to `timeout_ms` for it. Same arguments and
/// initialization rules as `ml2_poll_v1`. Returns AGAIN on timeout, and also
/// when `ml2_cancel_v1` wakes the wait before an event; call again then.
/// # Safety
/// The caller must initialize size and version and provide writable event storage.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn ml2_wait_event_v1(handle: u64, timeout_ms: u32, event: *mut Event) -> i32 {
    boundary(|| {
        unsafe {
            check(event)?;
        }
        let timeout = std::time::Duration::from_millis(u64::from(timeout_ms));
        let next = find(handle)?.wait(timeout)?;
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
