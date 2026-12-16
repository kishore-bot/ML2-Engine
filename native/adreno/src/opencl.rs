//! Small OpenCL 1.2 ABI surface. Never link the driver into a CPU-only process.
use std::ffi::{c_char, c_int, c_void};
use std::ptr::{null, null_mut};
use std::sync::OnceLock;

mod events;
pub(super) use events::Slot;
use events::{Op, Profile};
type Handle = *mut c_void;
type Status = c_int;
type Release = unsafe extern "C" fn(Handle) -> Status;
type Notify = Option<unsafe extern "C" fn(*const c_char, *const c_void, usize, *mut c_void)>;
type Built = Option<unsafe extern "C" fn(Handle, *mut c_void)>;
type Transfer = unsafe extern "C" fn(
    Handle,
    Handle,
    u32,
    usize,
    usize,
    *mut c_void,
    u32,
    *const Handle,
    *mut Handle,
) -> Status;

#[link(name = "dl")]
unsafe extern "C" {
    fn dlopen(name: *const c_char, mode: c_int) -> Handle;
    fn dlsym(handle: Handle, name: *const c_char) -> Handle;
    fn dlclose(handle: Handle) -> c_int;
}

// The handle stays loaded for the lifetime of the process. On partial load
// no function pointer escapes. Android resolves this soname in the app namespace.
macro_rules! driver {
    ($($name:ident : $ty:ty),+ $(,)?) => {
        #[allow(non_snake_case)]
        struct Api { $($name: $ty),+ }
        impl Api {
            fn load() -> Result<Self, String> {
                // SAFETY: literal names are NUL terminated and signatures follow CL/cl.h.
                unsafe {
                    let lib = dlopen(c"libOpenCL.so".as_ptr(), 2);
                    if lib.is_null() { return Err("OpenCL driver unavailable to this process".into()); }
                    Ok(Self {
                        $($name: {
                            let addr = dlsym(lib, concat!(stringify!($name), "\0").as_ptr().cast());
                            if addr.is_null() {
                                dlclose(lib);
                                return Err(concat!("missing ", stringify!($name)).into());
                            }
                            std::mem::transmute::<Handle, $ty>(addr)
                        }),+
                    })
                }
            }
        }
    };
}
driver! {
    clGetPlatformIDs: unsafe extern "C" fn(u32, *mut Handle, *mut u32) -> Status,
    clGetDeviceIDs: unsafe extern "C" fn(Handle, u64, u32, *mut Handle, *mut u32) -> Status,
    clGetDeviceInfo: unsafe extern "C" fn(Handle, u32, usize, Handle, *mut usize) -> Status,
    clCreateContext: unsafe extern "C" fn(*const isize, u32, *const Handle, Notify, Handle, *mut Status) -> Handle,
    clCreateCommandQueue: unsafe extern "C" fn(Handle, Handle, u64, *mut Status) -> Handle,
    clCreateProgramWithSource: unsafe extern "C" fn(Handle, u32, *const *const c_char, *const usize, *mut Status) -> Handle,
    clBuildProgram: unsafe extern "C" fn(Handle, u32, *const Handle, *const c_char, Built, Handle) -> Status,
    clGetProgramBuildInfo: unsafe extern "C" fn(Handle, Handle, u32, usize, Handle, *mut usize) -> Status,
    clCreateKernel: unsafe extern "C" fn(Handle, *const c_char, *mut Status) -> Handle,
    clCreateBuffer: unsafe extern "C" fn(Handle, u64, usize, Handle, *mut Status) -> Handle,
    clSetKernelArg: unsafe extern "C" fn(Handle, u32, usize, *const c_void) -> Status,
    clEnqueueWriteBuffer: unsafe extern "C" fn(Handle, Handle, u32, usize, usize, *const c_void, u32, *const Handle, *mut Handle) -> Status,
    clEnqueueReadBuffer: Transfer,
    clEnqueueNDRangeKernel: unsafe extern "C" fn(Handle, Handle, u32, *const usize, *const usize, *const usize, u32, *const Handle, *mut Handle) -> Status,
    clWaitForEvents: events::Wait,
    clGetEventProfilingInfo: events::Query,
    clReleaseEvent: Release,
    clFlush: unsafe extern "C" fn(Handle) -> Status,
    clReleaseMemObject: Release, clReleaseKernel: Release, clReleaseProgram: Release,
    clReleaseCommandQueue: Release, clReleaseContext: Release,
}

fn check(status: Status, op: &str) -> Result<(), String> {
    if status == 0 {
        Ok(())
    } else {
        Err(format!("{op} failed (OpenCL {status})"))
    }
}
struct Object(Handle, Release);
// SAFETY: CL 1.2 objects can move between threads. A single owner serializes
// argument mutation and submissions. No object implements Sync.
unsafe impl Send for Object {}
impl Object {
    fn new(raw: Handle, release: Release, status: Status, op: &str) -> Result<Self, String> {
        check(status, op)?;
        if raw.is_null() {
            return Err(format!("{op} returned null"));
        }
        Ok(Self(raw, release))
    }
}
impl Drop for Object {
    fn drop(&mut self) {
        // SAFETY: each created object owns exactly one matching reference.
        unsafe {
            (self.1)(self.0);
        }
    }
}
pub(super) struct Buffer(Object);
pub(super) struct Device {
    api: &'static Api,
    kernel: Object,
    grouped: bool,
    activate: Option<Object>,
    queue: Object,
    context: Object,
    pub name: String,
    pub asynchronous: bool,
    profile: Option<Profile>,
}

fn find_gpu(api: &Api) -> Result<(Handle, String, u64), String> {
    let mut platforms = [null_mut(); 16];
    let mut devices = [null_mut(); 16];
    let mut count = 0;
    // SAFETY: arrays and query destinations have the advertised capacities.
    unsafe {
        check(
            (api.clGetPlatformIDs)(16, platforms.as_mut_ptr(), &mut count),
            "platforms",
        )?;
        for platform in platforms.into_iter().take(count as usize) {
            let mut n = 0;
            let status = (api.clGetDeviceIDs)(platform, 4, 16, devices.as_mut_ptr(), &mut n);
            if status == -1 {
                continue;
            } // CL_DEVICE_NOT_FOUND
            check(status, "GPU enumeration")?;
            for device in devices.iter().copied().take(n as usize) {
                let string = |key| -> Result<String, String> {
                    let mut bytes = [0u8; 512];
                    check(
                        (api.clGetDeviceInfo)(
                            device,
                            key,
                            bytes.len(),
                            bytes.as_mut_ptr().cast(),
                            null_mut(),
                        ),
                        "GPU identity",
                    )?;
                    Ok(String::from_utf8_lossy(&bytes)
                        .trim_end_matches('\0')
                        .to_owned())
                };
                let name = string(0x102b)?;
                let vendor = string(0x102c)?;
                if !vendor.to_ascii_lowercase().contains("qualcomm")
                    || !name.to_ascii_lowercase().contains("adreno")
                {
                    continue;
                }
                let mut little = 0u32;
                let mut fp = 0u64;
                check(
                    (api.clGetDeviceInfo)(device, 0x1026, 4, (&raw mut little).cast(), null_mut()),
                    "endianness",
                )?;
                check(
                    (api.clGetDeviceInfo)(device, 0x101b, 8, (&raw mut fp).cast(), null_mut()),
                    "FP32",
                )?;
                if little == 1 && fp & 4 != 0 {
                    return Ok((device, name, fp));
                }
            }
        }
    }
    Err("no compatible Qualcomm Adreno OpenCL GPU with FP32 round-to-nearest".into())
}

impl Device {
    fn driver() -> Result<&'static Api, String> {
        static DRIVER: OnceLock<Result<Api, String>> = OnceLock::new();
        DRIVER.get_or_init(Api::load).as_ref().map_err(Clone::clone)
    }
    pub fn available() -> Result<(), String> {
        find_gpu(Self::driver()?).map(|_| ())
    }
    pub fn open(grouped: bool) -> Result<Self, String> {
        let api = Self::driver()?;
        let (id, name, fp) = find_gpu(api)?;
        let flag = |key: &str| match std::env::var_os(key) {
            None => Ok(false),
            Some(v) if v == "0" => Ok(false),
            Some(v) if v == "1" => Ok(true),
            Some(_) => Err(format!("{key} expects 0 or 1")),
        };
        let requested = flag("ML2_ADRENO_FFN")?;
        let asynchronous = flag("ML2_ADRENO_ASYNC")?;
        let profiling = flag("ML2_ADRENO_PROFILE")?;
        // CL_FP_CORRECTLY_ROUNDED_DIVIDE_SQRT. A missing capability keeps
        // the original independent projections with CPU activation packing.
        let strict = requested && fp & 0xa0 == 0xa0;
        let options = if grouped && strict {
            c"-cl-std=CL1.2 -DML2_GROUPED=1 -DML2_RESIDENT_FFN=1 -cl-fp32-correctly-rounded-divide-sqrt"
        } else if grouped {
            c"-cl-std=CL1.2 -DML2_GROUPED=1"
        } else if strict {
            c"-cl-std=CL1.2 -DML2_RESIDENT_FFN=1 -cl-fp32-correctly-rounded-divide-sqrt"
        } else {
            c"-cl-std=CL1.2"
        };
        let src = include_bytes!("../projection.cl");
        let ptr = src.as_ptr().cast::<c_char>();
        let mut err = 0;
        // SAFETY: all creations use the selected device and its own context.
        // Source length is explicit. The build is synchronous with no callbacks.
        unsafe {
            let context = Object::new(
                (api.clCreateContext)(null(), 1, &id, None, null_mut(), &mut err),
                api.clReleaseContext,
                err,
                "context",
            )?;
            let queue = Object::new(
                (api.clCreateCommandQueue)(context.0, id, if profiling { 2 } else { 0 }, &mut err),
                api.clReleaseCommandQueue,
                err,
                "queue",
            )?;
            let program = Object::new(
                (api.clCreateProgramWithSource)(context.0, 1, &ptr, &src.len(), &mut err),
                api.clReleaseProgram,
                err,
                "program",
            )?;
            let status =
                (api.clBuildProgram)(program.0, 1, &id, options.as_ptr(), None, null_mut());
            if status != 0 {
                let mut n = 0;
                (api.clGetProgramBuildInfo)(program.0, id, 0x1183, 0, null_mut(), &mut n);
                let mut log = vec![0u8; n.min(65536)];
                if !log.is_empty() {
                    (api.clGetProgramBuildInfo)(
                        program.0,
                        id,
                        0x1183,
                        log.len(),
                        log.as_mut_ptr().cast(),
                        null_mut(),
                    );
                }
                return Err(format!(
                    "OpenCL compiler {status}: {}",
                    String::from_utf8_lossy(&log).trim_end_matches('\0')
                ));
            }
            let kernel = Object::new(
                (api.clCreateKernel)(program.0, c"project".as_ptr(), &mut err),
                api.clReleaseKernel,
                err,
                "projection kernel",
            )?;
            let activate = if strict {
                Some(Object::new(
                    (api.clCreateKernel)(program.0, c"activate_pack".as_ptr(), &mut err),
                    api.clReleaseKernel,
                    err,
                    "activation kernel",
                )?)
            } else {
                None
            };
            Ok(Self {
                api,
                kernel,
                grouped,
                activate,
                queue,
                context,
                name,
                asynchronous,
                profile: profiling.then(Profile::default),
            })
        }
    }

    pub fn buffer(&self, bytes: usize, weights: Option<&[u8]>) -> Result<Buffer, String> {
        let mut err = 0;
        let (flags, ptr) = match weights {
            Some(w) if w.len() == bytes => (4 | 32, w.as_ptr().cast_mut().cast()), // READ_ONLY | COPY_HOST_PTR
            Some(_) => return Err("invalid weight upload".into()),
            None => (1, null_mut()),
        };
        // SAFETY: COPY_HOST_PTR copies exactly bytes before returning.
        unsafe {
            let raw = (self.api.clCreateBuffer)(self.context.0, flags, bytes, ptr, &mut err);
            Ok(Buffer(Object::new(
                raw,
                self.api.clReleaseMemObject,
                err,
                "device buffer",
            )?))
        }
    }

    pub fn supports_ffn(&self) -> bool {
        self.activate.is_some()
    }

    pub fn slot(&self, input: usize, output: usize) -> Slot {
        Slot::new(
            input,
            if self.asynchronous { output / 4 } else { 0 },
            self.profile.is_some(),
            events::Hooks {
                wait: self.api.clWaitForEvents,
                release: self.api.clReleaseEvent,
                query: self.api.clGetEventProfilingInfo,
            },
        )
    }
    fn upload(&self, input: &Buffer, slot: &mut Slot) -> Result<(), String> {
        let (ptr, len) = slot.input();
        // SAFETY: the input allocation is immutable and retained by the
        // slot until its command completes or the slot is drained on drop.
        slot.enqueue(Op::Upload, |n, list, event| unsafe {
            (self.api.clEnqueueWriteBuffer)(
                self.queue.0,
                input.0.0,
                u32::from(!self.asynchronous),
                0,
                len,
                ptr,
                n,
                list,
                event,
            )
        })
    }

    #[allow(clippy::too_many_arguments)]
    fn dispatch(
        &self,
        slot: &mut Slot,
        kernel: &Object,
        buffers: [&Buffer; 3],
        shape: &[u32],
        groups: u32,
        planes: usize,
        second: Option<&Buffer>,
    ) -> Result<(), String> {
        let api = self.api;
        let global = (groups as usize)
            .checked_mul(64)
            .ok_or("global size overflow")?;
        // SAFETY: buffers share one context, all objects are owned by this
        // session and dimensions were validated before allocating scratch.
        unsafe {
            let handles = buffers.map(|b| b.0.0);
            for (i, handle) in handles.iter().enumerate() {
                check(
                    (api.clSetKernelArg)(
                        kernel.0,
                        i as u32,
                        size_of::<Handle>(),
                        std::ptr::from_ref(handle).cast(),
                    ),
                    "buffer argument",
                )?;
            }
            for (i, v) in shape.iter().enumerate() {
                check(
                    (api.clSetKernelArg)(kernel.0, 3 + i as u32, 4, std::ptr::from_ref(v).cast()),
                    "shape argument",
                )?;
            }
            if self.grouped && !shape.is_empty() {
                let other = second.map_or(handles[0], |b| b.0.0);
                let paired = u32::from(second.is_some());
                check(
                    (api.clSetKernelArg)(
                        kernel.0,
                        6,
                        size_of::<Handle>(),
                        std::ptr::from_ref(&other).cast(),
                    ),
                    "second matrix",
                )?;
                check(
                    (api.clSetKernelArg)(
                        kernel.0,
                        7,
                        size_of::<u32>(),
                        std::ptr::from_ref(&paired).cast(),
                    ),
                    "pair mode",
                )?;
            }
            let global = [global, planes];
            let local = [64usize, 1];
            slot.enqueue(Op::Kernel, |n, list, event| {
                (api.clEnqueueNDRangeKernel)(
                    self.queue.0,
                    kernel.0,
                    if planes > 1 { 2 } else { 1 },
                    null(),
                    global.as_ptr(),
                    local.as_ptr(),
                    n,
                    list,
                    event,
                )
            })
        }
    }

    pub fn submit(
        &mut self,
        buffers: [&Buffer; 3],
        slot: &mut Slot,
        shape: [u32; 3],
    ) -> Result<(), String> {
        self.upload(buffers[1], slot)?;
        self.dispatch(slot, &self.kernel, buffers, &shape, shape[1], 1, None)?;
        if self.asynchronous {
            self.issue_read(buffers[2], slot, shape[1] as usize)?;
        }
        // SAFETY: clFlush submits the in-order queue for CPU overlap.
        unsafe { check((self.api.clFlush)(self.queue.0), "flush") }
    }

    pub fn grouped(
        &mut self,
        buffers: [&Buffer; 3],
        slot: &mut Slot,
        shape: [u32; 3],
        second: Option<&Buffer>,
        dst: &mut [f32],
    ) -> Result<(), String> {
        let rows = shape[1] as usize;
        if !self.grouped
            || rows == 0
            || !dst.len().is_multiple_of(rows)
            || (second.is_some() && dst.len() / rows != 2)
        {
            return Err("invalid grouped Adreno launch".into());
        }
        self.upload(buffers[1], slot)?;
        self.dispatch(
            slot,
            &self.kernel,
            buffers,
            &shape,
            shape[1],
            dst.len() / rows,
            second,
        )?;
        self.finish_group(buffers[2], slot, dst)
    }

    pub fn resident(
        &mut self,
        weights: [&Buffer; 3],
        scratch: [&Buffer; 3],
        slot: &mut Slot,
        shapes: [[u32; 3]; 3],
        dst: &mut [f32],
    ) -> Result<(), String> {
        let [a, b, c] = weights;
        let [x, y, up] = scratch;
        let [g, u, d] = shapes;
        let activate = self.activate.as_ref().ok_or("resident FFN unavailable")?;
        let rows = d[1] as usize;
        if rows == 0 || !dst.len().is_multiple_of(rows) || g != u || g[1] != d[0] {
            return Err("invalid resident launch dimensions".into());
        }
        let tokens = dst.len() / rows;
        if !(1..=128).contains(&tokens) || (tokens > 1 && !self.grouped) {
            return Err("invalid resident plane count".into());
        }
        // Each plane starts at a complete 256-value activation block.
        // Flattening only this dispatch keeps its integer group ID aligned
        // with the next projection's token-major 260-byte activation rows.
        let blocks = (g[1] / 256)
            .checked_mul(tokens as u32)
            .filter(|&n| n > 0 && g[1].is_multiple_of(256))
            .ok_or("invalid resident activation extent")?;
        self.upload(x, slot)?;
        // In-order submission captures kernel arguments at each launch. Reuse x
        // for packed SwiGLU and y for down only after their last device reader.
        self.dispatch(slot, &self.kernel, [a, x, y], &g, g[1], tokens, None)?;
        self.dispatch(slot, &self.kernel, [b, x, up], &u, u[1], tokens, None)?;
        self.dispatch(slot, activate, [y, up, x], &[], blocks, 1, None)?;
        self.dispatch(slot, &self.kernel, [c, x, y], &d, d[1], tokens, None)?;
        self.finish_group(y, slot, dst)
    }

    fn issue_read(&self, output: &Buffer, slot: &mut Slot, rows: usize) -> Result<(), String> {
        let ptr = slot.async_target(rows)?;
        // SAFETY: an internal allocation, never the caller's output, is bound
        // until the transfer completes. Capacity was checked by async_target.
        slot.enqueue(Op::Read, |n, list, event| unsafe {
            (self.api.clEnqueueReadBuffer)(
                self.queue.0,
                output.0.0,
                0,
                0,
                rows * 4,
                ptr,
                n,
                list,
                event,
            )
        })
    }

    fn finish_group(
        &self,
        output: &Buffer,
        slot: &mut Slot,
        dst: &mut [f32],
    ) -> Result<(), String> {
        if self.asynchronous {
            self.issue_read(output, slot, dst.len())?;
        }
        self.read(output, slot, dst)
    }

    pub fn read(&self, output: &Buffer, slot: &mut Slot, dst: &mut [f32]) -> Result<(), String> {
        if self.asynchronous {
            return slot.collect(dst, self.profile.as_ref());
        }
        // SAFETY: synchronous mode returns after the driver releases dst.
        slot.enqueue(Op::Read, |n, list, event| unsafe {
            (self.api.clEnqueueReadBuffer)(
                self.queue.0,
                output.0.0,
                1,
                0,
                size_of_val(dst),
                dst.as_mut_ptr().cast(),
                n,
                list,
                event,
            )
        })?;
        slot.complete(self.profile.as_ref())
    }
}
