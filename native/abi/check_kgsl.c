// Compile only against the pinned external UAPI. Never linked into ML2.
#include <stddef.h>
#include <sys/ioctl.h>
#define __user
#include "sm7635-msm_kgsl.h"

static_assert(sizeof(void *) == 8);
static_assert(IOCTL_KGSL_DEVICE_GETPROPERTY == 0xc0180902u);
static_assert(sizeof(struct kgsl_device_getproperty) == 24);
static_assert(offsetof(struct kgsl_device_getproperty, type) == 0);
static_assert(offsetof(struct kgsl_device_getproperty, value) == 8);
static_assert(offsetof(struct kgsl_device_getproperty, sizebytes) == 16);
static_assert(KGSL_PROP_DEVICE_INFO == 1);
static_assert(sizeof(struct kgsl_devinfo) == 40);
static_assert(offsetof(struct kgsl_devinfo, device_id) == 0);
static_assert(offsetof(struct kgsl_devinfo, chip_id) == 4);
static_assert(KGSL_PROP_VERSION == 8);
static_assert(sizeof(struct kgsl_version) == 16);
static_assert(offsetof(struct kgsl_version, drv_major) == 0);
static_assert(offsetof(struct kgsl_version, drv_minor) == 4);
static_assert(offsetof(struct kgsl_version, dev_major) == 8);
static_assert(offsetof(struct kgsl_version, dev_minor) == 12);

// The Rust diagnostic uses the LP64 layout and one write-combined page.
static_assert(IOCTL_KGSL_GPUMEM_ALLOC_ID == 0xc0300934u);
static_assert(sizeof(struct kgsl_gpumem_alloc_id) == 48);
static_assert(offsetof(struct kgsl_gpumem_alloc_id, id) == 0);
static_assert(offsetof(struct kgsl_gpumem_alloc_id, flags) == 4);
static_assert(offsetof(struct kgsl_gpumem_alloc_id, size) == 8);
static_assert(offsetof(struct kgsl_gpumem_alloc_id, mmapsize) == 16);
static_assert(offsetof(struct kgsl_gpumem_alloc_id, gpuaddr) == 24);
static_assert(KGSL_MEMFLAGS_GPUREADONLY == (1u << 24));
static_assert(KGSL_MEMFLAGS_USE_CPU_MAP == (1u << 28));
static_assert(KGSL_MEMFLAGS_SECURE == (1u << 3));
static_assert(KGSL_CACHEMODE_WRITECOMBINE == 0 && KGSL_CACHEMODE_MASK == (3u << 26));
static_assert(IOCTL_KGSL_GPUMEM_FREE_ID == 0xc0080935u);
static_assert(offsetof(struct kgsl_gpumem_free_id, id) == 0);
static_assert(IOCTL_KGSL_DRAWCTXT_CREATE == 0xc0080913u);
static_assert((KGSL_CONTEXT_NO_GMEM_ALLOC | KGSL_CONTEXT_PREAMBLE |
               KGSL_CONTEXT_PER_CONTEXT_TS) == 0x52);
static_assert(offsetof(struct kgsl_drawctxt_create, flags) == 0);
static_assert(offsetof(struct kgsl_drawctxt_create, drawctxt_id) == 4);
static_assert(IOCTL_KGSL_DRAWCTXT_DESTROY == 0x40040914u);
static_assert(offsetof(struct kgsl_drawctxt_destroy, drawctxt_id) == 0);
static_assert(IOCTL_KGSL_DEVICE_WAITTIMESTAMP_CTXTID == 0x400c0907u);
static_assert(offsetof(struct kgsl_device_waittimestamp_ctxtid, context_id) == 0);
static_assert(offsetof(struct kgsl_device_waittimestamp_ctxtid, timestamp) == 4);
static_assert(offsetof(struct kgsl_device_waittimestamp_ctxtid, timeout) == 8);
static_assert(IOCTL_KGSL_GPU_COMMAND == 0xc040094au);
static_assert(KGSL_CMDLIST_IB == 1 && KGSL_OBJLIST_MEMOBJ == 8);
static_assert(sizeof(struct kgsl_command_object) == 32);
static_assert(offsetof(struct kgsl_command_object, offset) == 0);
static_assert(offsetof(struct kgsl_command_object, gpuaddr) == 8);
static_assert(offsetof(struct kgsl_command_object, size) == 16);
static_assert(offsetof(struct kgsl_command_object, flags) == 24);
static_assert(offsetof(struct kgsl_command_object, id) == 28);
static_assert(sizeof(struct kgsl_gpu_command) == 64);
static_assert(offsetof(struct kgsl_gpu_command, flags) == 0);
static_assert(offsetof(struct kgsl_gpu_command, cmdlist) == 8);
static_assert(offsetof(struct kgsl_gpu_command, cmdsize) == 16);
static_assert(offsetof(struct kgsl_gpu_command, numcmds) == 20);
static_assert(offsetof(struct kgsl_gpu_command, objlist) == 24);
static_assert(offsetof(struct kgsl_gpu_command, objsize) == 32);
static_assert(offsetof(struct kgsl_gpu_command, numobjs) == 36);
static_assert(offsetof(struct kgsl_gpu_command, synclist) == 40);
static_assert(offsetof(struct kgsl_gpu_command, context_id) == 56);
static_assert(offsetof(struct kgsl_gpu_command, timestamp) == 60);
