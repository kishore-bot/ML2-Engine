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
