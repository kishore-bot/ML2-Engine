#ifndef ML2_H
#define ML2_H

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define ML2_ABI_VERSION 1u
#define ML2_EVENT_BYTES 4096u

typedef uint64_t ml2_handle;
/* Diagnostic only. No status authorizes GPU commands or enables routing. */
enum {
    ML2_GPU_UNSUPPORTED_PLATFORM = 1, ML2_GPU_MISSING = 2,
    ML2_GPU_DENIED = 3, ML2_GPU_OPEN_FAILED = 4, ML2_GPU_UNVERIFIED = 5
};
typedef struct {
    uint32_t size, version, access;
    int32_t os_error;
    uint32_t label_length;
    uint8_t label[96]; /* optional display name, no terminator */
    /* Only ML2_GPU_UNVERIFIED attempted the two property reads. Each
     * error is 0 on success, errno on failure or -1 on an invalid reply. */
    int32_t info_error, version_error;
    uint32_t device_id, chip_id;
    uint32_t compatibility[4]; /* driver major/minor, device major/minor */
} ml2_gpu_probe;
/* Completion of one fixed marker command conveys no shader capability. */
enum {
    ML2_GPU_MARKER_VERIFIED = 0, ML2_GPU_STAGE_UNSUPPORTED_PLATFORM = 1,
    ML2_GPU_STAGE_OPEN = 2, ML2_GPU_STAGE_IDENTITY = 3,
    ML2_GPU_STAGE_ALLOCATE = 4, ML2_GPU_STAGE_MAP = 5,
    ML2_GPU_STAGE_CONTEXT = 6, ML2_GPU_STAGE_SUBMIT = 7,
    ML2_GPU_STAGE_WAIT = 8, ML2_GPU_STAGE_READBACK = 9,
    ML2_GPU_STAGE_CLEANUP = 10
};
typedef struct {
    uint32_t size, version, stage;
    int32_t os_error; /* positive errno if available, otherwise zero */
    uint32_t chip_id, timestamp; /* only populated on ML2_GPU_MARKER_VERIFIED */
} ml2_gpu_submission;
enum {
    ML2_OK = 0, ML2_AGAIN = 1, ML2_BUSY = 2, ML2_INVALID = 3,
    ML2_CLOSED = 4, ML2_INTERNAL = 5
};
enum { ML2_COMPLETE = 0, ML2_CHAT = 1 };
enum {
    ML2_READY = 1, ML2_PIECE = 2, ML2_FINISHED = 3,
    ML2_CANCELLED = 4, ML2_ERROR = 5
};

typedef struct {
    uint32_t size, version;
    uint32_t context, threads, batch; /* zero selects each runtime default */
} ml2_options;

typedef struct {
    uint32_t size, version;
    uint32_t mode, limit;
    uint64_t request_id; /* strictly increasing, nonzero */
} ml2_request;

typedef struct {
    uint32_t size, version; /* initialize both before poll */
    uint64_t request_id;
    uint32_t kind, length;
    uint32_t generated, prompt_tokens, ended, reserved;
    uint64_t elapsed_us, first_token_us; /* zero first_token_us if absent */
    uint8_t bytes[ML2_EVENT_BYTES];
} ml2_event;

/* Initialize every size/version pair to sizeof(struct) and ML2_ABI_VERSION.
 * Provide valid, aligned, non-overlapping storage for the duration of each call.
 * Paths and text are borrowed UTF-8 byte strings without a terminating NUL.
 * The caller owns all buffers. No argument pointers are retained.
 * Open returns immediately. Poll id 0 for READY (model digest), ERROR or
 * CANCELLED. Close failed loads. Polling is nonblocking (AGAIN when empty).
 * A single request owns the session until its terminal event is consumed.
 * PIECE bytes may split UTF-8. ERROR bytes describe the failure. FINISHED
 * reports generation metrics and ended=1 for a stop token or 0 for the cap.
 * Cancel discards queued pieces. Trim schedules cache release on the owner.
 * Close invalidates the handle, cancels and joins the worker. Calls can race
 * with close. Do not block the UI thread waiting for close. */
int32_t ml2_gpu_probe_v1(ml2_gpu_probe *out);
/* Explicit, synchronous KGSL diagnostic. Run on a worker. ML2_OK means the
 * report is valid. Check stage for marker verification or a failed step. */
int32_t ml2_gpu_check_submission_v1(ml2_gpu_submission *out);
int32_t ml2_open_v1(const ml2_options *options, const uint8_t *path,
                    uint32_t length, ml2_handle *out);
int32_t ml2_submit_v1(ml2_handle handle, const ml2_request *request,
                      const uint8_t *text, uint32_t length);
int32_t ml2_poll_v1(ml2_handle handle, ml2_event *event);
int32_t ml2_cancel_v1(ml2_handle handle, uint64_t request_id);
int32_t ml2_trim_v1(ml2_handle handle);
int32_t ml2_close_v1(ml2_handle handle);

#ifdef __cplusplus
}
#endif
#endif
