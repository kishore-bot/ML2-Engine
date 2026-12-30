#ifndef ML2_H
#define ML2_H

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define ML2_ABI_VERSION 1u
#define ML2_EVENT_BYTES 4096u
#define ML2_MAX_PREFIX_SLOTS 4u

typedef uint64_t ml2_handle;
/* request.mode values for ml2_conversation_v1. */
enum {
    ML2_CONVERSATION_BEGIN = 0, ML2_CONVERSATION_END = 1,
    ML2_CONVERSATION_TURN = 2
};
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
    ML2_CANCELLED = 4, ML2_ERROR = 5,
    ML2_CALIBRATED = 6 /* only after ml2_calibrate_v1 */
};
/* Bit flags for ml2_request_v2.flags. */
enum {
    ML2_REQ_RAW_NO_SPECIAL = 1u << 0, /* disable default control-token parsing in COMPLETE mode */
    ML2_REQ_NO_BOS = 1u << 1,         /* do not prepend BOS in COMPLETE mode */
    ML2_REQ_LOGPROBS = 1u << 2,       /* compute per-token raw logprob before masking */
    ML2_REQ_NO_SPEC = 1u << 3         /* disable prompt-lookup speculative decoding */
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

/* Host view of the device, used only by ml2_open_v2 and ml2_set_condition_v1. */
typedef struct {
    uint32_t size, version;
    int32_t thermal_status; /* Android 0..6, or -1 to read AThermal */
    uint32_t power_saver;   /* 0 or 1 */
} ml2_condition;

typedef struct {
    uint32_t size, version; /* initialize both before poll */
    uint64_t request_id;
    uint32_t kind, length;
    uint32_t generated, prompt_tokens, ended, reserved;
    uint64_t elapsed_us, first_token_us; /* zero first_token_us if absent */
    uint8_t bytes[ML2_EVENT_BYTES];
} ml2_event;

typedef struct {
    const uint8_t *bytes;
    uint32_t length;
    uint32_t reserved; /* must be 0 */
} ml2_stop_string; /* 16 bytes LP64 */

typedef struct {
    uint32_t size, version;
    float temperature, top_p, min_p, repeat_penalty;
    uint32_t top_k, repeat_last_n;
    uint64_t seed;
} ml2_sampling; /* 40 bytes */

typedef struct {
    uint32_t size, version;
    uint32_t mode, limit;
    uint64_t request_id; /* strictly increasing, nonzero */
    uint32_t prefix_slot, flags;
    const ml2_stop_string *stops;
    uint32_t stop_count, reserved; /* reserved must be 0 */
    const uint8_t *grammar;
    uint32_t grammar_length, reserved2; /* reserved2 must be 0 */
    const ml2_sampling *sampling;
} ml2_request_v2; /* 72 bytes LP64 */

typedef struct {
    uint32_t size, version; /* initialize both before poll */
    uint64_t request_id;
    uint32_t kind, length;
    uint32_t generated, prompt_tokens, ended, token_id;
    float logprob;
    uint32_t has_logprob;
    uint64_t elapsed_us, first_token_us; /* zero first_token_us if absent */
    uint8_t bytes[ML2_EVENT_BYTES];
} ml2_event_v2; /* 4160 bytes */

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
/* Device conditions are opt-in. They can only lower the thread count below
 * the value chosen at open, or refuse work: thermal status 3 or higher, or
 * MemAvailable below the memory reserve. Moderate heat removes a quarter of
 * the threads. Power saver or under 128 MiB of slack halves them. The values
 * apply when a load or request starts, not during one. A refused load or
 * request reports ERROR. Set a new condition as the device changes. The
 * runtime governor stays active either way. */
int32_t ml2_open_v2(const ml2_options *options, const ml2_condition *condition,
                    const uint8_t *path, uint32_t length, ml2_handle *out);
int32_t ml2_set_condition_v1(ml2_handle handle, const ml2_condition *condition);
/* Prompt-prefix reuse, off by default. enabled is 0 or 1, else ML2_INVALID.
 * It takes effect from the next request. While on, a request may skip the
 * leading tokens it shares with the saved state in the active slot: reuse
 * granularity is 1 token for attention-only models (e.g. Qwen3, Llama) and
 * 16 tokens for models with convolution layers (e.g. LFM2), with up to
 * ML2_MAX_PREFIX_SLOTS (4) in-memory slots. This holds memory between
 * requests, admitted for the full context when possible. ml2_trim_v1 and
 * ml2_trim_light_v1 release saved prefixes and leave the setting on. Turning
 * it off releases all slots when the next request starts. */
int32_t ml2_set_prefix_reuse_v1(ml2_handle handle, uint32_t enabled);
/* Select the default in-memory prefix slot (0..ML2_MAX_PREFIX_SLOTS-1). */
int32_t ml2_set_prefix_slot_v1(ml2_handle handle, uint32_t slot);
/* Discard saved state in one in-memory prefix slot (0..ML2_MAX_PREFIX_SLOTS-1). */
int32_t ml2_clear_prefix_slot_v1(ml2_handle handle, uint32_t slot);
/* Make the shared start of later prompts ready, such as a system prompt. text
 * is that start in the form of the later prompts, with the same mode. Its
 * state comes from the file at path, or is computed and written there. The
 * file is tied to the model, the settings and the text; any difference means
 * computing it again. It contains the tokens of text, so use a private
 * directory. This turns prompt-prefix reuse on. The other arguments match
 * ml2_submit_v1 and share its request ids; limit must be valid and is not
 * used. Terminal event: FINISHED (prompt_tokens is what later requests can
 * skip, 0 if none; ended is 1 if the file held it), CANCELLED or ERROR. */
int32_t ml2_prepare_prefix_v1(ml2_handle handle, const ml2_request *request,
                              const uint8_t *text, uint32_t length,
                              const uint8_t *path, uint32_t path_length);
/* Like ml2_prepare_prefix_v1, storing the resulting state into slot
 * (0..ML2_MAX_PREFIX_SLOTS-1). */
int32_t ml2_prepare_prefix_v2(ml2_handle handle, const ml2_request *request,
                              uint32_t slot, const uint8_t *text, uint32_t length,
                              const uint8_t *path, uint32_t path_length);
/* Submit a completion or chat turn with sampling, grammar, stop strings,
 * per-token raw log-probabilities, special-token flags, and prefix slot.
 * All borrowed buffers (text, stops, grammar, sampling) are copied/parsed
 * synchronously before returning. Invalid grammar, sampling, stop strings,
 * flags, or slot return ML2_INVALID immediately. */
int32_t ml2_submit_v2(ml2_handle handle, const ml2_request_v2 *request,
                      const uint8_t *text, uint32_t length);
/* Submit pre-tokenized prompt IDs with full ml2_request_v2 controls while
 * preserving prefix reuse in request->prefix_slot. Requires count >= 1 and
 * count <= context - request->limit. */
int32_t ml2_submit_tokens_v1(ml2_handle handle, const ml2_request_v2 *request,
                             const int32_t *ids, uint32_t count);
/* Multi-turn chat on one session. request->mode picks the action:
 * ML2_CONVERSATION_BEGIN (0) starts an empty conversation, ML2_CONVERSATION_END
 * (1) ends it and frees its saved state, and ML2_CONVERSATION_TURN (2) sends
 * text as the next user message, with request->limit as the reply budget.
 * Begin and end ignore text and limit, so text may be NULL with length 0.
 * Each action occupies the session like a request and ends with FINISHED,
 * CANCELLED or ERROR. A finished turn reports generated, ended and
 * prompt_tokens (the whole transcript that turn evaluated). The reply joins the
 * transcript only when the turn finishes. A cancelled or failed turn leaves the
 * transcript as it was. A turn that would not fit the context fails with ERROR
 * and nothing changes; begin again to start over. Turns need an open
 * conversation. Turning prefix reuse on or off does not apply while one is open. */
int32_t ml2_conversation_v1(ml2_handle handle, const ml2_request *request,
                            const uint8_t *text, uint32_t length);
/* Opt-in, asynchronous kernel calibration on a representative prompt. The
 * arguments match ml2_submit_v1 with limit in 2..32 and share its request ids.
 * It reruns the prompt many times, so avoid the request hot path. Terminal
 * event: CALIBRATED (bytes[0] split decode, bytes[1] multi-token kernel,
 * generated = settings compared, prompt_tokens), CANCELLED or ERROR. The
 * session keeps the result for prompts of similar length until trim. Repeating
 * the last calibration returns at once. It is not persisted across sessions. */
int32_t ml2_calibrate_v1(ml2_handle handle, const ml2_request *request,
                         const uint8_t *text, uint32_t length);
int32_t ml2_poll_v1(ml2_handle handle, ml2_event *event);
/* As ml2_poll_v1, returning ml2_event_v2 with token_id and optional logprob.
 * With ml2_submit_v2 and ml2_submit_tokens_v1 each generated token has one
 * PIECE with its token_id. Its length can be 0. More text of the same token,
 * and text held back for a stop string, has token_id UINT32_MAX. */
int32_t ml2_poll_v2(ml2_handle handle, ml2_event_v2 *event);
/* As ml2_poll_v1, but blocks up to timeout_ms for an event (0 polls once).
 * Returns AGAIN on timeout, or when ml2_cancel_v1 wakes the wait first. */
int32_t ml2_wait_event_v1(ml2_handle handle, uint32_t timeout_ms,
                          ml2_event *event);
/* As ml2_wait_event_v1, returning ml2_event_v2 with token_id and optional logprob. */
int32_t ml2_wait_event_v2(ml2_handle handle, uint32_t timeout_ms,
                          ml2_event_v2 *event);
int32_t ml2_cancel_v1(ml2_handle handle, uint64_t request_id);
int32_t ml2_trim_v1(ml2_handle handle);
/* Light trim: release auxiliary caches and saved prefixes while keeping
 * resident layer weights in RAM to avoid slow reloads. */
int32_t ml2_trim_light_v1(ml2_handle handle);
int32_t ml2_close_v1(ml2_handle handle);

#ifdef __cplusplus
}
#endif
#endif
