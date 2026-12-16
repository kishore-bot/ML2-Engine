// C23 integration check. Exercise a warm Rust session without JNI.
#define _POSIX_C_SOURCE 200809L
#include "ml2.h"
#include <stddef.h>
#include <stdio.h>
#include <string.h>
#include <time.h>

static_assert(sizeof(ml2_options) == 20);
static_assert(sizeof(ml2_request) == 24);
static_assert(offsetof(ml2_event, bytes) == 56);
static_assert(sizeof(ml2_event) == 4152);

static int receive(ml2_handle handle, uint64_t id, ml2_event *event) {
    const struct timespec delay = {.tv_nsec = 1000000};
    for (;;) {
        const int rc = ml2_poll_v1(handle, event);
        if (rc == ML2_AGAIN) {
            nanosleep(&delay, NULL);
            continue;
        }
        if (rc != ML2_OK || event->request_id != id || event->length > ML2_EVENT_BYTES)
            return 1;
        if (event->kind == ML2_ERROR) {
            fwrite(event->bytes, 1, event->length, stderr);
            return 1;
        }
        return 0;
    }
}

static int run(ml2_handle handle, const char *text) {
    ml2_event event = {.size = sizeof(event), .version = ML2_ABI_VERSION};
    if (receive(handle, 0, &event) || event.kind != ML2_READY || event.length != 64)
        return 1;
    fprintf(stderr, "%.*s\n", 64, (const char *)event.bytes);
    for (uint32_t mode = ML2_COMPLETE; mode <= ML2_CHAT; ++mode) {
        ml2_request req = {sizeof(req), ML2_ABI_VERSION, mode, 8, mode + 1};
        if (ml2_submit_v1(handle, &req, (const uint8_t *)text, (uint32_t)strlen(text)) != ML2_OK)
            return 1;
        size_t length = 0;
        for (;;) {
            if (receive(handle, req.request_id, &event)) return 1;
            if (event.kind == ML2_FINISHED) break;
            if (event.kind != ML2_PIECE ||
                fwrite(event.bytes, 1, event.length, stdout) != event.length) return 1;
            length += event.length;
        }
        if (!event.elapsed_us || event.first_token_us > event.elapsed_us ||
            (event.generated && !event.first_token_us)) return 1;
        fprintf(stderr, "%zu %u %u %u\n", length, event.generated,
                event.prompt_tokens, event.ended);
        if (mode == ML2_COMPLETE && ml2_trim_v1(handle) != ML2_OK) return 1;
    }
    return 0;
}

int main(int argc, char **argv) {
    if (argc != 3) return 2;
    ml2_options options = {sizeof(options), ML2_ABI_VERSION, 512, 2, 16};
    ml2_handle handle = 0;
    if (ml2_open_v1(&options, (const uint8_t *)argv[1], (uint32_t)strlen(argv[1]),
                    &handle) != ML2_OK) return 1;
    const int status = run(handle, argv[2]);
    return ml2_close_v1(handle) == ML2_OK ? status : 1;
}
