#include "ml2.h"
#include <jni.h>

#include <array>

namespace {
// Borrowed for one synchronous ABI call. Never retain a JNI pointer in Rust.
class Bytes final {
    JNIEnv* env_;
    jbyteArray array_;
    jbyte* data_;

public:
    Bytes(JNIEnv* env, jbyteArray src) noexcept
        : env_(env), array_(src), data_(src ? env->GetByteArrayElements(src, nullptr) : nullptr) {}
    Bytes(const Bytes&) = delete;
    Bytes& operator=(const Bytes&) = delete;
    ~Bytes() {
        if (data_) env_->ReleaseByteArrayElements(array_, data_, JNI_ABORT);
    }
    const uint8_t* data() const noexcept { return reinterpret_cast<const uint8_t*>(data_); }
    uint32_t size() const noexcept { return static_cast<uint32_t>(env_->GetArrayLength(array_)); }
};
}

#define JNI_METHOD(result, name) extern "C" JNIEXPORT result JNICALL Java_dev_ml2_Native_##name

JNI_METHOD(jint, probeAdreno)(JNIEnv* env, jobject, jintArray info, jbyteArray label) noexcept {
    ml2_gpu_probe probe{};
    if (!info || !label || env->GetArrayLength(info) < 11 ||
        env->GetArrayLength(label) < static_cast<jsize>(sizeof(probe.label))) return ML2_INVALID;
    probe.size = sizeof(probe);
    probe.version = ML2_ABI_VERSION;
    const auto rc = ml2_gpu_probe_v1(&probe);
    if (rc != ML2_OK) return rc;
    if (probe.label_length > sizeof(probe.label)) return ML2_INTERNAL;
    const jint fields[]{
        static_cast<jint>(probe.access), probe.os_error, static_cast<jint>(probe.label_length),
        probe.info_error, probe.version_error, static_cast<jint>(probe.device_id),
        static_cast<jint>(probe.chip_id), static_cast<jint>(probe.compatibility[0]),
        static_cast<jint>(probe.compatibility[1]), static_cast<jint>(probe.compatibility[2]),
        static_cast<jint>(probe.compatibility[3])
    };
    env->SetIntArrayRegion(info, 0, 11, fields);
    if (env->ExceptionCheck()) return ML2_INTERNAL;
    env->SetByteArrayRegion(label, 0, probe.label_length, reinterpret_cast<const jbyte*>(probe.label));
    return ML2_OK;
}

JNI_METHOD(jint, checkAdrenoSubmission)(JNIEnv* env, jobject, jintArray info) noexcept {
    if (!info || env->GetArrayLength(info) < 4) return ML2_INVALID;
    ml2_gpu_submission result{};
    result.size = sizeof(result);
    result.version = ML2_ABI_VERSION;
    const auto rc = ml2_gpu_check_submission_v1(&result);
    if (rc != ML2_OK) return rc;
    const jint fields[]{static_cast<jint>(result.stage), result.os_error,
                        static_cast<jint>(result.chip_id), static_cast<jint>(result.timestamp)};
    env->SetIntArrayRegion(info, 0, 4, fields);
    return env->ExceptionCheck() ? ML2_INTERNAL : ML2_OK;
}

// Positive values are handles. Negative values encode synchronous ABI errors.
JNI_METHOD(jlong, open)(JNIEnv* env, jobject, jbyteArray path,
                        jint context, jint threads, jint batch,
                        jint thermal, jint saver) noexcept {
    Bytes file(env, path);
    if (!file.data() || context < 0 || threads < 0 || batch < 0) return -ML2_INVALID;
    const ml2_options options{sizeof(ml2_options), ML2_ABI_VERSION,
                              static_cast<uint32_t>(context), static_cast<uint32_t>(threads),
                              static_cast<uint32_t>(batch)};
    ml2_handle out = 0;
    // A negative saver flag means the host supplied no device condition.
    const ml2_condition condition{sizeof(ml2_condition), ML2_ABI_VERSION, thermal,
                                  static_cast<uint32_t>(saver)};
    const auto rc = saver < 0
        ? ml2_open_v1(&options, file.data(), file.size(), &out)
        : ml2_open_v2(&options, &condition, file.data(), file.size(), &out);
    return rc == ML2_OK ? static_cast<jlong>(out) : -rc;
}

JNI_METHOD(jint, submit)(JNIEnv* env, jobject, jlong handle, jlong id, jint mode,
                         jint limit, jbyteArray text) noexcept {
    Bytes input(env, text);
    if (!input.data() || id <= 0 || limit <= 0) return ML2_INVALID;
    const ml2_request request{sizeof(ml2_request), ML2_ABI_VERSION,
                              static_cast<uint32_t>(mode), static_cast<uint32_t>(limit),
                              static_cast<uint64_t>(id)};
    return ml2_submit_v1(handle, &request, input.data(), input.size());
}

JNI_METHOD(jint, calibrate)(JNIEnv* env, jobject, jlong handle, jlong id, jint mode,
                            jint limit, jbyteArray text) noexcept {
    Bytes input(env, text);
    if (!input.data() || id <= 0 || limit <= 0) return ML2_INVALID;
    const ml2_request request{sizeof(ml2_request), ML2_ABI_VERSION,
                              static_cast<uint32_t>(mode), static_cast<uint32_t>(limit),
                              static_cast<uint64_t>(id)};
    return ml2_calibrate_v1(handle, &request, input.data(), input.size());
}

JNI_METHOD(jint, preparePrefix)(JNIEnv* env, jobject, jlong handle, jlong id, jint mode,
                                jbyteArray text, jbyteArray path) noexcept {
    Bytes input(env, text);
    if (!input.data() || id <= 0) return ML2_INVALID;
    Bytes file(env, path);
    if (!file.data()) return ML2_INVALID;
    const ml2_request request{sizeof(ml2_request), ML2_ABI_VERSION,
                              static_cast<uint32_t>(mode), 1, static_cast<uint64_t>(id)};
    return ml2_prepare_prefix_v1(handle, &request, input.data(), input.size(),
                                 file.data(), file.size());
}

JNI_METHOD(jint, conversation)(JNIEnv* env, jobject, jlong handle, jlong id, jint action,
                               jint limit, jbyteArray text) noexcept {
    if (id <= 0 || action < 0 || limit < 0) return ML2_INVALID;
    Bytes input(env, text);
    const ml2_request request{sizeof(ml2_request), ML2_ABI_VERSION,
                              static_cast<uint32_t>(action), static_cast<uint32_t>(limit),
                              static_cast<uint64_t>(id)};
    return ml2_conversation_v1(handle, &request, input.data(), input.size());
}

JNI_METHOD(jint, setCondition)(JNIEnv*, jobject, jlong handle, jint thermal,
                               jint saver) noexcept {
    if (saver < 0) return ML2_INVALID;
    const ml2_condition condition{sizeof(ml2_condition), ML2_ABI_VERSION, thermal,
                                  static_cast<uint32_t>(saver)};
    return ml2_set_condition_v1(handle, &condition);
}

JNI_METHOD(jint, setPrefixReuse)(JNIEnv*, jobject, jlong handle, jboolean enabled) noexcept {
    return ml2_set_prefix_reuse_v1(handle, enabled ? 1 : 0);
}

// Copies a successful event into the Kotlin arrays. Shared by poll and awaitEvent.
static jint publish(JNIEnv* env, jint rc, const ml2_event& event, jlongArray info,
                    jbyteArray payload) noexcept {
    if (rc != ML2_OK) return rc;
    if (event.length > ML2_EVENT_BYTES) return ML2_INTERNAL;
    const std::array<jlong, 8> fields{
        static_cast<jlong>(event.request_id), event.kind, event.length, event.generated,
        event.prompt_tokens, event.ended, static_cast<jlong>(event.elapsed_us),
        static_cast<jlong>(event.first_token_us)};
    env->SetLongArrayRegion(info, 0, fields.size(), fields.data());
    if (env->ExceptionCheck()) return ML2_INTERNAL;
    env->SetByteArrayRegion(payload, 0, event.length, reinterpret_cast<const jbyte*>(event.bytes));
    return ML2_OK;
}

JNI_METHOD(jint, poll)(JNIEnv* env, jobject, jlong handle, jlongArray info,
                       jbyteArray payload) noexcept {
    if (!info || !payload || env->GetArrayLength(info) < 8 ||
        env->GetArrayLength(payload) < static_cast<jsize>(ML2_EVENT_BYTES)) return ML2_INVALID;
    ml2_event event{};
    event.size = sizeof(event);
    event.version = ML2_ABI_VERSION;
    const auto rc = ml2_poll_v1(handle, &event);
    return publish(env, rc, event, info, payload);
}

// Blocks up to timeoutMs (negative counts as 0). AGAIN means timeout or cancel.
JNI_METHOD(jint, awaitEvent)(JNIEnv* env, jobject, jlong handle, jint timeoutMs,
                             jlongArray info, jbyteArray payload) noexcept {
    if (!info || !payload || env->GetArrayLength(info) < 8 ||
        env->GetArrayLength(payload) < static_cast<jsize>(ML2_EVENT_BYTES)) return ML2_INVALID;
    ml2_event event{};
    event.size = sizeof(event);
    event.version = ML2_ABI_VERSION;
    const auto timeout = static_cast<uint32_t>(timeoutMs < 0 ? 0 : timeoutMs);
    const auto rc = ml2_wait_event_v1(handle, timeout, &event);
    return publish(env, rc, event, info, payload);
}

JNI_METHOD(jint, cancel)(JNIEnv*, jobject, jlong handle, jlong id) noexcept {
    return ml2_cancel_v1(handle, id);
}
JNI_METHOD(jint, trim)(JNIEnv*, jobject, jlong handle) noexcept {
    return ml2_trim_v1(handle);
}
JNI_METHOD(jint, close)(JNIEnv*, jobject, jlong handle) noexcept {
    return ml2_close_v1(handle);
}
