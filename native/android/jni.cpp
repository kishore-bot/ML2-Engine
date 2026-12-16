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

// Positive values are handles. Negative values encode synchronous ABI errors.
JNI_METHOD(jlong, open)(JNIEnv* env, jobject, jbyteArray path,
                        jint context, jint threads, jint batch) noexcept {
    Bytes file(env, path);
    if (!file.data() || context < 0 || threads < 0 || batch < 0) return -ML2_INVALID;
    const ml2_options options{sizeof(ml2_options), ML2_ABI_VERSION,
                              static_cast<uint32_t>(context), static_cast<uint32_t>(threads),
                              static_cast<uint32_t>(batch)};
    ml2_handle out = 0;
    const auto rc = ml2_open_v1(&options, file.data(), file.size(), &out);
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

JNI_METHOD(jint, poll)(JNIEnv* env, jobject, jlong handle, jlongArray info,
                       jbyteArray payload) noexcept {
    if (!info || !payload || env->GetArrayLength(info) < 8 ||
        env->GetArrayLength(payload) < static_cast<jsize>(ML2_EVENT_BYTES)) return ML2_INVALID;
    ml2_event event{};
    event.size = sizeof(event);
    event.version = ML2_ABI_VERSION;
    const auto rc = ml2_poll_v1(handle, &event);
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

JNI_METHOD(jint, cancel)(JNIEnv*, jobject, jlong handle, jlong id) noexcept {
    return ml2_cancel_v1(handle, id);
}
JNI_METHOD(jint, trim)(JNIEnv*, jobject, jlong handle) noexcept {
    return ml2_trim_v1(handle);
}
JNI_METHOD(jint, close)(JNIEnv*, jobject, jlong handle) noexcept {
    return ml2_close_v1(handle);
}
