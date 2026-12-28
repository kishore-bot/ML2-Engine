#include "ml2.h"
#include <jni.h>

#include <array>
#include <cstring>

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
    uint32_t size() const noexcept { return data_ ? static_cast<uint32_t>(env_->GetArrayLength(array_)) : 0; }
};

class Ints final {
    JNIEnv* env_;
    jintArray array_;
    jint* data_;

public:
    Ints(JNIEnv* env, jintArray src) noexcept
        : env_(env), array_(src), data_(src ? env->GetIntArrayElements(src, nullptr) : nullptr) {}
    Ints(const Ints&) = delete;
    Ints& operator=(const Ints&) = delete;
    ~Ints() {
        if (data_) env_->ReleaseIntArrayElements(array_, data_, JNI_ABORT);
    }
    const int32_t* data() const noexcept { return reinterpret_cast<const int32_t*>(data_); }
    uint32_t size() const noexcept { return data_ ? static_cast<uint32_t>(env_->GetArrayLength(array_)) : 0; }
};

class Floats final {
    JNIEnv* env_;
    jfloatArray array_;
    jfloat* data_;

public:
    Floats(JNIEnv* env, jfloatArray src) noexcept
        : env_(env), array_(src), data_(src ? env->GetFloatArrayElements(src, nullptr) : nullptr) {}
    Floats(const Floats&) = delete;
    Floats& operator=(const Floats&) = delete;
    ~Floats() {
        if (data_) env_->ReleaseFloatArrayElements(array_, data_, JNI_ABORT);
    }
    const float* data() const noexcept { return data_; }
    uint32_t size() const noexcept { return data_ ? static_cast<uint32_t>(env_->GetArrayLength(array_)) : 0; }
};

static_assert(sizeof(jint) == sizeof(int32_t));
static_assert(sizeof(jfloat) == sizeof(float));
static_assert(sizeof(float) == sizeof(uint32_t));

constexpr uint32_t kMaxStops = 32;
constexpr uint32_t kMaxStopBytes = 256;

class Stops final {
    JNIEnv* env_;
    std::array<jbyteArray, kMaxStops> arrays_{};
    std::array<jbyte*, kMaxStops> ptrs_{};
    std::array<ml2_stop_string, kMaxStops> items_{};
    uint32_t count_ = 0;
    bool valid_ = true;

public:
    Stops(JNIEnv* env, jobjectArray src) noexcept : env_(env) {
        if (!src) return;
        const jsize n = env->GetArrayLength(src);
        if (env->ExceptionCheck() || n < 0 || static_cast<uint32_t>(n) > kMaxStops) {
            valid_ = false;
            return;
        }
        for (jsize i = 0; i < n; ++i) {
            jobject obj = env->GetObjectArrayElement(src, i);
            if (env->ExceptionCheck() || !obj) {
                if (obj) env->DeleteLocalRef(obj);
                valid_ = false;
                return;
            }
            auto elem = static_cast<jbyteArray>(obj);
            const jsize len = env->GetArrayLength(elem);
            if (env->ExceptionCheck() || len <= 0 || static_cast<uint32_t>(len) > kMaxStopBytes) {
                env->DeleteLocalRef(elem);
                valid_ = false;
                return;
            }
            jbyte* data = env->GetByteArrayElements(elem, nullptr);
            if (env->ExceptionCheck() || !data) {
                env->DeleteLocalRef(elem);
                valid_ = false;
                return;
            }
            const auto idx = static_cast<uint32_t>(i);
            arrays_[idx] = elem;
            ptrs_[idx] = data;
            items_[idx] = ml2_stop_string{
                reinterpret_cast<const uint8_t*>(data),
                static_cast<uint32_t>(len),
                0
            };
            count_ = idx + 1;
        }
    }
    Stops(const Stops&) = delete;
    Stops& operator=(const Stops&) = delete;
    ~Stops() {
        for (uint32_t i = 0; i < count_; ++i) {
            if (ptrs_[i]) env_->ReleaseByteArrayElements(arrays_[i], ptrs_[i], JNI_ABORT);
            if (arrays_[i]) env_->DeleteLocalRef(arrays_[i]);
        }
    }
    bool valid() const noexcept { return valid_; }
    const ml2_stop_string* data() const noexcept { return count_ > 0 ? items_.data() : nullptr; }
    uint32_t size() const noexcept { return count_; }
};

static bool readSampling(JNIEnv* env, jfloatArray samplingFloats, jintArray samplingInts,
                         jlong seed, ml2_sampling& out, const ml2_sampling*& ptr) noexcept {
    if (!samplingFloats && !samplingInts) {
        ptr = nullptr;
        return true;
    }
    if (!samplingFloats || !samplingInts) return false;
    Floats floats(env, samplingFloats);
    Ints ints(env, samplingInts);
    if (!floats.data() || !ints.data() || floats.size() < 4 || ints.size() < 2) return false;
    if (ints.data()[0] < 0 || ints.data()[1] < 0) return false;
    out = ml2_sampling{
        sizeof(ml2_sampling),
        ML2_ABI_VERSION,
        floats.data()[0],
        floats.data()[1],
        floats.data()[2],
        floats.data()[3],
        static_cast<uint32_t>(ints.data()[0]),
        static_cast<uint32_t>(ints.data()[1]),
        static_cast<uint64_t>(seed)
    };
    ptr = &out;
    return true;
}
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
    return env->ExceptionCheck() ? ML2_INTERNAL : ML2_OK;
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

JNI_METHOD(jint, submitV2)(JNIEnv* env, jobject, jlong handle, jlong id, jint mode,
                           jint limit, jint prefixSlot, jint flags, jbyteArray text,
                           jobjectArray stops, jbyteArray grammar,
                           jfloatArray samplingFloats, jintArray samplingInts,
                           jlong seed) noexcept {
    if (id <= 0 || mode < 0 || limit <= 0 || prefixSlot < 0 ||
        static_cast<uint32_t>(prefixSlot) >= ML2_MAX_PREFIX_SLOTS || flags < 0) {
        return ML2_INVALID;
    }
    Bytes input(env, text);
    if (!input.data()) return ML2_INVALID;
    Stops stopList(env, stops);
    if (!stopList.valid()) return ML2_INVALID;
    Bytes grammarBytes(env, grammar);
    if (grammar && !grammarBytes.data()) return ML2_INVALID;
    ml2_sampling sampling{};
    const ml2_sampling* samplingPtr = nullptr;
    if (!readSampling(env, samplingFloats, samplingInts, seed, sampling, samplingPtr)) {
        return ML2_INVALID;
    }
    const ml2_request_v2 request{
        sizeof(ml2_request_v2),
        ML2_ABI_VERSION,
        static_cast<uint32_t>(mode),
        static_cast<uint32_t>(limit),
        static_cast<uint64_t>(id),
        static_cast<uint32_t>(prefixSlot),
        static_cast<uint32_t>(flags),
        stopList.data(),
        stopList.size(),
        0,
        grammarBytes.size() > 0 ? grammarBytes.data() : nullptr,
        grammarBytes.size(),
        0,
        samplingPtr
    };
    return ml2_submit_v2(handle, &request, input.data(), input.size());
}

JNI_METHOD(jint, submitTokens)(JNIEnv* env, jobject, jlong handle, jlong id,
                               jint limit, jint prefixSlot, jint flags, jintArray ids,
                               jobjectArray stops, jbyteArray grammar,
                               jfloatArray samplingFloats, jintArray samplingInts,
                               jlong seed) noexcept {
    if (id <= 0 || limit <= 0 || prefixSlot < 0 ||
        static_cast<uint32_t>(prefixSlot) >= ML2_MAX_PREFIX_SLOTS || flags < 0) {
        return ML2_INVALID;
    }
    Ints tokenIds(env, ids);
    if (!tokenIds.data() || tokenIds.size() == 0) return ML2_INVALID;
    Stops stopList(env, stops);
    if (!stopList.valid()) return ML2_INVALID;
    Bytes grammarBytes(env, grammar);
    if (grammar && !grammarBytes.data()) return ML2_INVALID;
    ml2_sampling sampling{};
    const ml2_sampling* samplingPtr = nullptr;
    if (!readSampling(env, samplingFloats, samplingInts, seed, sampling, samplingPtr)) {
        return ML2_INVALID;
    }
    const ml2_request_v2 request{
        sizeof(ml2_request_v2),
        ML2_ABI_VERSION,
        ML2_COMPLETE,
        static_cast<uint32_t>(limit),
        static_cast<uint64_t>(id),
        static_cast<uint32_t>(prefixSlot),
        static_cast<uint32_t>(flags),
        stopList.data(),
        stopList.size(),
        0,
        grammarBytes.size() > 0 ? grammarBytes.data() : nullptr,
        grammarBytes.size(),
        0,
        samplingPtr
    };
    return ml2_submit_tokens_v1(handle, &request, tokenIds.data(), tokenIds.size());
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

JNI_METHOD(jint, preparePrefixV2)(JNIEnv* env, jobject, jlong handle, jlong id, jint mode,
                                  jint slot, jbyteArray text, jbyteArray path) noexcept {
    if (id <= 0 || mode < 0 || slot < 0 ||
        static_cast<uint32_t>(slot) >= ML2_MAX_PREFIX_SLOTS) return ML2_INVALID;
    Bytes input(env, text);
    if (!input.data()) return ML2_INVALID;
    Bytes file(env, path);
    if (!file.data()) return ML2_INVALID;
    const ml2_request request{sizeof(ml2_request), ML2_ABI_VERSION,
                              static_cast<uint32_t>(mode), 1, static_cast<uint64_t>(id)};
    return ml2_prepare_prefix_v2(handle, &request, static_cast<uint32_t>(slot),
                                 input.data(), input.size(), file.data(), file.size());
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

JNI_METHOD(jint, setPrefixSlot)(JNIEnv*, jobject, jlong handle, jint slot) noexcept {
    if (slot < 0 || static_cast<uint32_t>(slot) >= ML2_MAX_PREFIX_SLOTS) return ML2_INVALID;
    return ml2_set_prefix_slot_v1(handle, static_cast<uint32_t>(slot));
}

JNI_METHOD(jint, clearPrefixSlot)(JNIEnv*, jobject, jlong handle, jint slot) noexcept {
    if (slot < 0 || static_cast<uint32_t>(slot) >= ML2_MAX_PREFIX_SLOTS) return ML2_INVALID;
    return ml2_clear_prefix_slot_v1(handle, static_cast<uint32_t>(slot));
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
    return env->ExceptionCheck() ? ML2_INTERNAL : ML2_OK;
}

static jint publishV2(JNIEnv* env, jint rc, const ml2_event_v2& event, jlongArray info,
                      jbyteArray payload) noexcept {
    if (rc != ML2_OK) return rc;
    if (event.length > ML2_EVENT_BYTES) return ML2_INTERNAL;
    uint32_t logprobBits = 0;
    if (event.has_logprob) {
        std::memcpy(&logprobBits, &event.logprob, sizeof(logprobBits));
    }
    const std::array<jlong, 11> fields{
        static_cast<jlong>(event.request_id),
        static_cast<jlong>(event.kind),
        static_cast<jlong>(event.length),
        static_cast<jlong>(event.generated),
        static_cast<jlong>(event.prompt_tokens),
        static_cast<jlong>(event.ended),
        static_cast<jlong>(event.elapsed_us),
        static_cast<jlong>(event.first_token_us),
        static_cast<jlong>(event.token_id),
        static_cast<jlong>(event.has_logprob),
        static_cast<jlong>(logprobBits)};
    env->SetLongArrayRegion(info, 0, static_cast<jsize>(fields.size()), fields.data());
    if (env->ExceptionCheck()) return ML2_INTERNAL;
    env->SetByteArrayRegion(payload, 0, static_cast<jsize>(event.length),
                            reinterpret_cast<const jbyte*>(event.bytes));
    return env->ExceptionCheck() ? ML2_INTERNAL : ML2_OK;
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

JNI_METHOD(jint, pollV2)(JNIEnv* env, jobject, jlong handle, jlongArray info,
                         jbyteArray payload) noexcept {
    if (!info || !payload || env->GetArrayLength(info) < 11 ||
        env->GetArrayLength(payload) < static_cast<jsize>(ML2_EVENT_BYTES)) return ML2_INVALID;
    ml2_event_v2 event{};
    event.size = sizeof(event);
    event.version = ML2_ABI_VERSION;
    const auto rc = ml2_poll_v2(handle, &event);
    return publishV2(env, rc, event, info, payload);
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

JNI_METHOD(jint, awaitEventV2)(JNIEnv* env, jobject, jlong handle, jint timeoutMs,
                               jlongArray info, jbyteArray payload) noexcept {
    if (!info || !payload || env->GetArrayLength(info) < 11 ||
        env->GetArrayLength(payload) < static_cast<jsize>(ML2_EVENT_BYTES)) return ML2_INVALID;
    ml2_event_v2 event{};
    event.size = sizeof(event);
    event.version = ML2_ABI_VERSION;
    const auto timeout = static_cast<uint32_t>(timeoutMs < 0 ? 0 : timeoutMs);
    const auto rc = ml2_wait_event_v2(handle, timeout, &event);
    return publishV2(env, rc, event, info, payload);
}

JNI_METHOD(jint, cancel)(JNIEnv*, jobject, jlong handle, jlong id) noexcept {
    return ml2_cancel_v1(handle, id);
}
JNI_METHOD(jint, trim)(JNIEnv*, jobject, jlong handle) noexcept {
    return ml2_trim_v1(handle);
}
JNI_METHOD(jint, trimLight)(JNIEnv*, jobject, jlong handle) noexcept {
    return ml2_trim_light_v1(handle);
}
JNI_METHOD(jint, close)(JNIEnv*, jobject, jlong handle) noexcept {
    return ml2_close_v1(handle);
}
