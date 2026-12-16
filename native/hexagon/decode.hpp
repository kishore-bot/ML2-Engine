#pragma once
#include "tensors.hpp"
#include <algorithm>
#include <array>
#include <bit>
#include <charconv>
#include <chrono>
#include <cinttypes>
#include <limits>
#include <span>
#include <string_view>

namespace ml2 {
constexpr uint32_t vocab = 49152, planes = 60, width = 3 * 64;
static_assert(std::endian::native == std::endian::little);

inline uint32_t number(std::string_view arg) {
    uint32_t n{};
    auto end = arg.data() + arg.size();
    const auto parsed = std::from_chars(arg.data(), end, n);
    require(parsed.ec == std::errc{} && parsed.ptr == end, "invalid integer");
    return n;
}
inline std::vector<uint32_t> read_ids(const char* path) {
    bool file = std::string_view(path) != "-";
    std::vector<uint32_t> ids(8193);
    auto f = file ? std::fopen(path, "rb") : stdin;
    require(f, "cannot open token file");
    auto size = std::fread(ids.data(), 1, ids.size() * 4, f);
    bool ok = !std::ferror(f);
    if (file)
        std::fclose(f);
    require(ok && size && size % 4 == 0 && size <= 8192 * 4, "expected 1..8192 raw u32 token IDs");
    ids.resize(size / 4);
    return ids;
}

struct Tensor {
    Slot* slot{};
    Qnn_DataType_t type{};
    std::vector<uint32_t> dims;
    float scale = 1;
    int32_t offset = 0;
    uint32_t bytes = 0;

    explicit Tensor(Bindings& b, std::string_view name) {
        for (size_t i = 0; i < b.slots.size(); ++i) {
            auto visit = [&](const auto& t) {
                if (t.name != name)
                    return;
                require(!slot, "duplicate decoder tensor");
                slot = &b.slots[i];
                dims.assign(t.dimensions, t.dimensions + t.rank);
                type = t.dataType;
                auto fmt = format(type);
                bytes = fmt.width;
                if (fmt.scaled) {
                    scale = t.quantizeParams.scaleOffsetEncoding.scale;
                    offset = t.quantizeParams.scaleOffsetEncoding.offset;
                    require(offset >= -65535 && offset <= 32768, "invalid zero point");
                }
            };
            auto& t = b.descriptors[i];
            if (t.version == QNN_TENSOR_VERSION_1)
                visit(t.v1);
            else
                visit(t.v2);
        }
        require(slot, "missing decoder tensor " + std::string(name));
    }
    bool real() const {
        return type == QNN_DATATYPE_FLOAT_32 || type == QNN_DATATYPE_FLOAT_16 || format(type).scaled;
    }
    template <class T> T get(size_t i) const {
        T v;
        std::memcpy(&v, slot->bytes.get() + i * sizeof(T), sizeof(T));
        return v;
    }
    float read(size_t i) const {
        switch (type) {
        case QNN_DATATYPE_FLOAT_32:
            return get<float>(i);
        case QNN_DATATYPE_FLOAT_16:
            return static_cast<float>(get<_Float16>(i));
        case QNN_DATATYPE_UFIXED_POINT_16:
            return (get<uint16_t>(i) + offset) * scale;
        case QNN_DATATYPE_SFIXED_POINT_16:
            return (get<int16_t>(i) + offset) * scale;
        case QNN_DATATYPE_UFIXED_POINT_8:
            return (get<uint8_t>(i) + offset) * scale;
        case QNN_DATATYPE_SFIXED_POINT_8:
            return (get<int8_t>(i) + offset) * scale;
        default:
            throw std::runtime_error("invalid decoder data type");
        }
    }
    template <class T> bool fixed(unsigned char* ptr, float value, bool strict) const {
        double raw = std::nearbyint(double(value) / scale) - offset;
        double code = std::clamp(raw, double(std::numeric_limits<T>::lowest()),
                                 double(std::numeric_limits<T>::max()));
        if (strict && (raw != code || (value < 0 && code + offset >= 0)))
            throw std::runtime_error("quantization cannot encode mask or zero");
        T v = static_cast<T>(code);
        if (!std::isfinite(float(v + offset) * scale))
            throw std::runtime_error("nonfinite reconstructed tensor value");
        std::memcpy(ptr, &v, sizeof(v));
        return raw != code;
    }
    // Report clipping separately from ordinary rounding, for state diagnostics.
    bool encode(unsigned char* ptr, float value, bool strict = false) const {
        switch (type) {
        case QNN_DATATYPE_FLOAT_32:
            std::memcpy(ptr, &value, 4);
            return false;
        case QNN_DATATYPE_FLOAT_16: {
            _Float16 v = static_cast<_Float16>(value);
            if (!std::isfinite(float(v)))
                throw std::runtime_error("fp16 overflow");
            std::memcpy(ptr, &v, 2);
            return false;
        }
        case QNN_DATATYPE_UFIXED_POINT_16:
            return fixed<uint16_t>(ptr, value, strict);
        case QNN_DATATYPE_SFIXED_POINT_16:
            return fixed<int16_t>(ptr, value, strict);
        case QNN_DATATYPE_UFIXED_POINT_8:
            return fixed<uint8_t>(ptr, value, strict);
        case QNN_DATATYPE_SFIXED_POINT_8:
            return fixed<int8_t>(ptr, value, strict);
        default:
            throw std::runtime_error("invalid decoder data type");
        }
    }
    void clear() const {
        auto p = slot->bytes.get();
        encode(p, 0, true);
        for (size_t filled = bytes; filled < slot->size; filled *= 2)
            std::memcpy(p + filled, p, std::min(filled, size_t(slot->size) - filled));
    }
};

// Captured only on an explicit diagnostic request. An absent reference is
// represented by vocab, outside the range of any valid input or output ID.
struct StepAudit {
    static constexpr uint64_t basis = 14695981039346656037ULL;
    static void mix(uint64_t& hash, float value) {
        for (auto byte : std::bit_cast<std::array<uint8_t, 4>>(value))
            hash = (hash ^ byte) * 1099511628211ULL;
    }
    uint32_t position{}, input{}, best{}, second{}, expected = vocab;
    float best_score{}, second_score{}, expected_score{}, blocked_mask{};
    uint32_t kv_clipped{}, max_error_plane{};
    double kv_max_error{};
    uint32_t ar = 1, call_position{};
    uint64_t mask_hash{}, logits_hash = basis, delta_hash = basis, kv_hash = basis;

    void cache(float delta, float stored, uint32_t plane) {
        if (!std::isfinite(stored))
            throw std::runtime_error("nonfinite KV state");
        mix(delta_hash, delta);
        mix(kv_hash, stored);
        double error = std::abs(double(delta) - stored);
        if (error > kv_max_error) {
            kv_max_error = error;
            max_error_plane = plane;
        }
    }

    void print(FILE* file) const {
        std::fprintf(file,
            "htp_step=%u input=%u top1=%u score=%.9g top2=%u second=%.9g margin=%.9g "
            "blocked_mask=%.9g kv_clipped=%u kv_max_error=%.9g kv_plane=%u",
            position, input, best, best_score, second, second_score,
            double(best_score) - second_score, blocked_mask, kv_clipped, kv_max_error, max_error_plane);
        std::fprintf(file,
            " ar=%u call_position=%u mask=%s visible=%u mask_hash=%016" PRIx64
            " logits_hash=%016" PRIx64 " delta_hash=%016" PRIx64 " kv_hash=%016" PRIx64,
            ar, call_position, ar == 1 ? "external" : "internal", position + 1,
            mask_hash, logits_hash, delta_hash, kv_hash);
        if (expected < vocab)
            std::fprintf(file, " expected=%u expected_score=%.9g gap=%.9g match=%d",
                         expected, expected_score, double(best_score) - expected_score, int(best == expected));
        std::fputc('\n', file);
    }
};

inline uint32_t select_token(const Tensor& logits, uint32_t row, StepAudit* audit) {
    uint32_t best = 0;
    float high = -std::numeric_limits<float>::infinity();
    if (audit) audit->second_score = high;
    for (uint32_t i = 0; i < vocab; ++i) {
        float score = logits.read(size_t(row) * vocab + i);
        if (!std::isfinite(score))
            throw std::runtime_error("nonfinite logits");
        if (audit) {
            StepAudit::mix(audit->logits_hash, score);
            if (i == audit->expected) audit->expected_score = score;
            if (score > high) {
                audit->second = best;
                audit->second_score = high;
            } else if (score > audit->second_score) {
                audit->second_score = score;
                audit->second = i;
            }
        }
        if (score > high) {
            high = score;
            best = i;
        }
    }
    if (audit) {
        audit->best = best;
        audit->best_score = high;
    }
    return best;
}

// Neither path may commit a partially converted or saturated cache row.
inline void stage_value(const Tensor& past, unsigned char* ptr, float value,
                        uint32_t position, uint32_t plane) {
    if (!std::isfinite(value))
        throw std::runtime_error("nonfinite KV output");
    if (past.encode(ptr, value))
        throw std::runtime_error("kv_clipped=1 position=" + std::to_string(position) +
                                 " kv_plane=" + std::to_string(plane));
}

// Static one-token SmolLM2 graph exported by Ml Engine scripts/htp/export_kv.py.
// The last mask entry attends to the current token. Only prior slots are cached.
class Decoder {
    friend class Prefix128;
    Tensor token, position, mask, past, logits, delta;
    std::vector<unsigned char> stage;
    uint32_t used = 0;
    bool interleaved;
    float blocked_mask;

  public:
    uint32_t capacity;
    Decoder(Bindings& inputs, Bindings& outputs)
        : token(inputs, "tokens"), position(inputs, "position"), mask(inputs, "mask"),
          past(inputs, "past"), logits(outputs, "logits"), delta(outputs, "delta") {
        using D = std::vector<uint32_t>;
        auto id = [](auto& t) {
            return t.type == QNN_DATATYPE_INT_32 || t.type == QNN_DATATYPE_UINT_32;
        };
        require(inputs.slots.size() == 4 && outputs.slots.size() == 2 && token.dims == D{1, 1} &&
                    position.dims == D{1} && id(token) && id(position) && logits.dims == D{1, vocab} &&
                    mask.real() && past.real() && delta.real() && logits.real(),
                "unsupported decoder ABI");
        capacity = mask.slot->size / mask.bytes;
        require(capacity >= 2 && capacity <= 8192 &&
                    (mask.dims == D{1, 1, 1, capacity} || mask.dims == D{1, 1, capacity, 1}),
                "invalid mask shape");
        interleaved = past.dims == D{planes, 3, 64, capacity - 1};
        require((interleaved || past.dims == D{planes, capacity - 1, 3, 64}) &&
                    (delta.dims == D{planes, 1, 3, 64} || delta.dims == D{planes, 3, 64, 1}),
                "invalid KV layout");
        stage.resize(planes * width * past.bytes);
        inputs.bind();
        outputs.bind();
        past.clear();
        for (size_t i = 0; i < capacity - 1; ++i)
            mask.encode(mask.slot->bytes.get() + i * mask.bytes, -100, true);
        mask.encode(mask.slot->bytes.get() + (capacity - 1) * mask.bytes, 0, true);
        blocked_mask = mask.read(0);
        require(std::isfinite(blocked_mask) && blocked_mask < 0 && mask.read(capacity - 1) == 0,
                "invalid encoded attention mask");
    }

    template <class Execute>
    uint32_t step(uint32_t input, Execute& execute, StepAudit* audit = nullptr, uint32_t expected = vocab) {
        require(input < vocab && used < capacity, "invalid token or KV position");
        std::memcpy(token.slot->bytes.get(), &input, 4);
        std::memcpy(position.slot->bytes.get(), &used, 4);
        if (audit) {
            *audit = {};
            audit->position = audit->call_position = used;
            audit->input = input;
            audit->blocked_mask = blocked_mask;
            audit->expected = expected;
            audit->mask_hash = StepAudit::basis;
            for (size_t i = 0; i < capacity; ++i) {
                float value = mask.read(i);
                if (value != (i < used || i == capacity - 1 ? 0.f : blocked_mask))
                    throw std::runtime_error("invalid attention mask before AR1 call");
                StepAudit::mix(audit->mask_hash, value);
            }
        }
        execute();
        uint32_t best = select_token(logits, 0, audit);
        for (size_t i = 0; i < planes * width; ++i)
            stage_value(past, stage.data() + i * past.bytes, delta.read(i), used, i / width);
        // Commit only after all outputs pass. No full-cache readback or copy.
        if (used + 1 < capacity) {
            size_t slots = capacity - 1;
            auto dst = past.slot->bytes.get();
            if (interleaved) {
                for (size_t i = 0; i < planes * width; ++i)
                    std::memcpy(dst + (i * slots + used) * past.bytes, stage.data() + i * past.bytes,
                                past.bytes);
            } else {
                size_t row = width * past.bytes;
                for (size_t i = 0; i < planes; ++i)
                    std::memcpy(dst + (i * slots + used) * row, stage.data() + i * row, row);
            }
            if (audit) {
                // Read the committed cache via its actual encoding and layout.
                for (size_t i = 0; i < planes * width; ++i) {
                    size_t index = interleaved ? i * slots + used
                                               : (i / width * slots + used) * width + i % width;
                    audit->cache(delta.read(i), past.read(index), i / width);
                }
            }
            mask.encode(mask.slot->bytes.get() + used * mask.bytes, 0, true);
        }
        ++used;
        return best;
    }
};

struct Prediction {
    std::vector<uint32_t> ids;
    bool ended = false;
    double ttft = 0, elapsed = 0;
};
using Clock = std::chrono::steady_clock;
using Millis = std::chrono::duration<double, std::milli>;
using Reference = std::span<const uint32_t>;

inline void validate_prompt(const Decoder& decoder, const std::vector<uint32_t>& prompt,
                            uint32_t limit, const std::vector<uint32_t>& stop,
                            Reference reference = {}) {
    require(limit > 0 && limit <= decoder.capacity && !prompt.empty() &&
                prompt.size() <= decoder.capacity - limit,
            "context budget exceeded");
    for (auto id : prompt)
        require(id < vocab, "invalid prompt token");
    for (auto id : stop)
        require(id < vocab, "invalid EOS token");
    if (!reference.empty()) {
        require(reference.size() == limit && stop.empty(), "invalid replay target count");
        for (auto id : reference)
            require(id < vocab, "invalid reference token");
    }
}

template <class Step>
Prediction finish_prediction(uint32_t next, uint32_t limit, const std::vector<uint32_t>& stop,
                             Clock::time_point start, Step& step, Reference reference) {
    Prediction result;
    result.ids.reserve(limit);
    result.ttft = Millis(Clock::now() - start).count();
    if (!reference.empty()) {
        // Consume the reference even after a mismatch. The final ID is a target only.
        for (size_t i = 1; i < reference.size(); ++i)
            step(reference[i - 1], reference[i]);
    } else {
        while (true) {
            if (std::find(stop.begin(), stop.end(), next) != stop.end()) {
                result.ended = true;
                break;
            }
            result.ids.push_back(next);
            if (result.ids.size() == limit)
                break;
            next = step(next, vocab);
        }
    }
    result.elapsed = Millis(Clock::now() - start).count();
    return result;
}

template <class Execute>
Prediction generate(Decoder& decoder, const std::vector<uint32_t>& prompt, uint32_t limit,
                    const std::vector<uint32_t>& stop, Execute execute,
                    std::vector<StepAudit>* trace = nullptr, Reference reference = {}) {
    validate_prompt(decoder, prompt, limit, stop, reference);
    auto start = Clock::now();
    uint32_t next{};
    auto step = [&](uint32_t id, uint32_t expected) {
        return decoder.step(id, execute, trace ? &trace->emplace_back() : nullptr, expected);
    };
    for (size_t i = 0; i < prompt.size(); ++i)
        next = step(prompt[i], i + 1 == prompt.size() && !reference.empty() ? reference.front() : vocab);
    return finish_prediction(next, limit, stop, start, step, reference);
}

inline std::vector<uint32_t> split_reference(std::vector<uint32_t>& ids, uint32_t prompt_length) {
    require(prompt_length && prompt_length < ids.size(), "expected prompt followed by reference IDs");
    std::vector<uint32_t> reference(ids.begin() + prompt_length, ids.end());
    ids.resize(prompt_length);
    return reference;
}

template <class Execute>
std::vector<StepAudit> compare(Decoder& decoder, std::vector<uint32_t> ids,
                               uint32_t prompt_length, Execute execute) {
    auto reference = split_reference(ids, prompt_length);
    std::vector<StepAudit> rows;
    generate(decoder, ids, reference.size(), {}, execute, &rows, reference);
    return rows;
}
} // namespace ml2
