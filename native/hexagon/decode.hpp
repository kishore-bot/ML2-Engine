#pragma once
#include "tensors.hpp"
#include <algorithm>
#include <bit>
#include <charconv>
#include <chrono>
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
    uint32_t position{}, input{}, best{}, second{}, expected = vocab;
    float best_score{}, second_score{}, expected_score{}, blocked_mask{};
    uint32_t kv_clipped{}, max_error_plane{};
    double kv_max_error{};

    void print(FILE* file) const {
        std::fprintf(file,
            "htp_step=%u input=%u top1=%u score=%.9g top2=%u second=%.9g margin=%.9g "
            "blocked_mask=%.9g kv_clipped=%u kv_max_error=%.9g kv_plane=%u",
            position, input, best, best_score, second, second_score,
            double(best_score) - second_score, blocked_mask, kv_clipped, kv_max_error, max_error_plane);
        if (expected < vocab)
            std::fprintf(file, " expected=%u expected_score=%.9g gap=%.9g match=%d",
                         expected, expected_score, double(best_score) - expected_score, int(best == expected));
        std::fputc('\n', file);
    }
};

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
        execute();
        uint32_t best = 0;
        float high = -std::numeric_limits<float>::infinity();
        for (uint32_t i = 0; i < vocab; ++i) {
            float score = logits.read(i);
            if (!std::isfinite(score))
                throw std::runtime_error("nonfinite logits");
            if (score > high) {
                best = i;
                high = score;
            }
        }
        if (audit) {
            *audit = {};
            audit->position = used;
            audit->input = input;
            audit->best = best;
            audit->best_score = high;
            audit->blocked_mask = blocked_mask;
            audit->expected = expected;
            if (expected < vocab)
                audit->expected_score = logits.read(expected);
            audit->second_score = -std::numeric_limits<float>::infinity();
            for (uint32_t i = 0; i < vocab; ++i) {
                float score = logits.read(i);
                if (i != best && score > audit->second_score) {
                    audit->second_score = score;
                    audit->second = i;
                }
            }
        }
        for (size_t i = 0; i < planes * width; ++i) {
            float value = delta.read(i);
            if (!std::isfinite(value))
                throw std::runtime_error("nonfinite KV output");
            bool clipped = past.encode(stage.data() + i * past.bytes, value);
            if (audit && clipped)
                ++audit->kv_clipped;
        }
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
                    double error = std::abs(double(delta.read(i)) - past.read(index));
                    if (error > audit->kv_max_error) {
                        audit->kv_max_error = error;
                        audit->max_error_plane = i / width;
                    }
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
inline void validate_prompt(const Decoder& decoder, const std::vector<uint32_t>& prompt,
                            uint32_t limit, const std::vector<uint32_t>& stop) {
    require(limit > 0 && limit <= decoder.capacity && !prompt.empty() &&
                prompt.size() <= decoder.capacity - limit,
            "context budget exceeded");
    for (auto id : prompt)
        require(id < vocab, "invalid prompt token");
    for (auto id : stop)
        require(id < vocab, "invalid EOS token");
}

template <class Step>
Prediction finish_prediction(uint32_t next, uint32_t limit, const std::vector<uint32_t>& stop,
                             Clock::time_point start, Step& step) {
    Prediction result;
    result.ids.reserve(limit);
    result.ttft = Millis(Clock::now() - start).count();
    while (true) {
        if (std::find(stop.begin(), stop.end(), next) != stop.end()) {
            result.ended = true;
            break;
        }
        result.ids.push_back(next);
        if (result.ids.size() == limit)
            break;
        next = step(next);
    }
    result.elapsed = Millis(Clock::now() - start).count();
    return result;
}

template <class Execute>
Prediction generate(Decoder& decoder, const std::vector<uint32_t>& prompt, uint32_t limit,
                    const std::vector<uint32_t>& stop, Execute execute,
                    std::vector<StepAudit>* trace = nullptr) {
    validate_prompt(decoder, prompt, limit, stop);
    auto start = Clock::now();
    uint32_t next{};
    auto step = [&](uint32_t id) {
        return decoder.step(id, execute, trace ? &trace->emplace_back() : nullptr);
    };
    for (auto id : prompt)
        next = step(id);
    return finish_prediction(next, limit, stop, start, step);
}

// Always consume the reference history, even after a prediction mismatch.
// One ID must follow the prompt. The final ID is a target, never an input.
template <class Execute>
std::vector<StepAudit> compare(Decoder& decoder, const std::vector<uint32_t>& ids,
                               uint32_t prompt_length, Execute execute) {
    require(prompt_length && prompt_length < ids.size() && ids.size() <= decoder.capacity,
            "expected prompt followed by reference IDs within context");
    for (auto id : ids)
        require(id < vocab, "invalid reference token");
    std::vector<StepAudit> rows(ids.size() - 1);
    for (size_t i = 0; i < rows.size(); ++i)
        decoder.step(ids[i], execute, &rows[i], i + 1 >= prompt_length ? ids[i + 1] : vocab);
    return rows;
}
} // namespace ml2
