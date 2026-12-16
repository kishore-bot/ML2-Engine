#pragma once
#include "decode.hpp"

namespace ml2 {
// Opt-in export_kv.py --chunk 128. The graph owns the causal mask. Its
// compact C-128 cache occupies the start of the decoder's C-1 allocation.
class Prefix128 {
    static constexpr uint32_t chunk = 128;
    Decoder& decoder;
    Tensor token, position, past, logits, delta;
    bool delta_interleaved;
    std::vector<unsigned char> stage;
    bool started = false;

    static bool layout(const Tensor& tensor, uint32_t slots) {
        using D = std::vector<uint32_t>;
        if (tensor.dims == D{planes, 3, 64, slots}) return true;
        require(tensor.dims == D{planes, slots, 3, 64}, "invalid AR128 KV dimensions");
        return false;
    }

    // Validate all outputs, then append in the chosen cache layout. No
    // partially converted chunk is visible if quantization or validation fails.
    uint32_t stage_outputs() {
        uint32_t best = 0;
        float high = -std::numeric_limits<float>::infinity();
        for (size_t i = 0; i < size_t(chunk) * vocab; ++i) {
            float score = logits.read(i);
            if (!std::isfinite(score))
                throw std::runtime_error("nonfinite AR128 logits");
            if (i >= size_t(chunk - 1) * vocab && score > high) {
                best = i % vocab;
                high = score;
            }
        }
        for (size_t plane = 0; plane < planes; ++plane) {
            for (size_t t = 0; t < chunk; ++t) {
                for (size_t lane = 0; lane < width; ++lane) {
                    auto index = [&](bool interleaved) {
                        return interleaved ? (plane * width + lane) * chunk + t
                                           : (plane * chunk + t) * width + lane;
                    };
                    float x = delta.read(index(delta_interleaved));
                    if (!std::isfinite(x) ||
                        past.encode(stage.data() + index(decoder.interleaved) * past.bytes, x))
                        throw std::runtime_error("invalid or saturated AR128 KV transfer");
                }
            }
        }
        return best;
    }

    void append(size_t pos, bool last) {
        const size_t slots = decoder.capacity - chunk;
        const size_t target = last ? decoder.capacity - 1 : slots;
        const size_t rows = decoder.interleaved ? planes * width : planes;
        const size_t stride = (decoder.interleaved ? 1 : width) * past.bytes;
        auto base = decoder.past.slot->bytes.get();
        // Reverse traversal prevents an expanded row from clobbering the
        // following compact row. Final delta may extend beyond compact slots.
        for (size_t r = rows; r-- > 0;) {
            auto dst = base + r * target * stride;
            if (last)
                std::memmove(dst, base + r * slots * stride, pos * stride);
            std::memcpy(dst + pos * stride, stage.data() + r * chunk * stride, chunk * stride);
            if (last && target > pos + chunk) {
                // Clear future slots even when the fixed-point zero is nonzero.
                auto tail = dst + (pos + chunk) * stride;
                size_t size = (target - pos - chunk) * stride;
                past.encode(tail, 0, true);
                for (size_t n = past.bytes; n < size; n *= 2)
                    std::memcpy(tail + n, tail, std::min(n, size - n));
            }
        }
        if (last) {
            decoder.used = pos + chunk;
            for (size_t i = 0; i < decoder.used; ++i)
                decoder.mask.encode(decoder.mask.slot->bytes.get() + i * decoder.mask.bytes, 0, true);
        }
    }

public:
    Prefix128(Decoder& one, Bindings& inputs, Bindings& outputs)
        : decoder(one), token(inputs, "tokens"), position(inputs, "position"),
          past(inputs, "past"), logits(outputs, "logits"), delta(outputs, "delta") {
        using D = std::vector<uint32_t>;
        require(one.used == 0 && one.capacity > chunk && inputs.slots.size() == 3 &&
                outputs.slots.size() == 2 && token.dims == D{1, chunk} && position.dims == D{1} &&
                token.type == one.token.type && position.type == one.position.type &&
                logits.dims == D{chunk, vocab} && logits.real() && delta.real(),
                "incompatible AR128 graph");
        require(layout(past, one.capacity - chunk) == one.interleaved &&
                past.type == one.past.type && past.scale == one.past.scale &&
                past.offset == one.past.offset, "AR128 and AR1 cache bindings differ");
        delta_interleaved = layout(delta, chunk);
        stage.resize(size_t(planes) * width * chunk * past.bytes);
        inputs.bind(nullptr, past.slot, one.past.slot);
        outputs.bind();
    }

    template<class Bulk, class Switch, class Single>
    Prediction generate(const std::vector<uint32_t>& prompt, uint32_t limit,
                        const std::vector<uint32_t>& stop, Bulk bulk, Switch activate, Single single) {
        validate_prompt(decoder, prompt, limit, stop);
        require(!started && decoder.used == 0 && prompt.size() >= chunk,
                "AR128 requires a fresh decoder and at least 128 prompt tokens");
        started = true;
        auto start = Clock::now();
        uint32_t next{};
        const size_t full = prompt.size() / chunk * chunk;
        for (uint32_t pos = 0; pos < full; pos += chunk) {
            std::memcpy(position.slot->bytes.get(), &pos, sizeof(pos));
            std::memcpy(token.slot->bytes.get(), prompt.data() + pos, chunk * sizeof(uint32_t));
            bulk();
            next = stage_outputs();
            append(pos, pos + chunk == full);
        }
        activate();
        auto step = [&](uint32_t id) { return decoder.step(id, single); };
        for (size_t i = full; i < prompt.size(); ++i)
            next = step(prompt[i]);
        return finish_prediction(next, limit, stop, start, step);
    }
};
} // namespace ml2
