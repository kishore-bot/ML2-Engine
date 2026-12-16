#include "prefix128.hpp"
#include <array>
#include <cassert>

using namespace ml2;
using Shape = std::vector<uint32_t>;
struct Fixture {
    std::array<Shape, 6> dims;
    Qnn_Tensor_t tensors[6]{};
    explicit Fixture(bool transpose = false, uint32_t context = 5) {
        dims[0] = {1, 1};
        dims[1] = {1};
        dims[2] = {1, 1, 1, context};
        dims[3] = transpose ? Shape{60, 3, 64, context - 1} : Shape{60, context - 1, 3, 64};
        dims[4] = {1, vocab};
        dims[5] = {60, 1, 3, 64};
        const char* names[] = {"tokens", "position", "mask", "past", "logits", "delta"};
        for (size_t i = 0; i < 6; ++i) {
            tensors[i].version = QNN_TENSOR_VERSION_1;
            auto& t = tensors[i].v1;
            t.name = names[i];
            t.rank = dims[i].size();
            t.dimensions = dims[i].data();
            t.type = i < 4 ? QNN_TENSOR_TYPE_APP_WRITE : QNN_TENSOR_TYPE_APP_READ;
            t.dataFormat = QNN_TENSOR_DATA_FORMAT_DENSE;
            t.dataType = i < 2 ? QNN_DATATYPE_INT_32 : QNN_DATATYPE_FLOAT_32;
        }
        auto& cache = tensors[3].v1;
        cache.dataType = QNN_DATATYPE_UFIXED_POINT_16;
        auto& q = cache.quantizeParams;
        q.encodingDefinition = QNN_DEFINITION_DEFINED;
        q.quantizationEncoding = QNN_QUANTIZATION_ENCODING_SCALE_OFFSET;
        q.scaleOffsetEncoding = {.5f, -32768};
    }
    template <class F> void run(F f) {
        size_t budget = 512u << 20;
        Bindings in(tensors, 4, false, budget, true);
        Bindings out(tensors + 4, 2, true, budget, true);
        Decoder d(in, out);
        f(d, in, out);
    }
};
template <class F> void rejects(F f) {
    try {
        f();
    } catch (const std::runtime_error&) {
        return;
    }
    throw std::runtime_error("expected rejection");
}
template <class T> void write(Slot& s, size_t i, T v) {
    std::memcpy(s.bytes.get() + i * sizeof(T), &v, sizeof(T));
}

#include "test-prefix128.hpp"

int main() {
    test_prefix128();
    for (bool transposed : {false, true}) {
        Fixture(transposed).run([&](Decoder& d, Bindings& in, Bindings& out) {
            Tensor mask(in, "mask"), cache(in, "past"), token(in, "tokens"), position(in, "position");
            unsigned step = 0;
            auto execute = [&] {
                constexpr uint32_t expected[] = {1, 2, 7};
                assert(step < 3);
                assert(token.get<uint32_t>(0) == expected[step]);
                assert(position.get<uint32_t>(0) == step);
                for (size_t i = 0; i < 5; ++i)
                    assert(mask.read(i) == ((i < step || i == 4) ? 0 : -100));
                for (size_t plane = 0; plane < 60; ++plane)
                    for (size_t p = 0; p < 4; ++p) {
                        size_t i =
                            transposed ? (plane * width + 17) * 4 + p : (plane * 4 + p) * width + 17;
                        assert(cache.read(i) == (p < step ? float(plane + p + 1) : 0.f));
                    }
                for (size_t plane = 0; plane < 60; ++plane)
                    write(out.slots[1], plane * width + 17, float(plane + step + 1));
                write(out.slots[0], 7, 1.f);
                write(out.slots[0], 8, 1.f);
                if (step == 2)
                    write(out.slots[0], 42, 2.f);
                ++step;
            };
            rejects([&] { generate(d, {1, 2}, 4, {}, execute); });
            rejects([&] { generate(d, {vocab}, 1, {}, execute); });
            rejects([&] { generate(d, {1}, 1, {vocab}, execute); });
            auto result = generate(d, {1, 2}, 3, {41, 42}, execute);
            assert(step == 3 && result.ended && result.ids == Shape{7});
        });
    }
    Fixture().run([](Decoder& d, Bindings& in, Bindings& out) {
        Tensor cache(in, "past");
        auto exec = [] {};
        write(out.slots[1], 0, 2.f);
        write(out.slots[1], planes * width - 1, NAN);
        rejects([&] { d.step(2, exec); });
        assert(cache.read(0) == 0);
        write(out.slots[1], planes * width - 1, 0.f);
        write(out.slots[0], 4, INFINITY);
        rejects([&] { d.step(2, exec); });
        assert(cache.read(0) == 0);
        write(out.slots[0], 4, 2.f);
        assert(d.step(2, exec) == 4 && cache.read(0) == 2);
    });
    for (bool interleaved : {false, true}) {
        Fixture(interleaved).run([&](Decoder& d, Bindings& in, Bindings& out) {
            Tensor token(in, "tokens");
            unsigned call = 0;
            auto exec = [&] {
                constexpr uint32_t expected[] = {5, 6, 8};
                assert(token.get<uint32_t>(0) == expected[call]);
                write(out.slots[0], 7, 5.f);
                write(out.slots[0], 8, call == 1 ? 4.5f : 5.f);
                write(out.slots[1], width * 42 + 17, call == 1 ? 0.26f : 0.125f);
                ++call;
            };
            rejects([&] { compare(d, {1, 2}, 2, exec); });
            rejects([&] { compare(d, {1, 2}, 0, exec); });
            rejects([&] { compare(d, {1, 2, vocab}, 2, exec); });
            rejects([&] { compare(d, Shape(6, 1), 2, exec); });
            assert(call == 0);
            const auto rows = compare(d, {5, 6, 8, 7}, 2, exec);
            assert(call == 3 && rows.size() == 3 && rows[0].expected == vocab);
            assert(rows[1].best == 7 && rows[1].second == 8 && rows[1].expected == 8);
            assert(rows[1].expected_score == 4.5f && rows[1].best_score == 5.f);
            assert(rows[1].kv_clipped == 0 && std::abs(rows[1].kv_max_error - 0.24) < 1e-6);
            assert(rows[1].max_error_plane == 42 && rows[1].blocked_mask == -100);
            assert(rows[2].best == 7 && rows[2].expected == 7 && rows[2].second == 8);
            assert(rows[2].kv_clipped == 0 && rows[2].kv_max_error == 0.125);
        });
    }
    Fixture().run([](Decoder& d, Bindings&, Bindings& out) {
        std::vector<StepAudit> trace;
        auto result = generate(d, {4}, 2, {}, [&] { write(out.slots[0], 7, 4.f); }, &trace);
        assert(trace.size() == 2 && trace[0].input == 4 && trace[1].input == 7);
        assert(trace[0].expected == vocab && result.ids == Shape({7,7}));
    });
    for (bool transposed : {false, true}) {
        Fixture(transposed).run([](Decoder& d, Bindings& in, Bindings& out) {
            Tensor cache(in, "past"), mask(in, "mask");
            auto execute = [] {};
            write(out.slots[1], 0, 11.f);
            write(out.slots[1], planes * width - 1, 40000.f);
            rejects([&] { d.step(12, execute); });
            rejects([&] { compare(d, {12, 1}, 1, execute); });
            assert(cache.read(0) == 0 && mask.read(0) == -100.f);
            write(out.slots[1], planes * width - 1, 0.f);
            write(in.slots[2], 1, 0.f); // Expose a future key before its turn.
            StepAudit audit;
            rejects([&] { d.step(12, execute, &audit); });
            assert(cache.read(0) == 0);
            write(in.slots[2], 1, -100.f);
            d.step(12, execute, &audit);
            assert(audit.position == 0 && cache.read(0) == 11.f);
        });
    }
    Fixture bad;
    bad.tensors[1].v1.name = "tokens";
    rejects([&] { bad.run([](auto&...) {}); });
    Fixture range;
    range.tensors[3].v1.quantizeParams.scaleOffsetEncoding.offset = 1;
    rejects([&] { range.run([](auto&...) {}); });
    Fixture overflow;
    overflow.tensors[3].v1.quantizeParams.scaleOffsetEncoding.scale = 2.e38f;
    overflow.run([](Decoder& d, Bindings& in, Bindings& out) {
        auto exec = [] {};
        write(out.slots[1], 0, 3.2e38f); // rounds to 2 * scale, beyond FP32
        rejects([&] { d.step(2, exec); });
        assert(Tensor(in, "past").read(0) == 0 && Tensor(in, "mask").read(0) == -100.f);
    });
    Fixture(false, 8192).run([](Decoder& d, Bindings& in, Bindings&) {
        Tensor cache(in, "past");
        assert(d.capacity == 8192 && cache.read(planes * 8191 * width - 1) == 0);
        uint32_t n = 0;
        auto result = generate(d, Shape(7168, 1), 1024, {}, [&] { ++n; });
        assert(n == 8191 && !result.ended && result.ids.size() == 1024);
    });
    std::puts("PASS decoder ABI, two KV layouts, zero point, masking, EOS, ties, numeric failures, "
              "bounds and synthetic 7168+1024");
}
