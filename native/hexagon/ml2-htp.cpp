#include "prefix128.hpp"

#include <chrono>
#include <cstdlib>
#include <string_view>

namespace {
using namespace ml2;

size_t io_bytes(const Bindings& bindings) {
    size_t n = 0;
    for (const auto& slot : bindings.slots) n += slot.size;
    return n;
}

// Logical binding sizes per synchronous call. QNN may share or copy buffers.
struct Execution {
    struct Call {
        uint32_t position, ar;
        size_t input, output;
        Clock::duration time;
    };
    std::vector<Call> calls;
    Clock::duration time{};
    uint32_t position = 0;

    void run(Session& session, Qnn_GraphHandle_t graph, Bindings& in, Bindings& out, uint32_t ar) {
        const auto start = Clock::now();
        session.execute(graph, in.descriptors.data(), in.descriptors.size(),
                        out.descriptors.data(), out.descriptors.size());
        const auto elapsed = Clock::now() - start;
        time += elapsed;
        calls.push_back({position, ar, io_bytes(in), io_bytes(out), elapsed});
        position += ar;
    }
};
} // namespace

int main(int argc, char** argv) try {
    using namespace ml2;
    using Clock = std::chrono::steady_clock;
    const auto started = Clock::now();
    const std::string_view mode = argc > 1 ? argv[1] : "";
    const bool chunked = mode == "decode128" || mode == "compare128";
    const bool decode = (argc >= 8 && mode == "decode128") || (argc >= 6 && mode == "decode");
    const bool replay = (argc == 8 && mode == "compare128") || (argc == 6 && mode == "compare");
    const bool run = decode || replay || (argc == 6 && std::string_view(argv[1]) == "run");
    if (!run && !(argc == 3 && std::string_view(argv[1]) == "inspect")) {
        std::fputs("ml2-htp inspect CONTEXT\nml2-htp run CONTEXT GRAPH INPUT_DIR "
                   "NEW_OUTPUT_DIR\nml2-htp decode CONTEXT GRAPH TOKEN_FILE|- MAX_NEW [EOS_ID ...]\n"
                   "ml2-htp decode128 CONTEXT GRAPH BULK_CONTEXT BULK_GRAPH TOKEN_FILE|- MAX_NEW [EOS_ID ...]\n"
                   "ml2-htp compare CONTEXT GRAPH TOKEN_FILE|- PROMPT_LENGTH\n"
                   "ml2-htp compare128 CONTEXT GRAPH BULK_CONTEXT BULK_GRAPH TOKEN_FILE|- PROMPT_LENGTH\n",
                   stderr);
        return 2;
    }

    Session session(argv[2]);
    Graph selected{};
    graphs(session.inspect(), [&](Graph g) {
        if (!run) {
            std::printf("graph=%s\n", g.name);
            size_t budget = 512u << 20;
            Bindings(g.inputs, g.ni, false, budget);
            Bindings(g.outputs, g.no, true, budget);
        } else if (std::string_view(argv[3]) == g.name) {
            require(!selected.name, "duplicate graph name");
            selected = g;
        }
    });
    if (!run) {
        require(session.release(), "metadata release failed");
        return 0;
    }

    require(selected.name, "requested graph missing");
    size_t budget = 512u << 20;
    Bindings inputs(selected.inputs, selected.ni, false, budget, decode || replay);
    Bindings outputs(selected.outputs, selected.no, true, budget, decode || replay);
    if (decode || replay) {
        const int offset = chunked ? 6 : 4;
        auto prompt = read_ids(argv[offset]);
        auto count = number(argv[offset + 1]);
        std::vector<uint32_t> stop;
        for (int i = offset + 2; i < argc; ++i)
            stop.push_back(number(argv[i]));
        Decoder decoder(inputs, outputs);
        auto reference = replay ? split_reference(prompt, count) : std::vector<uint32_t>{};
        if (replay) count = reference.size();
        validate_prompt(decoder, prompt, count, stop, reference);
        const char* flag = std::getenv("ML2_HTP_TRACE");
        const bool audit = replay || (flag && std::string_view(flag) == "1");
        std::vector<StepAudit> trace;
        if (audit) trace.reserve(prompt.size() + count);
        Execution execution;
        execution.calls.reserve(prompt.size() + count);
        Qnn_GraphHandle_t graph{};
        auto execute = [&] { execution.run(session, graph, inputs, outputs, 1); };
        Clock::time_point ready{};
        Clock::duration transition{};
        Prediction result;
        if (chunked && prompt.size() >= 128) {
            Session prefill(argv[4]);
            Graph bulk{};
            graphs(prefill.inspect(), [&](Graph g) {
                if (std::string_view(argv[5]) == g.name) {
                    require(!bulk.name, "duplicate AR128 graph name");
                    bulk = g;
                }
            });
            require(bulk.name, "requested AR128 graph missing");
            size_t remaining = 512u << 20;
            Bindings in(bulk.inputs, bulk.ni, false, remaining, true);
            Bindings out(bulk.outputs, bulk.no, true, remaining, true);
            Prefix128 prefix(decoder, in, out);
            const auto bulk_graph = prefill.load(bulk.name);
            ready = Clock::now();
            result = prefix.generate(prompt, count, stop, [&] {
                execution.run(prefill, bulk_graph, in, out, 128);
            }, [&] {
                const auto begin = Clock::now();
                require(prefill.release(), "AR128 context release failed");
                graph = session.load(selected.name);
                transition = Clock::now() - begin;
            }, execute, audit ? &trace : nullptr, reference);
        } else {
            // A short prompt needs no bulk session or padding.
            graph = session.load(selected.name);
            ready = Clock::now();
            result = generate(decoder, prompt, count, stop, execute, audit ? &trace : nullptr, reference);
        }
        require(session.release(), "HTP release failed");
        const auto total = Clock::now() - started;
        if (chunked)
            std::fprintf(stderr, "htp_prefill128_calls=%zu ar1_tail=%zu\n",
                         prompt.size() / 128, prompt.size() % 128);
        if (audit) {
            require(trace.size() == execution.position, "incomplete HTP trace");
            for (const auto& call : execution.calls)
                std::fprintf(stderr, "htp_call=%u ar=%u input_bytes=%zu output_bytes=%zu execute_ms=%.6f\n",
                             call.position, call.ar, call.input, call.output, Millis(call.time).count());
        }
        std::fprintf(stderr,
                     "backend=QNN_HTP prompt_tokens=%zu generated=%zu ended=%d setup_ms=%.6f "
                     "ttft_ms=%.6f elapsed_ms=%.6f switch_ms=%.6f execute_ms=%.6f total_ms=%.6f replay=%d\n",
                     prompt.size(), result.ids.size(), int(result.ended), Millis(ready - started).count(),
                     result.ttft, result.elapsed, Millis(transition).count(),
                     Millis(execution.time).count(), Millis(total).count(), int(replay));
        if (replay) {
            size_t mismatches = 0;
            int first = -1;
            for (const auto& row : trace) {
                row.print(stdout);
                if (row.expected < vocab && row.best != row.expected) {
                    if (first < 0)
                        first = int(row.position + 1 - prompt.size());
                    ++mismatches;
                }
            }
            std::printf("compared=%zu mismatches=%zu first_mismatch=%d\n",
                        reference.size(), mismatches, first);
            require(std::fflush(stdout) == 0 && !std::ferror(stdout), "output failed");
            return mismatches ? 3 : 0;
        }
        for (const auto& row : trace)
            row.print(stderr);
        for (size_t i = 0; i < result.ids.size(); ++i)
            std::printf("%s%u", i ? " " : "", result.ids[i]);
        std::putchar('\n');
        require(std::fflush(stdout) == 0 && !std::ferror(stdout), "output failed");

        return 0;
    }
    inputs.bind(argv[4]);
    outputs.bind();
    const auto start = Clock::now();
    const auto graph = session.load(selected.name);
    const auto ready = Clock::now();
    session.execute(graph, inputs.descriptors.data(), selected.ni, outputs.descriptors.data(),
                    selected.no);
    const auto finished = Clock::now();
    require(session.release(), "HTP release failed");
    outputs.save(argv[5]);
    using Millis = std::chrono::duration<double, std::milli>;
    std::printf("backend=QNN_HTP setup_ms=%.3f execute_ms=%.3f\n", Millis(ready - start).count(),
                Millis(finished - ready).count());
    return 0;
} catch (const std::exception& e) {
    std::fprintf(stderr, "ml2-htp: %s\n", e.what());
    return 1;
}
