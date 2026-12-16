#include "prefix128.hpp"

#include <chrono>
#include <cstdlib>
#include <string_view>

int main(int argc, char** argv) try {
    using namespace ml2;
    using Clock = std::chrono::steady_clock;
    const auto started = Clock::now();
    const bool chunked = argc >= 8 && std::string_view(argv[1]) == "decode128";
    const bool decode = chunked || (argc >= 6 && std::string_view(argv[1]) == "decode");
    const bool replay = argc == 6 && std::string_view(argv[1]) == "compare";
    const bool run = decode || replay || (argc == 6 && std::string_view(argv[1]) == "run");
    if (!run && !(argc == 3 && std::string_view(argv[1]) == "inspect")) {
        std::fputs("ml2-htp inspect CONTEXT\nml2-htp run CONTEXT GRAPH INPUT_DIR "
                   "NEW_OUTPUT_DIR\nml2-htp decode CONTEXT GRAPH TOKEN_FILE|- MAX_NEW [EOS_ID ...]\n"
                   "ml2-htp decode128 CONTEXT GRAPH BULK_CONTEXT BULK_GRAPH TOKEN_FILE|- MAX_NEW [EOS_ID ...]\n"
                   "ml2-htp compare CONTEXT GRAPH TOKEN_FILE|- PROMPT_LENGTH\n",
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
        Qnn_GraphHandle_t graph{};
        auto execute = [&] {
            session.execute(graph, inputs.descriptors.data(), selected.ni, outputs.descriptors.data(),
                            selected.no);
        };
        Clock::time_point ready{};
        Prediction result;
        std::vector<StepAudit> trace;
        if (chunked) {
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
                prefill.execute(bulk_graph, in.descriptors.data(), bulk.ni,
                                out.descriptors.data(), bulk.no);
            }, [&] {
                require(prefill.release(), "AR128 context release failed");
                graph = session.load(selected.name);
            }, execute);
            std::fprintf(stderr, "htp_prefill128_calls=%zu ar1_tail=%zu\n",
                         prompt.size() / 128, prompt.size() % 128);
        } else {
            graph = session.load(selected.name);
            ready = Clock::now();
        }
        if (replay) {
            const auto rows = compare(decoder, prompt, count, execute);
            require(session.release(), "HTP release failed");
            size_t mismatches = 0;
            int first = -1;
            for (const auto& row : rows) {
                row.print(stdout);
                if (row.expected < vocab && row.best != row.expected) {
                    if (first < 0)
                        first = int(row.position + 1 - count);
                    ++mismatches;
                }
            }
            std::printf("compared=%zu mismatches=%zu first_mismatch=%d\n",
                        prompt.size() - count, mismatches, first);
            require(std::fflush(stdout) == 0 && !std::ferror(stdout), "output failed");
            return mismatches ? 3 : 0;
        }
        const char* flag = std::getenv("ML2_HTP_TRACE");
        if (!chunked)
            result = generate(decoder, prompt, count, stop, execute,
                              flag && std::string_view(flag) == "1" ? &trace : nullptr);
        require(session.release(), "HTP release failed");
        for (const auto& row : trace)
            row.print(stderr);
        for (size_t i = 0; i < result.ids.size(); ++i)
            std::printf("%s%u", i ? " " : "", result.ids[i]);
        std::putchar('\n');
        require(std::fflush(stdout) == 0 && !std::ferror(stdout), "output failed");
        std::fprintf(stderr,
                     "backend=QNN_HTP prompt_tokens=%zu generated=%zu ended=%d setup_ms=%.3f "
                     "ttft_ms=%.3f elapsed_ms=%.3f\n",
                     prompt.size(), result.ids.size(), int(result.ended),
                     Millis(ready - started).count(), result.ttft, result.elapsed);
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
