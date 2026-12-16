// Offline diagnostic only. Link to the reference llama.cpp installation.
// stdin: prompt count, teacher count, prompt IDs, teacher IDs.
#include <llama.h>
#include <algorithm>
#include <cmath>
#include <iomanip>
#include <iostream>
#include <memory>
#include <vector>

struct Backend {
    Backend() { llama_backend_init(); }
    ~Backend() { llama_backend_free(); }
};

int main(int argc, char **argv) {
    if (argc != 5) return 2;
    int batch, threads, context, n, steps;
    try {
        batch = std::stoi(argv[2]);
        threads = std::stoi(argv[3]);
        context = std::stoi(argv[4]);
    } catch (...) { return 2; }
    if (!(std::cin >> n >> steps) || n < 1 || steps < 1 || steps > 1024 ||
        context < 2 || context > 8192 || n > context - steps ||
        threads < 1 || threads > 64 || batch < 1 || batch > 128) return 2;
    Backend backend;
    auto mp = llama_model_default_params();
    mp.n_gpu_layers = 0;
    std::unique_ptr<llama_model, decltype(&llama_model_free)> model(
        llama_model_load_from_file(argv[1], mp), llama_model_free);
    if (!model) return 3;
    int vocab = llama_vocab_n_tokens(llama_model_get_vocab(model.get()));
    std::vector<llama_token> ids(n + steps);
    for (auto &id : ids)
        if (!(std::cin >> id) || id < 0 || id >= vocab) return 2;
    auto cp = llama_context_default_params();
    cp.n_ctx = context;
    cp.n_batch = cp.n_ubatch = batch;
    cp.n_threads = cp.n_threads_batch = threads;
    std::unique_ptr<llama_context, decltype(&llama_free)> ctx(
        llama_init_from_model(model.get(), cp), llama_free);
    if (!ctx || vocab < 2) return 4;
    int pos = 0;
    std::cout << std::setprecision(10);
    for (int i = 0; i < steps; ++i) {
        while (pos < n + i) {
            int count = std::min(n + i - pos, batch);
            if (llama_decode(ctx.get(), llama_batch_get_one(ids.data() + pos, count))) return 5;
            pos += count;
        }
        auto *x = llama_get_logits_ith(ctx.get(), -1);
        if (!x) return 6;
        int best = -1, second = -1;
        for (int j = 0; j < vocab; ++j) {
            if (!std::isfinite(x[j])) return 7;
            if (best < 0 || x[j] > x[best]) {
                second = best;
                best = j;
            } else if (second < 0 || x[j] > x[second]) {
                second = j;
            }
        }
        auto forced = ids[n + i];
        std::cout << i << ' ' << best << ' ' << second << ' ' << x[best] << ' '
                  << double(x[best]) - x[second] << ' ' << forced << ' ' << x[forced] << '\n';
    }
}
