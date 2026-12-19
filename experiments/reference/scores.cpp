// Standalone diagnostic only. No linkage from ML2. Writes or compares score
// files of crates/ml2-runtime/tests/scores.rs, so that the spread of
// llama.cpp itself can be set against the differences of ML2 kernels.
// usage: scores MODEL FILE [norepack] [noflash] [batch=N] [threads=N]
#include <llama.h>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <string>
#include <vector>

static const char *PROMPTS[] = {
    "Explain how a bicycle stays upright, and describe one experiment that tests the idea.",
    "Write a Python function that merges two sorted lists, then explain its running time.",
    "The committee met on 4 March to review the budget. Travel costs had risen by 12 percent, "
    "while printing costs had fallen. The members agreed to move the summer event to June. "
    "Summarise the meeting in one sentence.",
    "Une phrase en français, puis sa traduction en anglais :",
    "Q: A train leaves at 9:40 and arrives at 13:05. How long is the journey?\nA:",
    "In 1969, the first people to walk on the Moon were",
};
constexpr int STEPS = 48;
struct Row { int token; std::vector<float> scores; };

static double log_total(const std::vector<float> &x) {
    double peak = *std::max_element(x.begin(), x.end()), sum = 0;
    for (float v : x) sum += std::exp(v - peak);
    return peak + std::log(sum);
}

int main(int argc, char **argv) {
    if (argc < 3) return 2;
    bool repack = true, flash = true;
    int batch = 32, threads = 3;
    for (int i = 3; i < argc; ++i) {
        if (!std::strcmp(argv[i], "norepack")) repack = false;
        else if (!std::strcmp(argv[i], "noflash")) flash = false;
        else if (std::sscanf(argv[i], "batch=%d", &batch) == 1) continue;
        else if (std::sscanf(argv[i], "threads=%d", &threads) == 1) continue;
        else return 2;
    }
    if (batch < 1 || batch > 512 || threads < 1 || threads > 16) return 2;
    llama_backend_init();
    auto mp = llama_model_default_params();
    mp.n_gpu_layers = 0;
    mp.use_extra_bufts = repack;
    auto *model = llama_model_load_from_file(argv[1], mp);
    if (!model) return 3;
    const auto *vocab = llama_model_get_vocab(model);
    const int n_vocab = llama_vocab_n_tokens(vocab);

    std::vector<std::string> prompts(std::begin(PROMPTS), std::end(PROMPTS));
    std::string longer;
    for (int i = 0; i < 14; ++i) longer += PROMPTS[2];
    prompts.push_back(longer + PROMPTS[0]);

    std::ifstream in(argv[2], std::ios::binary);
    const bool saved = in.good();
    std::ofstream out;
    if (!saved) out.open(argv[2], std::ios::binary);
    auto get = [&] { uint32_t v = 0; in.read(reinterpret_cast<char *>(&v), 4); return v; };
    auto put = [&](uint32_t v) { out.write(reinterpret_cast<char *>(&v), 4); };

    int total = 0, changed = 0;
    for (size_t index = 0; index < prompts.size(); ++index) {
        const auto &text = prompts[index];
        std::vector<Row> base;
        if (saved) {
            base.resize(get());
            for (auto &row : base) {
                row.token = int(get());
                row.scores.resize(get());
                in.read(reinterpret_cast<char *>(row.scores.data()), row.scores.size() * 4);
            }
            if (!in || (!base.empty() && int(base[0].scores.size()) != n_vocab)) return 4;
        }
        std::vector<llama_token> ids(2048);
        int n = llama_tokenize(vocab, text.data(), text.size(), ids.data(), ids.size(), true, false);
        if (n < 1) return 5;
        ids.resize(n);
        auto cp = llama_context_default_params();
        cp.n_ctx = 2048;
        cp.n_batch = cp.n_ubatch = batch;
        cp.n_threads = cp.n_threads_batch = threads;
        cp.flash_attn_type = flash ? LLAMA_FLASH_ATTN_TYPE_ENABLED : LLAMA_FLASH_ATTN_TYPE_DISABLED;
        auto *ctx = llama_init_from_model(model, cp);
        if (!ctx) return 6;
        std::vector<Row> rows;
        const int limit = saved ? int(base.size()) : STEPS;
        double kl = 0;
        float worst = 0;
        std::string flips;
        for (int step = 0, pos = 0; step < limit; ++step) {
            while (pos < int(ids.size())) {
                const int count = std::min(batch, int(ids.size()) - pos);
                if (llama_decode(ctx, llama_batch_get_one(ids.data() + pos, count))) return 7;
                pos += count;
            }
            const float *p = llama_get_logits_ith(ctx, -1);
            std::vector<float> x(p, p + n_vocab);
            const int best = int(std::max_element(x.begin(), x.end()) - x.begin());
            int token = best;
            if (saved) {
                const auto &old = base[step].scores;
                token = base[step].token;
                const float shift = x[token] - old[token];
                const double a = log_total(old), b = log_total(x);
                for (int i = 0; i < n_vocab; ++i) {
                    if (old[i] > old[token] - 15.f)
                        worst = std::max(worst, std::abs(x[i] - old[i] - shift));
                    kl += std::exp(old[i] - a) * ((old[i] - a) - (x[i] - b));
                }
                if (best != token) {
                    char item[64];
                    std::snprintf(item, sizeof item, "(%d, %.4f) ", step, old[token] - old[best]);
                    flips += item;
                    ++changed;
                }
                ++total;
            } else {
                if (llama_vocab_is_eog(vocab, best)) break;
                rows.push_back({best, std::move(x)});
            }
            ids.push_back(token);
        }
        if (saved) {
            std::printf("scores prompt=%zu tokens=%d steps=%d max_diff=%.4f mean_kl=%.2e top_changed=[%s]\n",
                        index, n, limit, worst, limit ? kl / limit : 0., flips.c_str());
        } else {
            put(uint32_t(rows.size()));
            for (const auto &row : rows) {
                put(uint32_t(row.token));
                put(uint32_t(row.scores.size()));
                out.write(reinterpret_cast<const char *>(row.scores.data()), row.scores.size() * 4);
            }
            std::printf("wrote prompt=%zu tokens=%d steps=%zu\n", index, n, rows.size());
        }
        std::fflush(stdout);
        llama_free(ctx);
    }
    if (saved) std::printf("scores total_steps=%d top_changed=%d\n", total, changed);
    llama_model_free(model);
    return 0;
}
