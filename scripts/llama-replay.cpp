// Offline diagnostic only. Link to the reference llama.cpp installation.
// stdin: prompt count, teacher count, prompt IDs, teacher IDs.
// Optional MODE LIMIT arguments instead read a UTF-8 prompt and generate
// the teacher independently. Keep this helper outside the ML2 runtime.
#include <llama.h>
#include <algorithm>
#include <bit>
#include <cmath>
#include <cstdlib>
#include <iomanip>
#include <iostream>
#include <memory>
#include <string>
#include <vector>

struct Backend {
    Backend() { llama_backend_init(); }
    ~Backend() { llama_backend_free(); }
};

static void print_ids(const char *key, const std::vector<llama_token> &ids) {
    std::cout << key << "=[";
    for (size_t i = 0; i < ids.size(); ++i) std::cout << (i ? "," : "") << ids[i];
    std::cout << "]\n";
}

static std::vector<llama_token> prompt_ids(llama_model *model, const std::string &mode, int context) {
    std::string text;
    for (char c; std::cin.get(c); ) {
        if (!c || text.size() >= (1 << 20)) return {};
        text += c;
    }
    if (text.empty()) return {};
    const auto *v = llama_model_get_vocab(model);
    auto encode = [&](const std::string &s) {
        std::vector<llama_token> ids(context);
        int n = llama_tokenize(v, s.data(), s.size(), ids.data(), context, true, mode != "complete");
        ids.resize(n > 0 ? n : 0);
        return ids;
    };
    if (mode == "complete") return encode(text);
    if (mode != "chat" && mode != "qwen-chat") return {};
    const char *tmpl = llama_model_chat_template(model, nullptr);
    if (!tmpl) return {};
    const llama_chat_message user{"user", text.c_str()};
    std::string formatted(text.size() + 4096, '\0');
    int n = llama_chat_apply_template(tmpl, &user, 1, true, formatted.data(), formatted.size());
    if (n <= 0 || size_t(n) >= formatted.size()) return {};
    formatted.resize(n);
    print_ids("native_ids", encode(formatted));
    // llama_chat_apply_template can omit Qwen's enable_thinking=false suffix.
    const std::string suffix = "<think>\n\n</think>\n\n";
    if (mode == "qwen-chat" && !formatted.ends_with(suffix)) formatted += suffix;
    return encode(formatted);
}

static uint64_t hash_row(const float *x, int n) {
    uint64_t h = 0xcbf29ce484222325ULL;
    for (int i = 0; i < n; ++i) h = (h ^ std::bit_cast<uint32_t>(x[i])) * 0x100000001b3ULL;
    return h;
}

// Inspect the final token row only. Do not assume contiguous GGML tensors.
static bool trace_row(ggml_tensor *t, bool ask, void *user) {
    // The graph also contains an unused mixed-input branch that gathers
    // from the same weights. Only compare the actual token input.
    const std::string source = t->src[0] ? ggml_get_name(t->src[0]) : "";
    const bool embedding = t->op == GGML_OP_GET_ROWS && source == "token_embd.weight" &&
                           t->src[1] && std::string(ggml_get_name(t->src[1])) == "inp_tokens";
    const bool qkv = t->op == GGML_OP_MUL_MAT &&
                     (source == "blk.0.attn_q.weight" || source == "blk.0.attn_k.weight" ||
                      source == "blk.0.attn_v.weight");
    const std::string name = embedding ? "inp_embd" : qkv ? source : ggml_get_name(t);
    if (ask) {
        return name.find(' ') == std::string::npos &&
               t->type == GGML_TYPE_F32 && t->nb[0] == sizeof(float) &&
               (embedding || qkv || name.starts_with("attn_norm-") ||
                name.starts_with("ffn_inp-") || name.starts_with("l_out-") ||
                name.starts_with("ffn_swiglu-") || name.starts_with("ffn_norm-") ||
                name.find(".operator_norm-") != std::string::npos ||
                name.find(".conv.in_proj-") != std::string::npos);
    }
    std::vector<float> row(t->ne[0]);
    size_t offset = 0;
    for (int d = 1; d < GGML_MAX_DIMS; ++d) offset += (t->ne[d] - 1) * t->nb[d];
    ggml_backend_tensor_get(t, row.data(), offset, row.size() * sizeof(float));
    double sq = 0;
    for (float x : row) sq += double(x) * x;
    std::cout << "tensor " << *static_cast<int *>(user) << ' ' << name << ' ' << row.size()
              << ' ' << std::hex << hash_row(row.data(), row.size()) << std::dec
              << ' ' << std::sqrt(sq / row.size()) << '\n';
    return true;
}

int main(int argc, char **argv) {
    if (argc != 5 && argc != 7) return 2;
    const bool teacher = argc == 7;
    int batch, threads, context, n = 0, steps;
    try {
        batch = std::stoi(argv[2]);
        threads = std::stoi(argv[3]);
        context = std::stoi(argv[4]);
        if (teacher) steps = std::stoi(argv[6]);
        else if (!(std::cin >> n >> steps)) return 2;
    } catch (...) { return 2; }
    if (steps < 1 || steps > 1024 || context < 2 || context > 8192 ||
        threads < 1 || threads > 64 || batch < 1 || batch > 128) return 2;
    Backend backend;
    auto mp = llama_model_default_params();
    mp.n_gpu_layers = 0;
    std::unique_ptr<llama_model, decltype(&llama_model_free)> model(
        llama_model_load_from_file(argv[1], mp), llama_model_free);
    if (!model) return 3;
    const auto *v = llama_model_get_vocab(model.get());
    int vocab = llama_vocab_n_tokens(v);
    std::vector<llama_token> ids;
    if (teacher) {
        ids = prompt_ids(model.get(), argv[5], context);
        n = ids.size();
        print_ids("prompt_ids", ids);
        std::vector<llama_token> stops;
        for (int i = 0; i < vocab; ++i)
            if (llama_vocab_is_eog(v, i)) stops.push_back(i);
        print_ids("stop_ids", stops);
        std::cout << "bos=" << (llama_vocab_get_add_bos(v) ? llama_vocab_bos(v) : -1) << '\n';
    }
    if (n < 1 || n > context - steps) return 2;
    ids.resize(n + steps);
    if (!teacher) {
        for (auto &id : ids)
            if (!(std::cin >> id) || id < 0 || id >= vocab) return 2;
    }
    auto cp = llama_context_default_params();
    int step = 0;
    if (teacher && std::getenv("ML2_REFERENCE_LAYERS")) {
        cp.cb_eval = trace_row;
        cp.cb_eval_user_data = &step;
    }
    cp.n_ctx = context;
    cp.n_batch = cp.n_ubatch = batch;
    cp.n_threads = cp.n_threads_batch = threads;
    std::unique_ptr<llama_context, decltype(&llama_free)> ctx(
        llama_init_from_model(model.get(), cp), llama_free);
    if (!ctx || vocab < 2) return 4;
    int pos = 0;
    std::cout << std::setprecision(10);
    for (int i = 0; i < steps; ++i) {
        step = i;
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
        if (teacher) ids[n + i] = best;
        auto forced = ids[n + i];
        std::cout << i << ' ' << best << ' ' << second << ' ' << x[best] << ' '
                  << double(x[best]) - x[second] << ' ' << forced << ' ' << x[forced];
        if (teacher) std::cout << ' ' << std::hex << hash_row(x, vocab) << std::dec;
        std::cout << '\n';
        if (llama_vocab_is_eog(v, forced)) {
            if (!teacher && i + 1 < steps) return 8;
            break;
        }
    }
}
