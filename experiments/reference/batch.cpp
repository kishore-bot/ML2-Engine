// Standalone diagnostic only. No linkage from ML2. Compare greedy score
// margins with and without llama.cpp's extra CPU buffer types.
#include <llama.h>
#include <algorithm>
#include <array>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

int main(int argc, char **argv) {
    if (argc != 2) return 2;
    llama_backend_init();
    for (const bool repack : {false, true}) {
        auto mp = llama_model_default_params();
        mp.n_gpu_layers = 0;
        mp.use_extra_bufts = repack;
        auto *model = llama_model_load_from_file(argv[1], mp);
        if (!model) return 3;
        auto *vocab = llama_model_get_vocab(model);
        const std::string prompt = "The board voted to";
        for (int batch : {1, 2, 3, 4, 8, 32}) {
            auto opts = llama_context_default_params();
            opts.n_ctx = 256;
            opts.n_batch = batch;
            opts.n_ubatch = batch;
            opts.n_threads = opts.n_threads_batch = 2;
            auto *ctx = llama_init_from_model(model, opts);
            if (!ctx) return 4;
            std::array<llama_token, 32> ids;
            int n = llama_tokenize(vocab, prompt.data(), prompt.size(), ids.data(), ids.size(), true, false);
            if (n != 4) return 5;
            for (int i = 0; i < n; i += batch) {
                auto b = llama_batch_get_one(ids.data()+i, std::min(batch, n-i));
                if (llama_decode(ctx,b)) return 6;
            }
            std::string output;
            for (int step = 1; step <= 16; ++step) {
                auto *scores = llama_get_logits_ith(ctx,-1);
                if (!scores) return 7;
                auto best = std::max_element(scores, scores + llama_vocab_n_tokens(vocab));
                llama_token token = static_cast<llama_token>(best - scores);
                if (step == 10) {
                    float second = -1e30f;
                    for (int i=0; i<llama_vocab_n_tokens(vocab); ++i)
                        if (i != token) second = std::max(second,scores[i]);
                    std::printf("extra=%d batch=%d token10=%d margin=%.7g",repack,batch,token,*best-second);
                }
                char piece[256];
                int count = llama_token_to_piece(vocab,token,piece,sizeof piece,0,false);
                if (count < 0) return 8;
                output.append(piece,count);
                if (step < 16 && llama_decode(ctx,llama_batch_get_one(&token,1))) return 9;
            }
            std::printf(" text=%s\n",output.c_str());
            llama_free(ctx);
        }
        llama_model_free(model);
    }
    llama_backend_free();
}
