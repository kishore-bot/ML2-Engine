# Changelog

All notable changes to ML2 Engine. Versions follow [semantic versioning](https://semver.org).

## Unreleased

- LFM2-8B-A1B on devices where it does not fit in memory: the experts that the text uses most stay in memory and replace those it stopped using, up to the memory that is free. Before, the first ones read stayed, 1,024 matrices at most. Prompts are also read in larger batches there, so cancelling one can take longer. Text is unchanged, and there is nothing to set.
- **Fixed:** a saved prompt prefix made with one `ML2_ATTN_HALF` or `ML2_ATTN_FP32` setting could be loaded with another, which changed scores slightly. Files saved by earlier versions are made again.
- **Fixed:** with `ML2_KV_BITS` or `ML2_KV_TURBO` set, the memory estimate for Gemma 3 was too low. Gemma 3 always keeps its history in FP16.

## 0.5.0 (2026-12-30)

- **Changed:** raw completion prompts read spellings such as `<|im_start|>` as control tokens, also through the older calls. Text from a user could then add a turn to a prompt that an app builds itself. Turn it off with `parseSpecial = false` in Kotlin or `ML2_REQ_RAW_NO_SPECIAL` in C, or use chat mode, which is not affected.
- **Fixed:** in Kotlin, `preparePrefix` after a finished request made the session unusable until it was opened again.
- **Fixed:** a chat turn cancelled just as it finished was reported as cancelled but stayed in the conversation.
- **Fixed:** in Kotlin, `cancel` threw an exception when the request had just ended.
- **Fixed:** the end of a conversation now always frees its saved state. After `preparePrefix` or with prompt reuse on, it stayed in memory.
- **Fixed:** `ML2_DISABLE_ADRENO=1` now also stops the GPU from helping with replies.
- When memory runs short, ML2 frees unused prompt slots before it gives back weights.
- Requests can have a grammar (GBNF), stop strings, sampling (temperature, top-k, top-p, min-p, repeat penalty, seed), log-probabilities, token IDs as the prompt and one of four prompt slots. See the [Kotlin](docs/ANDROID_CONNECTOR.md#control-one-request) and [C](docs/C_API.md) guides. The Kotlin calls were tested on a computer and on the Xiaomi Pad 7, in a command line test.
- `trimLight` frees caches but keeps the weights in memory.
- A model without a known chat template can be opened for raw completion.
- Phones without I8MM use the fast weight layout too, with new dot product kernels. Measured on the Xiaomi Pad 7 with I8MM switched off (`ML2_ARM_ISA=dotprod`, 4 threads, 295 to 343-token prompts, medians of two runs): prompts of Qwen3 1.7B Q4_0 went from 30 to 120 tokens/s, of LFM2.5 1.2B Q4_K_M from 82 to 150 and of Qwen3 0.6B Q8_0 from 195 to 329. Replies of the Q4_0 model went from 20 to 29 tokens/s, the others gained 2 to 5%. The text is the same. Not yet run on a phone that really lacks I8MM. The GPU can now help on such phones as well, with the extra checks for untested chips.
- The GPU also helps with Q4_0 replies.
- ML2 tries larger and smaller shares of the GPU on every chip, also on the Adreno 732, and keeps another one only if it is clearly faster.
- Replies do without one or two threads where that is not slower. On the Xiaomi Pad 7 (four models, 295 to 343-token prompts, 200-token replies, 5 threads, medians of four runs taken in turn) a request took 14 to 15% less processor time at the same or a slightly higher speed. The one long first reply in which ML2 tries its settings was 1 to 2% slower. Battery use was not measured.
- `ML2_ADAPT=0` keeps the first guess of these settings.
- `ml2 hardware` also shows FP16, BF16, SVE, SVE2, SME and SME2. No kernel uses the last four.
- Experiments, off by default and without a claimed gain: `ML2_LUT=1` (lookup tables for Q2_K and Q3_K), `ML2_SPEC_TREE=1` (a second guess when the first is wrong) and `ML2_RADIX_DIR` (a store for prompt pages that a Rust caller fills and reads itself. Requests do not use it).
- The GPU program for Q8_0 waits for its loads before it moves on. Without that the Adreno 732 computed wrong rows. The check caught them, and the GPU was turned off. No release has this error.
- A wrong result in one part of the GPU work ends the other part too, so the file that keeps the GPU off stays. A reply on a single thread no longer saves that the GPU does not help.

## 0.4.0 (2026-12-25)

- The GPU can now help with Q8_0 and Q4_K_M replies on 15 more Adreno models: 710, 720, 722, 730, 735, 740, 750, 753, 810, 812, 825, 829, 830, 831 and 840. Only the 810 has been tested. An untested chip first has to solve one tiny job. If the app or the device does not survive the first jobs, the GPU stays off from the next start on. The processor also recalculates eight rows of each matrix in every job, and the first error turns the GPU off until the model is loaded again. `ML2_BACKEND=cpu` turns the GPU off everywhere. See [which chips](docs/ADRENO_RUNTIME.md#which-chips).
- How much of a reply the GPU computes is measured, not fixed per chip. A trial of a few tokens compares it with the processor alone, and the result is saved for seven days, so later starts begin with it. If replies get slower, for example because a game uses the GPU, the processor takes over and the GPU gets another chance later. On the Nothing Phone (3a) Pro (Adreno 810) the GPU makes replies slower, so ML2 turns it off there. The Adreno 732 starts with the GPU as before and runs at the same speed.
- Two programs that run ML2 at once no longer wait for each other's GPU work. Only one uses the GPU at a time, and the other computes on the processor until it is free. On the Xiaomi Pad 7 (5 threads each, LFM2 700M, two runs) a token took 20 ms (Q4_K_M) and 47 to 49 ms (Q8_0), against 74 and 72 ms in one run where both used the GPU. When the program with the GPU was stopped, the other one took it over within a few tokens.
- Replies of Q4_K_M models are about 38% faster on the Adreno 732. The GPU now also computes Q4_K and Q6_K rows, 70% of each large weight matrix, and 85% of the first pass that chooses the next word, while the processor does the rest. The text is the same. On the Xiaomi Pad 7 (5 threads, 24-token prompt, 450 tokens, guess-ahead off, means of two to three runs taken in turn) LFM2 700M went from 69 to 95 tokens/s. With guess-ahead on, 4 threads and 256 tokens of repetitive text it went from 85 to 93 and from 81 to 105, in two runs each. Reading the prompt is not faster. Battery use was not measured.
- Replies of Q8_0 models on the Adreno 732 are about 5% faster, because the GPU also helps to choose the next word. It estimates 85% of the vocabulary rows in the first pass over the output matrix, from the copy that this pass already keeps, so it needs no second one. The text is the same. On the Xiaomi Pad 7 (5 threads, 24-token prompt, guess-ahead off, means of four runs each, taken in turn) LFM2 700M went from 63.8 to 67.1 tokens/s over 450 tokens, and Qwen3 0.6B from 66.2 to 69.3 over 250.
- `ml2 hardware` prints the processor, GPU and memory that ML2 can see, as JSON and without a model. The output has a `schema_version` and fixed names for the core placement and the GPU access state, so other programs can read it.
- `ML2_PIN_WORKERS=1` is also accepted on more Snapdragon 7 and 8 chips, up to the 8 Elite Gen 6. It stays off by default, and the added chips are not measured.
- Core placement handles three rare cases correctly. Clock speeds are read only for cores that the calling thread may use, a core mask that does not take effect is put back, and the automatic choice and `ML2_PIN_WORKERS=1` use the same limit for a fast core. Speed and text are unchanged on the Xiaomi Pad 7.
- GitHub checks the format, the lints and all tests for every pull request.

## 0.3.0 (2026-12-25)

- Q4_K and Q6_K prompts split the weights of eight rows once for all tokens of a batch, instead of once per four tokens. Scores have the same bits. On the Xiaomi Pad 7 (4 threads, 1,011-token prompt, medians of three alternating runs) the first token of an LFM2 700M Q4_K_M file comes after 2.54 s instead of 2.99 s in 0.2.1.
- The first pass over the output matrix also works for Q8_0, with its own proven limit. On the Xiaomi Pad 7 (4 threads, prompts of about 1,000 tokens, 128 tokens, medians of three alternating runs) replies went from 41.5 to 44.0 tokens/s on an LFM2 700M Q8_0 file, from 41.1 to 44.5 on Qwen3 0.6B and from 17.1 to 18.0 on Qwen3 1.7B. The text is the same. The copy takes 53% of the output matrix and is built only when memory allows it: 57 MB more for the 700M file, 88 MB for the 0.6B and 186 MB for the 1.7B. Building it adds about 70 ms to the second and third tokens on the 1.7B, once per loaded model.
- Some models keep most of a state in a few columns, and the limit of the first pass then left thousands of rows to score, or gave up. It now treats the 16 strongest columns exactly when more than 1,024 rows are left. On Qwen3 1.7B Q8_0 that left at most 974 rows per token in a 128-token reply, where up to 68,000 were left before. The same code serves Q6_K. On a Qwen3 1.7B file with a Q6_K output matrix, three of 189 tokens needed it, and it cut at most 6,109 rows to at most 787. An LFM2 700M Q4_K_M file never needed it in 189 tokens.
- Q4_0 matrices are rearranged in place at open like Q8_0 ones and use the same I8MM and dot product kernels. On the Xiaomi Pad 7 (4 threads, prompts of about 1,000 tokens, 64 tokens, one or two runs of 0.2.1 against the median of two or three new ones) the first token went from about 21 to 2.6 s on a Qwen3 0.6B Q4_0 file, from 28.3 to 2.7 s on LFM2 700M and from 58.9 to 6.4 s on Qwen3 1.7B. Replies went from 33 to 60, from 30 to 70 and from 13 to 28 tokens/s. Q4_0 scores now add each block exactly before rounding, so replies from models with Q4_0 weights can differ slightly from 0.2.1. Prompts saved by 0.2.1 are read again.
- A prompt whose state is kept for reuse runs in full batches on models with convolution layers (LFM2), where it was cut into 16-token pieces before. The state at every saved page and the text are the same. On the Xiaomi Pad 7 (4 threads, LFM2 700M Q8_0, batches of 48 tokens, two runs each) 24 JSON prompts with 13,476 tokens that were not already saved took 41.8 to 42.1 s instead of 44.6 to 47.7 s. 0.2.0 took 426 s, in one run.
- Two real files above 4 GB, Qwen3 4B Q8_0 (4.3 GB) and Qwen3 8B Q4_K_M (5.0 GB), were checked on a computer. With the weights in memory each file is read once, and streaming gives the same text. The 4B file also ran on the Xiaomi Pad 7 (7.6 GB of RAM), where 3.5 GB of it stayed in memory and the rest was read from storage: the first token of a 19-token prompt came after 6.4 s and each further token took about 1.7 s, with the same text as streaming. Files above 4 GB that fit completely in memory, and are then rearranged in place, are untested on ARM.
- The GPU shaders and the experimental SmolLM2 GPU graph also run on the Adreno 732 (A7xx) of the Xiaomi Pad 7, not only on the Adreno 810. The engine reads the chip ID and picks the matching GPU state, and refuses every chip it does not know. All ten shader checks pass, and the graph gives the same tokens as on the Adreno 810.
- Replies of Q8_0 models are faster on the Adreno 732 of the Xiaomi Pad 7. The GPU works out 70% of the rows of each large weight matrix while the processor does the rest, and the text stays the same. With 4 threads, a prompt of 781 to 889 tokens and replies of up to 128 tokens (medians of three runs each, taken in turn), LFM2 700M went from 43.5 to 61.5 tokens/s, Qwen3 0.6B from 45.4 to 56.2 and Qwen3 1.7B from 18.2 to 23.1. The gain shrinks as a reply gets longer: over 700 tokens Qwen3 0.6B went from 42.4 to 48.9, in one run. Reading the prompt is not faster, and other chips and weight formats run on the processor as before. `ML2_BACKEND=cpu` turns the GPU off. Battery use was not measured.
- The GPU rows also work inside an Android app. In the sample app on the same tablet, with guess-ahead off (4 threads, 128 tokens, means of two requests), LFM2 700M Q8_0 went from 41.9 to 60.6 tokens/s with a 738-token prompt and Qwen3 0.6B from 43.5 to 53.3 with a 705-token prompt. The text is the same.
- The sample app checks for a closed screen while a reply is streaming. Before, it kept the model working until the reply ended.
- `.github/workflows/android.yml` builds the release files on GitHub when it is started by hand.

## 0.2.1 (2026-12-24)

- Guess-ahead works for models with convolution layers (LFM2, LFM2 MoE). A verify pass keeps the convolution rows it adds, so rejected tokens are undone exactly. It no longer guesses where earlier matches go on with different tokens, and its built-in costs fit the I8MM kernels. Text is unchanged. On the Xiaomi Pad 7 (4 threads, one run each way) 24 short JSON replies of an LFM2 700M Q4_K_M file took 9.0 s in total instead of 9.7 s after their first tokens, and correcting a short text took 0.45 s instead of 0.62 s. A reply that counts up in equal steps went from 67 to 144 tokens/s. Text that hardly repeats gains little or nothing.
- The first pass over a Q6_K output matrix skips a vocabulary row only when a proven limit shows that it cannot win. The limit in 0.2.0 was statistical and could, in rare cases, select the wrong token. The pass now reads the top four bits of each weight instead of two, so its copy takes 70% of the output matrix instead of 40% (56 MB for 65,536 rows of 1,536 columns). On the Xiaomi Pad 7 (4 threads, 1,011-token prompt, 192 tokens, medians of four runs each) replies run at 67.2 tokens/s on an LFM2 700M Q4_K_M file, against 62.9 when every row is scored and 68.5 with the statistical limit. The text is the same in all three. Building the copy adds about 23 ms to the second token, once per loaded model.
- Profiling accounts for activation packing on repacked decode projections. Batched Gemma 3 skips the empty worker pass before its up projection.
- On 64-bit builds, partial weight residency can use memory up to the existing 8 GiB file limit when admission allows it. Caller-approved files of unlisted sizes can qualify for residency. Resident files larger than 4 GiB build their tokenizer from the verified allocation. Tests cover verified Q8_0 reads and pressure release at offsets above 4 GiB.
- Q8_0 has I8MM kernels for prompts and dot product kernels for single tokens. With I8MM, opening a model rearranges its Q8_0 projection matrices in place, eight rows interleaved, as for Q4_K and Q6_K, so no second copy exists. The SiLU gate of the feed-forward step runs over whole rows, with the same bits. Q8_0 scores now add each block exactly before rounding, so replies from models with any Q8_0 weights can differ slightly from 0.2.0, and prompts saved by 0.2.0 are not reused. On the Xiaomi Pad 7 (5 threads, prompts of about 1,000 tokens, two runs each) the first token went from 29 to 33 s to 2.6 to 3.0 s on an LFM2 700M file, from 20 to 26 s to 3.2 to 3.5 s on Qwen3 0.6B, and from 56 to 66 s to 7.9 to 9.3 s on Qwen3 1.7B. Unit tests pass on a computer and on the tablet with I8MM, dot product and NEON.
- Models whose matrices are rearranged at open run query, key and value as one thread job per generated token, and the gate and up projections as another. Prompt batches store their keys and values on all threads, and queries are rounded to FP16 eight values at a time. Output is unchanged. On the Xiaomi Pad 7 (4 threads, two runs each) replies went from 65.6 to 66.8 tokens/s on an LFM2 700M Q4_K_M file and from 39.4 to 40.7 on Qwen3 0.6B Q8_0.
- Opening a model whose size is not on the built-in list no longer counts its weights twice in the memory check. The check could drop a file that fitted, and the first request then read it again. On the Xiaomi Pad 7 (4 threads, 939-token prompt, two runs each) the first token of a Qwen3 1.7B Q8_0 file went from 8.9 to 9.3 s to 6.7 s. The memory kept free is unchanged.
- Maven package `io.github.kishore-bot:ml2`, with the ARM64 library and the Kotlin connector. Version 0.2.0 holds the same library as the 0.2.0 release on GitHub.

## 0.2.0 (2026-12-24)

- New README with a colour banner, headline numbers, a speed chart and a diagram, a contributor guide, a security policy, a code of conduct, and issue and pull request forms. `docs/PHASE_66.md` is now `docs/ADRENO_RUNTIME.md`.
- Apache 2.0 licence, with a notice for the coefficients taken from ggml.
- Sample Android app with a chat screen and a timed test, and measurements of what running inside an app costs.
- The GPU command submission test (`checkAdrenoSubmission`) also accepts the Adreno 732. Shaders still run on the Adreno 810 only.
- `scripts/csv_total.py` prints the total of one CSV column.
- The documentation names the test device correctly: a Xiaomi Pad 7 tablet, not a phone.
- Qwen 2.5 Instruct (`qwen2`): Q/K/V biases, ChatML with the official default system message. Tested against llama.cpp b12377 on Qwen 2.5 1.5B on a computer: the difference is within llama.cpp's own spread with repacking on and off. Not yet run on a phone.
- Llama 3.2 Instruct 1B and 3B (`llama` with `rope_freqs.weight`, the llama-bpe tokenizer and header-id chat turns). Llama 3.2 1B is byte-identical to llama.cpp with repacking off, on a computer. The 3B model is tested on synthetic models only. Not yet run on a phone.
- Gemma 3 1B and 4B text models (`gemma3`). Sliding-window and full layers, extra norms, scaled embeddings, linear RoPE scaling, GELU feed-forward, SentencePiece tokenizer and Gemma chat turns. Gemma 3 1B on a computer, against llama.cpp b12377: chat first differs at character 97 and plain completion at character 109, within llama.cpp's own spread. The 4B model is tested on synthetic models only. Vision tensors and the 27B model are refused. The windowed attention kernel is scalar and serial, so it is slow. Gemma 3 forces FP16 KV cache. Not yet run on a phone.
- LFM2-8B-A1B mixture-of-experts models (`lfm2moe`). A 96-token reply matches llama.cpp, and is the same at 1, 4 and 8 threads, on a computer. Decoding is about 2x slower than llama.cpp there, because experts are read without repacking. Not yet run on a phone.
- Gemma GELU now uses the FP16 table from ggml, and the default beginning-of-sequence token matches llama.cpp.
- The documentation covers the status of each model family, the environment settings, and a user guide. A partial phone comparison (Nothing Phone (3a) Pro, SM7635) is in the benchmarks, with its caveats.
- Multi-turn chat. `ml2_conversation_v1` (C), `beginConversation`, `sendTurn` and `endConversation` (Kotlin) keep a transcript on one session. Each turn is byte-identical to a fresh evaluation of the whole transcript. A cancelled turn is rolled back, and a turn that would not fit the context fails without changes. The sample app keeps its conversation and has a "New chat" button. The app compiles, but its chat screen has not been run on a device.
- Faster mixture-of-experts layers: gate and up projections run in one pass on a shared packed input, and the router has an ARM vector path. Output is unchanged, at 1, 4 and 8 threads, on a computer.
- Gemma 3 sliding-window attention splits keys into fixed spans and runs on the thread pool. A 1,503-token prompt reached its first token in about half the time at 8 threads, on a computer.
- ARM vector code prepares Q8_0 inputs. It matches the scalar code bit for bit on the Xiaomi Pad 7.
- `ml2_wait_event_v1` (C) and `awaitEvent` (Kotlin) wait for the next token instead of polling. The sample app uses them.
- `scripts/android-bench.py` can wait for the battery and CPU to cool before each trial and records whether a trial was throttled.
- Saved prompts and chat turns are reused to the exact token, or in 16-token steps for models with convolution layers such as LFM2, and generated tokens are kept for the next turn. Saved prompt files from older versions are not reused. Unit tests pass on a computer and on the Xiaomi Pad 7. On that tablet a two-turn chat with Qwen3 1.7B reused the first turn, and the first reply matched a single request exactly.
- Guess-ahead (`ML2_SPEC_NGRAM`) decides when to draft from costs measured on the device during calibration, and uses the previous fixed costs when calibration has not run. Output does not depend on these costs. With Qwen3 1.7B on the Xiaomi Pad 7, replies are the same with guess-ahead on and off.
- The release build uses fat link-time optimization (`ML2_BUILD_LTO=fat`) and strips symbols. The program is 23% smaller than with thin, at the same speed.
- Q6_K prompt processing scores eight tokens per pass on ARM. On one core of the Xiaomi Pad 7 this kernel takes about 23 to 27% less time on 64 tokens, with identical output. A single group of four tokens takes about 5% longer on the fastest core. With Qwen3 1.7B Q4_K_M on that tablet, the first token of a 211- or 688-token prompt comes about 6% sooner than in 0.1.0 (medians of five), and reply speed is unchanged.

## 0.1.0 (2026-12-20)

First tagged version.

### Engine

- Runs GGUF models with the `qwen3`, `lfm2` and `llama` architectures in 15 number formats.
- ARM64 kernels for NEON, dot product, I8MM and FP16, chosen at run time.
- Q4_K and Q6_K weights are rearranged in place when a model is opened.
- Tiled attention that multiplies the FP16 history directly.
- Guess-ahead from earlier text, with the same reply as without it.
- Saved prompt starts that a later run can reuse.
- Thread count that follows heat and free memory.

### Interfaces

- Command line program, C interface, and Kotlin connector for Android.

### Experiments, off by default

- SmolLM2 135M on the Adreno 810 GPU through KGSL.
- Precompiled graphs on the Hexagon processor through QNN.

### Removed before this version

- Optional C and C++ kernels, replaced by Rust ones. The two were not compared directly after the latest Rust changes.
- Study reports, raw measurements and one-off scripts. They remain in the history at commit 585ed7b.
