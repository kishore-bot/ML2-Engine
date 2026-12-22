# Changelog

All notable changes to ML2 Engine. Versions follow [semantic versioning](https://semver.org).

## Unreleased

- New README with a banner, a speed chart and a diagram, and a contributor guide. `docs/PHASE_66.md` is now `docs/ADRENO_RUNTIME.md`.
- Apache 2.0 licence, with a notice for the coefficients taken from ggml.
- Sample Android app with a chat screen and a timed test, and measurements of what running inside an app costs.
- The GPU command submission test (`checkAdrenoSubmission`) also accepts the Adreno 732. Shaders still run on the Adreno 810 only.
- `scripts/csv_total.py` prints the total of one CSV column.
- The documentation names the test device correctly: a Xiaomi Pad 7 tablet, not a phone.
- Qwen 2.5 Instruct (`qwen2`): Q/K/V biases, ChatML with the official default system message. Llama 3.2 Instruct 1B and 3B (`llama` with `rope_freqs.weight`, the llama-bpe tokenizer and header-id chat turns). Both are tested on synthetic models only, until a real checkpoint is run. Multi-turn chat framing for both templates is checked on synthetic models only.
- Gemma 3 1B and 4B text models (`gemma3`). Sliding-window and full layers, extra norms, scaled embeddings, linear RoPE scaling, GELU feed-forward, SentencePiece tokenizer and Gemma chat turns. Tested on synthetic models only, not yet run on a real checkpoint. Vision tensors and the 27B model are refused. The windowed attention kernel is scalar and serial, so it is slow. Gemma 3 forces FP16 KV cache.
- Multi-turn chat. `ml2_conversation_v1` (C), `beginConversation`, `sendTurn` and `endConversation` (Kotlin) keep a transcript on one session. Each turn is byte-identical to a fresh evaluation of the whole transcript. A cancelled turn is rolled back, and a turn that would not fit the context fails without changes. The sample app keeps its conversation and has a "New chat" button.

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
