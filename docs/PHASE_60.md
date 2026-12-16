# Phase 60 — Numerical correctness

**Promotion is blocked.** The three verified models agree with the independent tokenizer on this memo after aligning Qwen's chat template and correcting its stop rules. The full vocabulary score hashes differ from llama.cpp at step 0 in every case. The results below are from x86-64 Linux under WSL. No authorized phone was available for this run.

## What changed

The [reference helper](../scripts/llama-replay.cpp) now accepts raw text, tokenizes with the checkpoint vocabulary, applies the requested template and generates a greedy teacher sequence. The original forced-ID interface still works. The helper runs separately from the Android engine.

The [comparison](../scripts/numerical.py) reads the exact 420-byte library memo, checkpoint digests and run settings from [the phone study](measurements/arm57/run/meta.json). It checks identical prompt IDs, automatic beginning-of-sequence (BOS) behavior, end markers and teacher IDs before comparing scores. Each ML2 request consumes the reference ID even when it prefers a different token. This keeps subsequent prefixes comparable. The report records the two leading IDs, winning score, margin, teacher score difference, full score hash and the winning head's packed versus scalar FP64 difference.

* Only LFM prepends BOS, ID 1. Completion uses plain text. Chat uses one user turn with an assistant generation prompt. The helper records the native template IDs separately. For Qwen it adds the empty reasoning turn `<think>\n\n</think>\n\n` when absent to match ML2's non-thinking mode. This adds four IDs to the native template in this build.
* Qwen recognized only 151643 and 151645 as end markers. The reference also stops at 128247, 151662, 151663 and 151664. ML2 now resolves all six by vocabulary marker and uses the same set for generation, replay, visibility and native handoff. The [regression](../crates/ml2-runtime/tests/replay.rs) checks hidden markers and rejection of a teacher sequence continuing after a stop. A one-step Qwen3 4B smoke test also matched the six IDs.
* None of the six teacher sequences ended early. The stop correction therefore does not explain the memo score differences.

## Observed results

Both engines used CPU execution and context 1024. The reference used four threads and batch 32. ML2 ran with four threads and batch 32, then one thread and batch 1. ML2's score hashes agreed across the two configurations at every step. Repeating the four-thread runs without layer tracing preserved all 192 score hashes in each engine.

Steps and layers are zero-based. The first activation is the earliest **observed** difference on the last row of the final prompt batch among stages captured in both engines. The teacher score delta is ML2 minus reference at step 0. Each row covers 32 predictions.

| Model | Mode | Input IDs | First activation | Teacher score delta | Different predictions |
|---|---|---:|---|---:|---|
| SmolLM2 135M | Completion | 89 | Layer 0 FFN residual | −0.13785 | 7, 24 |
| SmolLM2 135M | Chat | 98 | Layer 1 attention residual | −0.18178 | 9 |
| LFM2.5 1.2B | Completion | 87 | Layer 0 FFN residual | +0.05614 | None |
| LFM2.5 1.2B | Chat | 95 | Layer 0 FFN residual | −0.10673 | None |
| Qwen3 1.7B | Completion | 86 | Layer 0 value projection | −0.15394 | None |
| Qwen3 1.7B | Chat | 98 | Layer 0 attention residual | +0.78113 | None |

For SmolLM2 each engine ranked the other's winning token second. The margin is the winning score minus the runner-up score.

| Mode and step | Reference ID | Reference margin | ML2 ID | ML2 margin |
|---|---:|---:|---:|---:|
| Completion 7 | 30 | 0.049440 | 42 | 0.070480 |
| Completion 24 | 284 | 0.001366 | 2405 | 0.047819 |
| Chat 9 | 30 | 0.060028 | 28 | 0.011244 |

On Qwen completion, the embedding, first normalization, query and key hashes agreed before the value projection differed. On LFM the convolution input projection agreed. The sampled rows cannot establish where an earlier prompt position, internal convolution state or floating-point reduction first changed. The [earlier phone run](measurements/arm57/REPORT.md) saw different free-running text on all three models. Reproduce those results on ARM before drawing conclusions about Snapdragon kernels.

## Reproduce the gate

Use Python 3.11 or newer and set `LLAMA_PREFIX` to the installed CPU reference headers and static archives. Set `ML2_SMOL`, `ML2_LFM` and `ML2_QWEN` to the three verified GGUF files. The tested `libllama.a` SHA-256 was `4aa60472da6a2bd138ae1b303d47a87de034e047b0d511b19cdefb1278fd0cbb`. The tested `libggml-cpu.a` SHA-256 was `09ad894bd780ea25b94e6ccde88712296d680abe36b191520ec7ded45bea44fa`. Different reference builds can change tensor names and floating-point reductions.

~~~sh
cargo build --locked --release -p ml2
g++ -std=c++23 -O2 -isystem "$LLAMA_PREFIX/include" scripts/llama-replay.cpp \
  -L"$LLAMA_PREFIX/lib" -Wl,--start-group -lllama -lggml -lggml-cpu -lggml-base \
  -Wl,--end-group -ldl -lpthread -fopenmp -o target/llama-replay
python3 -B scripts/numerical.py target/release/ml2 target/llama-replay \
  "$ML2_SMOL" "$ML2_LFM" "$ML2_QWEN" --cpu 4:32 1:1 > target/phase60.json
~~~

Each CPU argument is `threads:batch`. Add `1:32` and `4:1` to vary one setting at a time. Use `--mode complete` or `--mode chat` to isolate a fixture. The default covers both modes. Reports contain the public prompt and teacher token IDs.

A completed run with drift writes JSON with `promotion_allowed=false` and exits 1. A missing or inconsistent trace fails before producing a valid report. Require exit 0 and `promotion_allowed=true` for exact agreement across the selected cases. This strict diagnostic gate does not change the production CPU routing policy.
