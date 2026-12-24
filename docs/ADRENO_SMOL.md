# SmolLM2 on Adreno

The same graph also passed on the Adreno 732 of a Xiaomi Pad 7 on 25 December 2026: the same 12 tokens, 17,604 dispatches, and a largest relative L2 error of 0.0000033 over 480 residual and 12 logit vectors. The rest of this page describes the first run, on the Adreno 810.

On 17 December 2026 the Nothing Phone (3a) Pro executed the complete SmolLM2 135M Instruct forward graph through KGSL. This is an opt-in Android ARM64 shell experiment. The default engine stays on CPU. The [device report](https://github.com/kishore-bot/ML2-Engine/blob/585ed7b/docs/measurements/sm7635-1217/adreno-smol.json) includes binary and checkpoint hashes, generated IDs, times, temperature and verification results. The [KGSL notes](ADRENO_RUNTIME.md) identify the tested phone, firmware and earlier shader diagnostics.

## What ran on the phone

- The [loader](../crates/ml2-decoder/src/adreno.rs) accepts the pinned 105,454,432-byte Q4_K_M GGUF only. The CPU verifies SHA-256, tokenizes the prompt, expands weights to FP32 and prepares the rotary table. It selects the embedding row by ID, schedules commands, reads logits and chooses the greedy token. There is no CPU fallback on a failed device request.
- The [GPU graph](../crates/ml2-compute/src/smol.rs) performs all 30 transformer blocks and the tied vocabulary projection. Operations include RMSNorm, Q/K/V projections, rotary embeddings, causal grouped-query attention, residuals and gated SiLU feed-forward layers. Each group of three query heads shares one KV head. The request retains K and V on the device.
- The [encoder](../crates/ml2-compute/src/kernel/a8xx/inference/smol.rs) stripes each 576- or 1,536-column row across 64 lanes and reduces partial sums in a second kernel. Adjacent lanes read adjacent columns. The output head is split into 4,096-row panels.
- The [KGSL session](../crates/ml2-compute/src/device/submission/android/resident.rs) uploads one 540,139,780-byte data arena and caches generated programs by shape in a separate 256 KiB GPU-read-only allocation. Every dispatch revalidates bounds and bindings. Each layer or output panel waits for its timestamp before command storage is reused. The runtime checks allocation guards and output finiteness.
- The loader requires at least 1.5 GiB available memory. Upload temporarily holds two copies of the expanded arena. GPU-only mode releases the host copy after upload. Verification mode retains it to run the scalar calculation after KGSL completion.

## Verification and limitations

The prompt `The capital of France is` used five tokens. Greedy generation of 12 tokens reached all 16 supported input positions. The last generated token has no subsequent forward pass. The phone completed 17,604 dispatches. The untraced run and traced run returned identical token IDs and text.

> Paris. Paris is a city known for its historical landmarks,

Verification checks every residual vector after a block and each complete 49,152-element logit vector. The maximum relative L2 error across 480 residual vectors and 12 logit vectors was 0.00000328, below the 0.001 threshold. The scalar reference uses separate arithmetic with the same graph and expanded weights. Shared graph mistakes can survive this check. The ordinary quantized CPU path chose a different third token on this prompt in a separate five-token run. Full generation parity with the production CPU engine or llama.cpp remains open.

## Short comparison

Three rotating rounds used the same prompt, two generated tokens and the same GGUF. Each process produced ` Paris.`. The CPU engines used four threads, batch 32 and context 1,024. The GPU path processes one position at a time. These short medians do not establish sustained throughput.

| Engine | File load and preparation (ms) | First token after setup (ms) | Forward through second token (ms) |
| --- | ---: | ---: | ---: |
| ML2 direct KGSL, expanded FP32 | 776.75 | 724.56 | 872.34 |
| ML2 ARM CPU | 107.67 | 57.75 | 77.45 |
| Pinned llama.cpp I8MM CPU | 159.00 | 66.78 | 87.40 |

GPU forward timing excludes allocation, upload and teardown. The median GPU device call including those costs took 1,601.72 ms after file preparation. The CPU columns use each engine's own timing definitions. The GPU-only 12-token run took 2,454.47 ms in forward passes and 3,072.14 ms in the device call. Peak reported Android thermal status was 0. This was a short GPU test. The [20-minute run](https://github.com/kishore-bot/ML2-Engine/blob/585ed7b/docs/SM7635_CROSSOVER.md) measured CPU builds.

The largest visible costs are expanding the 105 MB model into a 540 MB arena, processing prompts serially and issuing 1,080 shader dispatches per input position before the output head. The next measurements should isolate upload, queue waits and per-operation GPU time. Prioritize quantized GPU weights and batched prefill before considering default routing. Qwen3 and LFM2.5 have no GPU path yet.

## Reproduce

Use the Linux Android NDK r30 environment with the pinned toolchain. Build from the repository root.

~~~sh
export CARGO_TARGET_AARCH64_LINUX_ANDROID_LINKER="$ANDROID_NDK/toolchains/llvm/prebuilt/linux-x86_64/bin/aarch64-linux-android30-clang"
cargo build --release --locked -p ml2-decoder --features adreno-smol \
  --example adreno_smol --target aarch64-linux-android
cargo test --release --locked -p ml2-compute --features smol
~~~

Stage the example as `adreno_smol` alongside `smol.gguf`, `rust-arm64` and the pinned `ref-i8mm` in a private test directory on the authorized phone. Use [the guarded runner](../scripts/adreno-smol.py) for the device comparison.

~~~sh
python3 -B scripts/adreno-smol.py --serial "$serial" --remote "$remote" > report.json
~~~

For a different prompt the example takes `adreno_smol MODEL PROMPT TOKENS --verify` or `--gpu`. The runner enforces the existing phone watchdog. Use the same guard for custom tests. A request must satisfy `prompt_tokens + generated_limit - 1 <= 16`. A missing driver, incompatible device, insufficient available memory, verification error or timeout stops the request.
