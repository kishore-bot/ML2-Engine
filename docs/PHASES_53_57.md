# Phases 53-57 on Android ARM64

[Model maths and measured bottlenecks](research/MODEL_MATH.md) motivated these changes. The target is on-device prompt processing and generation. An optimization must preserve output and improve real phone results before becoming a performance default.

## Execution paths

| Phase | Control | What the code does |
| --- | --- | --- |
| 53 | `ML2_PROFILE=1` | Separates prefill and decode in `Phases.math`. Counts logical multiply-accumulates (MACs), causal scores, KV rows and eliminated work. Times embedding lookup, normalization, QKV, attention output projection, convolution and feed-forward. |
| 54 | `ML2_ARM_ATTN_PAIR=1` | Reuses a key across two query heads in exact ARM NEON attention. Each head keeps its own accumulation and softmax state. An odd head uses the existing dot product. Exact tails now use 8, 4, 2 and 1 query tiles, so a seven-row tail takes three scans. |
| 55 | `ML2_ARM_Q5PAIR=1` | Applies two Q5_0 weight rows to four packed activations. Uses DOTPROD where available, with NEON fallback and the existing path for incomplete tiles. |
| 56 | `ML2_LAST_ONLY=1` | Appends all final-layer keys, values or convolution history. Computes only the last requested query and mixer output. Skips the remaining final FFN row in intermediate prompt batches. |
| 57 | `ML2_ARM_LAYOUT=1` | Reserves space for packed input and output lines in the panel budget. Prefers 16-float stripes when enough independent jobs remain. Uses a bounded stack view for one task and one compact array of slice references for multiple tasks. |

The four new optimization switches default off. Set them before starting the process. Use `ML2_MULTI_TOKEN=1` for batched projection experiments. The layout uses a 64-byte line estimate and a 16 KiB fallback budget when the pool has no explicit budget. These are tuning assumptions. Changing them does not change the GGUF or require a second model copy.

[Attention](../crates/ml2-decoder/src/profiles/attention.rs) and [paired Q5](../crates/ml2-tensor/src/quant/arm/q5.rs) preserve the order of operations within each result. The new paths require compatible shapes and ARM floating-point settings. [Projection scheduling](../crates/ml2-decoder/src/profiles/stream.rs) keeps row pairs together. [RequestContext](../crates/ml2-decoder/src/profiles/request.rs) exposes `append_prefix` for intermediate batches. It invalidates prior scores. Finish the prompt with `evaluate` before requesting logits. The runtime handles this for both generation and replay. Audit, accelerator and ggml repack paths retain the full final mixer.

## How to read the profile

One dense projection from K inputs to M outputs for T tokens accounts for T x M x K MACs. For H query heads of width D and V visible positions **after** appending a batch, evaluating only the last R queries gives H x R x (2V + 1 - R) / 2 causal scores. The dot product and value update account for 2D MACs per score. A KV row counts a token at one attention layer.

[The counters](../crates/ml2-decoder/src/profiles/math.rs) exclude the cost of softmax, normalization, packing, cache misses and other non-matrix work. They describe equivalent dense arithmetic. `skipped_macs` compares with ML2's existing last-row FFN baseline. `format_macs` follows the same order as `kernel` in [phases.rs](../crates/ml2-decoder/src/profiles/phases.rs). Each new wall time includes nested operations. Adding these times to existing projection, kernel or worker times would double-count work.

## Verification in WSL

The Android CPU, Adreno and Hexagon command-line binaries were cross-built. [SHA-256 digests](measurements/arm-math/binaries.sha256) identify those files. The full release suite used ARM Linux under QEMU. The OpenCL arithmetic harness executed the kernel math on emulated ARM CPU. Qualcomm driver execution requires the phone.

[Release test results](measurements/arm-math/tests.txt) cover 138 passing workspace tests. Separate runs exercised the eight model-dependent tests, including the new prefix regression, cancellation, replay, streaming, memory trimming and fallback. The prefix regression checked every final logit bit after discarding intermediate scores. Two additional attention and KV configurations each passed 23 tests. The physical Adreno test and host timing microbenchmark were excluded.

The [real GGUF comparison](measurements/arm-math/parity.json) contains 12 runs in fresh ARM64 processes with two threads. All compared configurations matched prompt IDs, output IDs, text, prefill and decode logits hashes. SmolLM2 short includes the baseline, each new switch alone and all four together. The other three cases compare the baseline with all four together. Both sides enable batched projections, exact attention reuse, ARM attention blocking and a query tile limit of eight.

| Model and case | Input / generated tokens | Batch | KV rows kept | Scores skipped | Dense MACs skipped | Share of baseline MACs |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| SmolLM2 short | 13 / 3 | 8 | 390 | 702 | 10,706,688 | 0.77% |
| SmolLM2 counting | 189 / 4 | 64 | 5,670 | 159,894 | 150,522,624 | 0.74% |
| SmolLM2 memo | 89 / 32 | 32 | 2,670 | 35,244 | 68,212,224 | 0.73% |
| LFM2.5 short | 5 / 2 | 3 | 30 | 0 | 67,108,864 | 1.30% |

The savings come from Phase 56. LFM2.5 ends with a convolution, so it saves projection work while retaining every attention score. The paired kernels aim to execute the same arithmetic more efficiently. Their benefit requires a timed device experiment. These checks compare ML2 against itself. They establish neither llama.cpp parity nor summary quality.

### Repeat the model comparison

Use the verified SmolLM2-135M-Instruct and LFM2.5-1.2B-Instruct Q4_K_M checkpoints from the [ARM model notes](measurements/arm-models/README.md). In WSL set `ML2_SMOL`, `ML2_LFM`, `ANDROID_NDK` and optionally `QNN_SDK_ROOT`. Run from the project root with the Rust targets installed.

~~~bash
export QEMU_AARCH64=${QEMU_AARCH64:-qemu-aarch64}
export CARGO_TARGET_DIR="$(realpath -m target/arm-checks)"
bash scripts/verify-arm-phone.sh
arm=aarch64-unknown-linux-musl
export CARGO_TARGET_AARCH64_UNKNOWN_LINUX_MUSL_LINKER=rust-lld
export CARGO_TARGET_AARCH64_UNKNOWN_LINUX_MUSL_RUSTFLAGS="-Lnative=$CARGO_TARGET_DIR/compat"
export CARGO_TARGET_AARCH64_UNKNOWN_LINUX_MUSL_RUNNER="$QEMU_AARCH64 -cpu max"
cargo build --release --locked --target "$arm" -p ml2
python3 scripts/arm-math-check.py --qemu "$QEMU_AARCH64" \
    --binary "$CARGO_TARGET_DIR/$arm/release/ml2" --smol "$ML2_SMOL" \
    --lfm "$ML2_LFM" --long --out "$CARGO_TARGET_DIR/math.json"
ML2_ARM_Q5PAIR=1 ML2_ARM_LAYOUT=1 ML2_ARM_ATTN_PAIR=1 ML2_LAST_ONLY=1 \
ML2_QUERY_TILE=8 ML2_ARM_ATTN_BLOCK=1 cargo test --release --locked \
    --target "$arm" -p ml2-runtime --all-features --test session --test replay \
    --test streaming -- --include-ignored --test-threads=2
~~~

### Phone decision

The [20-minute comparison](measurements/arm57/REPORT.md) tested the four switches together on three models. The individual switch sweep and sustained workload remain open.

Run the same checkpoint and prompt IDs with fixed threads, batch, context and thermal starting conditions. Alternate baseline and candidate runs. Isolate each switch before combining them. Record TTFT, prefill time, decode rate, peak memory, battery temperature, output IDs and logits hashes. Compare cold and warm sessions separately. Reject changed outputs and stop at the 42 C battery cutoff. Comparing ML2 with optimized llama.cpp on 7,168 input positions plus 1,024 generated tokens at sustained 4 tokens/s remains open.
