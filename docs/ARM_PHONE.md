# Android ARM64 phone runtime

The deployment target is an ARM64 Android phone. The first hardware target is the Snapdragon 7s Gen 3 in the Nothing Phone (3a) Pro. The accelerated paths remain opt-in until they meet the phone accuracy, memory and thermal gates.

## Build and verification

Run `bash scripts/verify-arm-phone.sh` from WSL with the Linux Android NDK in ANDROID_NDK, Rust targets aarch64-linux-android and aarch64-unknown-linux-musl, and qemu-aarch64 on PATH or in QEMU_AARCH64. Use an output directory without spaces for CARGO_TARGET_DIR. Set QNN_SDK_ROOT to include the Hexagon runner. Set ML2_SMOL to the original 135M Q4_K_M GGUF for the separate injected-failure integration test.

The script cross-builds Android executables in target/arm-phone. It runs ARM Linux Rust tests and a static Android arithmetic harness under QEMU. The harness lowers the OpenCL entry-point calling convention to run the math on ARM. Device driver execution, memory residency, power, thermal limits and tokens per second require real hardware. The Android files are command-line executables. The Hexagon runner also needs compatible QAIRT libraries and compiled contexts.

See [Phases 53-57](PHASES_53_57.md) for the latest ARM64 results and model parity checks.

The earlier ARM64 workspace suite passed 132 tests with nine skipped. The separate real-GGUF test for GPU phase selection, injected failures, memory trim and streaming also passed. Both targeted attention and KV reruns passed 22 tests each. See the [binary digests](measurements/arm-phone/binaries.sha256), [ARM release results](measurements/arm-phone/tests.txt), [attention fixtures](measurements/arm-phone/attention.txt) and [model evidence](measurements/arm-models/README.md).

## Execution choices

| Area | Smartphone behavior | Limits |
|---|---|---|
| Attention | ML2_ARM_ATTN_BLOCK=1 enables four NEON accumulation chains and a register-blocked page path. The exact path keeps FP16 rounding boundaries. | Compare long-prompt logits and timings on the device before changing the default. |
| KV | ML2_KV_BITS=2 or 4 plus ML2_KV_REFINE=1 fits scale and offset to each cold group, retaining the candidate only when its measured squared error falls. | Same packed storage. Extra work when packing pages. The default remains 16-bit. |
| Adreno | ML2_BACKEND=adreno, ML2_ADRENO_FFN=1 and ML2_ADRENO_BATCH=1 keep gate, up, activation packing and down on the GPU for eligible batches of 1 through 128 tokens. | Q5_0 or Q4_K gate/up and Q4_K or Q6_K down. CPU owns residual, attention and KV. Cross-layer state remains on CPU. |
| Scheduling | ML2_ADRENO_PHASE selects prefill, decode or both in explicit Adreno mode. ML2_BACKEND=auto with ML2_CALIBRATE=1 compares those three placements with the fixed CPU result, including initialization, score checks and a 3% threshold. | Calibration repeats work. Default auto stays on CPU for long prompts or measured CPU routes. Governor reductions pause GPU dispatch. Active allocations stay in memory accounting. |
| Hexagon | Set the ordinary AR1 variables from the [native instructions](../native/hexagon/README.md), then ML2_HTP_AR128_CONTEXT, ML2_HTP_AR128_CONTEXT_SHA256 and ML2_HTP_AR128_GRAPH to use paired graphs for prompts of at least 128 tokens. Short prompts use AR1. | Only the original SmolLM2 135M Q4_K_M binding is eligible. Automatic HTP requires full output agreement with CPU. Above eight output tokens it requires explicit calibration. The old failed graph remains excluded from automatic selection. |
| Models | The digest table covers 12 SmolLM2 Instruct variants across 135M, 360M and 1.7B. New storage types include IQ4_XS, IQ4_NL and Q4_1. Qwen3-4B chat uses its nonthinking template. | All twelve headers were inspected. New 135M IQ4_XS and Q4_0 each generated two tokens, and Qwen3 generated one token. No broad model-quality claim follows. |
| English summaries | The CLI and framed interface share prompt preparation and output checks. SmolLM2 receives the full document so the model can resolve subjects and pronouns. Keep at most three source sentences for fallback. Bind numbers to signs, decimal points, currencies, months and recognized units. Reject repeated quantities. | Lexical checks can miss meaning, unusual dates, conflicting subjects or negation. Record generated, edited_generation and source_extract separately. |

The memory check reserves the CPU workspace, caller reserve and an additional 128 MiB before speculative offload. Context file size is a lower-bound estimate for the HTP path. The runtime continues checking pressure during generation. A failed device dispatch cannot mark a later request as verified.

## ARM summary check

The first attempt removed standalone obsolete dates before generation. This also removed the subject in a store memo. The 135M model repeated the replacement date and confused it with the desk count. With the complete input restored for SmolLM2, [three short memo checks](measurements/arm-phone/summaries.txt) preserved the updated dates, quantities and causes and excluded the obsolete dates. All three were edited generations. These are development fixtures used to improve the checker. They cannot establish general summary quality.

The ARM runs used QEMU max with the verified SmolLM2 135M Q4_K_M, two threads, a 256-position context and a 96-token limit. ML2_ARM_ATTN_BLOCK, ML2_MULTI_TOKEN, ML2_ARM_Q5X4 and ML2_ARM_Q6X4 were set to 1. Deployment still needs a separate held-out evaluation.

## Interpretation

On a [60-token ARM replay](measurements/arm-phone/kv-replay.json) with the 135M model, FP16, ordinary KV4 and refined KV4 selected the same top tokens at four steps. Relative to FP16, mean absolute logit error on the four forced targets increased from 0.147714 to 0.188375 with refinement. The test used teacher IDs 25312, 260, 725 and 253, two threads and a 256-position context. This limited result is a reason to keep refinement disabled by default. It does not establish a general effect on generation.

A single synthetic 16-token page with width 64 showed a 27.6% reduction in combined key/value squared reconstruction error at two bits and 8.3% at four bits. This result measures numerical reconstruction only. Real model validation still needs held-out prompts at long contexts.

The attention and page layout work draws on [KIVI](https://arxiv.org/abs/2402.02750). The offload design follows the memory-traffic concerns in [Qualcomm's OpenCL guidance](https://www.qualcomm.com/news/onq/2016/06/better-opencl-performance-qualcomm-adreno-gpu-memory-optimization) and [Adreno inference overview](https://www.qualcomm.com/developer/blog/2024/11/introducing-new-opn-cl-gpu-backend-llama-cpp-for-qualcomm-adreno-gpu). The runtime adapts workload to the [Android thermal API](https://developer.android.com/games/optimize/adpf/thermal). The [physical qualification criteria](PHASES_43_52.md) remain open.
