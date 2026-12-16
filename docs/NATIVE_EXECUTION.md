# Native execution and qualification

The default command keeps CPU dispatch and FP16 KV history. The optional native routes use the same verified GGUF tokenizer. Only an explicit selection requests calibration or the Hexagon executable. The [phone report](SNAPDRAGON_NATIVE.md) covers both GGUF models, a physical HTP graph and a three-route selection trial.

## Dispatch

Use the [native build guide](../native/README.md). The following examples assume a local Android shell with the binaries already deployed. Pass @stdin in place of TEXT for up to 1 MiB of UTF-8 from stdin.

~~~sh
ML2_BACKEND=cpu ./ml2 "$MODEL" complete "The board voted to" 16 2 256
ML2_BACKEND=auto ML2_PROFILE=1 ./ml2 "$MODEL" complete "The board voted to" 16 2 256
ML2_BACKEND=adreno ML2_ADRENO_FFN=1 ML2_PROFILE=1 ./ml2 "$MODEL" complete "The board voted to" 16 2 256
~~~

Auto is opt-in. The measured 3a Pro build uses its prior CPU choice. Inputs over 64 tokens also default to CPU. See [bounded selection and overrides](PHASES_33_42.md). ML2_CALIBRATE=1 requests fresh calibration. The failed HTP artifact remains excluded. A capability check skips calibration when no eligible accelerator exists. Otherwise ML2 forms a CPU reference from the actual prompt and up to eight greedy tokens. The scheduler compares median elapsed time across three probes per candidate after a CPU warmup. An alternative must beat the current choice by more than 3%. This margin is a heuristic. Probes include model execution, CPU scheduling and readback. HTP timing includes child process creation and graph setup. OpenCL driver attachment and context file hashing occur outside the timed probes. Measure process wall time separately to account for all startup work.

- CPU and Adreno must reproduce generated IDs, end status and both logit hashes on the probes. A candidate with a changed worker budget, no GPU decode work or a detached accelerator is rejected. Device-specific FFN eligibility and CPU parity checks are described in [kernel notes](../native/adreno/kernel.md).
- HTP must reproduce token IDs and stopping behavior on each probe. The runner has no general logit-hash equivalence to a quantized CPU model. The final HTP result is buffered. A changed verified prefix or child process failure causes fallback before any output is exposed. The rest of a longer answer may diverge.
- Decisions are per CLI invocation. No persistent device ranking or seamless mid-sequence KV migration is implemented. Probes use the full input, so auto can greatly increase first-token latency for long prompts. Use a fixed qualified route for latency comparisons.
- For a thermal stop or memory refusal, native scheduling defers to the session governor. A detached GPU falls back to CPU in the decoder. The HTP child is monitored and can be stopped by the parent. No system-wide claim about maximum temperature follows from these checks.

## SmolLM2 Hexagon

The [QNN runner](../native/hexagon/README.md) supports one specific incremental graph layout for SmolLM2 135M. Supply the matching converted model, trusted binary and vendor libraries. The expected context digest must come from the trusted conversion manifest. Set both digests independently of the runtime inputs. Only the verified SmolLM2 GGUF digest is currently accepted by the Rust bridge.

~~~sh
export ML2_HTP_RUNNER="$RUNTIME_DIR/ml2-htp"
export ML2_HTP_CONTEXT="$MODEL_CONTEXT"
export ML2_HTP_GRAPH="$GRAPH_NAME"
export ML2_HTP_GGUF_SHA256=2e8040ceae7815abe0dcb3540b9995eaa1fa0d2ca9e797d0a635ae4433c68c2d
export ML2_HTP_CONTEXT_SHA256="$TRUSTED_CONTEXT_DIGEST"
ML2_BACKEND=htp ./ml2 "$SMOL_GGUF" complete "The board voted to" 16 2 256
~~~

The explicit HTP command fails on missing or incompatible artifacts. It skips the CPU quality probe. The Rust process validates the prompt and output budget, reclaims resident weights, supplies little-endian token IDs via stdin and passes all checkpoint stop IDs. The C++ loop retains graph and cache state throughout generation. The parent accepts bounded token IDs only after successful child termination. It decodes the full sequence through the same vocabulary. The runner reports internal first-prediction latency. The user sees the response after generation completes. On the tested device, all three complete HTP answers differed from the CPU reference. Keep this route experimental. No arbitrary GGUF conversion or LFM HTP graph is included.

## Mathematical experiments

| Control | Implementation | Admission |
|---|---|---|
| ML2_TMAC=1 | Q4_K single-token bit-plane lookup, 32-row tiles and 2 KiB activation tables reused across each tile | Preserves the Q4_K integer group sums, FP32 scale and offset order. Optional CPU route. |
| ML2_ATTN_TILED=1 | Tiled online attention on the CPU | Opt-in. Reordered accumulation can change logits. |
| ML2_KV_BITS=4 or 2 | Per-channel keys and per-token values with recent FP16 history | Lossy. The 2-bit path changed the LFM smoke result. |
| scripts/awq.py | Offline grouped weight scaling, quantization and held-out MSE check | Original FP32 projections only. The exported layer format is separate from runtime GGUF. |

The [T-MAC project](https://github.com/microsoft/T-MAC) motivated the lookup design. Four Q8 activation values form 16 signed subset sums. Each of four bit planes selects a subset, shifted by the plane significance. ML2 extracts the planes directly from the GGUF nibbles. That extraction can dominate execution time. This is an independent CPU implementation with no predicted speed advantage. See [tiled attention and KV evidence](ATTENTION_KV.md), [layer calibration](AWQ.md) and [QDC automation](QDC.md).

## Release checks

~~~sh
cargo test --release --workspace --all-features --locked
cargo clippy --release --workspace --all-features --all-targets --locked -- -D warnings
cargo build --release --locked -p ml2 --features adreno
python3 -B scripts/native-smoke.py target/release/ml2 "$ML2_SMOL" "$ML2_LFM"
python3 -B scripts/test_awq.py
python3 -B scripts/test_qdc_bench.py
bash native/adreno/host/check.sh
bash scripts/android-arm64.sh --adreno
bash native/hexagon/build-android.sh
~~~

The smoke script uses a deliberately wrong process peer to test rejection and fallback. It cannot measure QNN accuracy. The GPU host shim checks arithmetic on x86. It cannot measure OpenCL driver behavior. The QDC harness only operates on a pre-authorized serial and prepositioned files. Hardware qualification requires identical inputs, raw output checks, real thermal readings and the sustained runs described in the linked protocol.
