# Native execution and qualification

The default command keeps CPU dispatch and FP16 KV history. The optional native routes use the same verified GGUF tokenizer. Only an explicit selection requests calibration or the Hexagon executable. The [phone report](SNAPDRAGON_NATIVE.md) covers both GGUF models, a physical HTP graph and a three-route selection trial.

## Dispatch

Use the [native build guide](../native/README.md). The following examples assume a local Android shell with the binaries already deployed. Pass @stdin in place of TEXT for up to 1 MiB of UTF-8 from stdin.

~~~sh
ML2_BACKEND=cpu ./ml2 "$MODEL" complete "The board voted to" 16 2 256
ML2_BACKEND=auto ML2_PROFILE=1 ./ml2 "$MODEL" complete "The board voted to" 16 2 256
ML2_BACKEND=adreno ML2_ADRENO_FFN=1 ML2_PROFILE=1 ./ml2 "$MODEL" complete "The board voted to" 16 2 256
~~~

[Phase 68](PHASE_68.md) replaces per-request accelerator probes. Auto uses CPU and can reuse a matching offline CPU profile. It skips unqualified HTP and Adreno backends even when their artifacts are present. `ML2_BACKEND=auto ML2_CALIBRATE=1` requires a private `ML2_ROUTE_CACHE` directory and exits after benchmarking without generating a visible answer.

Explicit experiments buffer text until execution has passed the requested checks. The explicit Adreno command fails if no GPU work ran, the accelerator detached or execution recorded a failure. Use `ML2_DISABLE_HTP=1` or `ML2_DISABLE_ADRENO=1` to disable each experimental CLI route separately.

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
