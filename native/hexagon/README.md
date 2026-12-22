# ML2 native Hexagon runner

This standalone Android CLI calls the Qualcomm QNN HTP backend. It selects an HTP provider, opens a compatible precompiled QNN context, retrieves one named graph and executes either one raw tensor call or a sequence of incremental decoding steps. Any HTP error fails the request. The program never substitutes CPU execution.

The caller supplies a trusted context compiled for the target SoC and runtime, including the model's quantization and graph boundaries. GGUF loading, conversion, tokenization and placement decisions are outside this command. A graph can represent a whole model or a smaller operation.

## Build on Linux or WSL

The interface targets the QAIRT 2.40 headers. The SDK, NDK, model and vendor libraries remain external.

~~~sh
export QNN_SDK_ROOT=/path/to/qairt/2.40.0.251030
export ANDROID_NDK=/path/to/android-ndk-r30
bash native/hexagon/build-android.sh
~~~

The executable is `target/aarch64-linux-android/release/ml2-htp` for Android arm64, API 30 or later. Deploy it with matching Android `libQnnSystem.so`, `libQnnHtp.so`, `libc++_shared.so`, the HTP stub for the target DSP revision and its corresponding DSP skeleton. Use the vendor deployment instructions for your device and SDK license. Keep host libraries out of Android's library path.

## Execute on a provisioned device

Use an app-private or dedicated shell directory with trusted libraries. Set the paths for your deployment. Keep the mapped context and inputs unchanged until the command exits.

~~~sh
export LD_LIBRARY_PATH="$RUNTIME_DIR"
export ADSP_LIBRARY_PATH="$DSP_DIR"
"$RUNTIME_DIR/ml2-htp" inspect "$MODEL_CONTEXT"
"$RUNTIME_DIR/ml2-htp" run "$MODEL_CONTEXT" "$GRAPH_NAME" "$INPUT_DIR" "$NEW_OUTPUT_DIR"
~~~

1. Read the graph name and tensor list from `inspect`. This operation checks metadata through QNN System and does not execute a graph on the NPU.
2. Provide one raw file per input using the printed index and type, such as `in_0.i32.raw` and `in_1.f16.raw`. Serialize contiguous little-endian data in the graph's declared dimension order with the exact printed byte length. The runner verifies file names and sizes. It cannot infer whether raw bytes carry the intended semantic values.
3. Set the output path to a directory that does not yet exist under a writable parent. Only consume the result on exit status 0. Files follow the output list, for example `out_0.f32.raw`. Setup time includes backend and device initialization, context deserialization and graph lookup. Execution time measures the synchronous QNN graph call alone. Neither includes raw file I/O or metadata inspection.
4. Compare outputs against reference values for the same graph, inputs, layout and quantization. For fixed-point fields use `real = (stored + offset) * scale` with the printed per-tensor parameters. Check for nonfinite values, absolute and relative errors, and prediction agreement before considering routing to this path.

## Supported I/O

- Mandatory dense, fixed shapes with 1 to 16 dimensions on QNN tensor v1 or v2. Up to 1,024 inputs and 1,024 outputs with a combined 512 MiB buffer limit per graph. Model weights and QNN internal allocations are separate.
- Integer tags `i8`, `u8`, `i16`, `u16`, `i32`, `u32`, `i64`, `u64`. Floating point `f16`, `f32`. Per-tensor fixed point `sq8`, `uq8`, `sq16`, `uq16`.
- Unsupported descriptors fail explicitly. Inspection visits every graph. Execution checks the requested graph's descriptors and rejects a missing or duplicate name.

## Stateful SmolLM2 generation

~~~sh
"$RUNTIME_DIR/ml2-htp" decode "$MODEL_CONTEXT" "$GRAPH_NAME" prompt.u32.raw 32 "$EOS_ID"
~~~

The same CLI accepts `-` in place of the prompt file for stdin. Supply a nonempty sequence of unsigned 32-bit little-endian token IDs followed by EOF. The generation limit is a positive integer and trailing arguments are optional decimal stop IDs. The runner writes space-separated generated IDs excluding the stop token and a newline on stdout after successful inference and release. Stderr reports `backend=QNN_HTP prompt_tokens=N generated=N ended=0|1 setup_ms=... ttft_ms=... elapsed_ms=...`. Time to first prediction and total generation time exclude setup. These are internal timings. Output is buffered, so time to the first displayed token also includes the rest of generation.

The supported ABI matches the SmolLM2 135M incremental graph written by the export script of the sibling Ml Engine project. That script is not in this repository. Compile the graph for the actual target SoC, QNN version and HTP architecture. Only use a verified context paired with its exact original checkpoint and tokenizer. Tensor shapes cannot establish model identity.

| Tensor | Shape | Representation |
|---|---|---|
| tokens | 1 x 1 | i32 or u32 |
| position | 1 | i32 or u32 |
| mask | 1 x 1 x 1 x C or 1 x 1 x C x 1 | real |
| past | 60 x (C-1) x 3 x 64 or 60 x 3 x 64 x (C-1) | real |
| logits | 1 x 49152 | real |
| delta | 60 x 1 x 3 x 64 or 60 x 3 x 64 x 1 | real |

Real tensors use f16, f32 or per-tensor signed or unsigned 8/16-bit fixed point. C is 2 through 8,192. Prompt length plus requested generation must fit C. One QNN context, graph and I/O allocation are reused for all steps in the request. Prefill feeds one token per invocation. The mask exposes prior positions and the final current-token slot. Future slots are masked at -100. The host computes greedy argmax with lowest-index tie breaking, checks for nonfinite scores and deltas, converts each delta to the past tensor's own layout and encoding, and commits only after validation. Fixed-point conversion rounds to nearest. Both AR1 and AR128 reject out-of-range KV values before committing the step or chunk. Calibration and prediction drift still need real graph checks. The host modifies one logical KV slot each step. QNN may still transfer or process the entire cache. The raw cache at C=8192 and 16 bits is about 180 MiB.

## Host contract tests

~~~sh
clang++ -std=c++23 -O2 -Wall -Wextra -Werror -isystem "$QNN_SDK_ROOT/include/QNN" native/hexagon/test-decode.cpp -o /tmp/ml2-test-decode
/tmp/ml2-test-decode
~~~

These checks use synthetic outputs, including 7,168 prompt positions and 1,024 requested tokens. They exercise graph shape validation, KV updates in both layouts, scaled zero points, mask updates, EOS, tied logits, capacity checks and rejection of nonfinite graph results. They provide no device throughput or real-model accuracy result. The Android ARM64 build was cross-compiled against QAIRT 2.40 and NDK r30. Physical HTP results follow below.


## Physical SmolLM2 trial on Snapdragon 7s Gen 3

The [device logs](https://github.com/kishore-bot/ML2-Engine/blob/585ed7b/docs/measurements/native/htp.json) record three short greedy completions through the Rust CLI on the Nothing Phone (3a) Pro. The HTP backend used a fixed 8,192-position W8A16 context with one invocation per token. The CPU used the corresponding Q4_K_M GGUF. Both requested 8 generated tokens, two CPU threads, a CLI context budget of 256 and a batch of one. The first default-batch attempt was denied by the budget policy under Android light thermal status. The repeated trials kept the same thermal guard at 42 degrees C and observed battery temperatures of 35 to 36 degrees C.

| Prompt tokens | CPU first token ms | HTP first prediction ms | HTP setup ms | CPU post-first tokens/s | HTP post-first tokens/s |
|---:|---:|---:|---:|---:|---:|
| 4 | 87.51 | 4854.24 | 1007.13 | 38.82 | 0.97 |
| 6 | 403.26 | 6179.20 | 801.84 | 28.23 | 0.86 |
| 17 | 362.15 | 21357.17 | 782.41 | 37.94 | 0.79 |

All HTP requests ran to completion. None of the three complete outputs matched CPU text. The initial visible word agreed in each pair. Treat this as proof of execution only. The graph remains unsuitable for automatic selection on this evidence. The two quantization formats, calibration and KV transfers need separate controlled comparisons. These timings exclude GGUF open, digest checks and output delivery. HTP first prediction excludes its separate graph setup. No sustained 8K workload was run in this trial.

## Diagnose prediction drift

Use `ML2_HTP_TRACE=1` only for a public diagnostic prompt. Decoding then sends one `htp_step` line per position to stderr after successful release. Stdout keeps its token-only protocol. Step logs include raw token IDs, so keep private documents out of these traces.

For a controlled comparison, use the same exact token IDs as the CPU reference. Write the prompt IDs followed by the CPU greedy IDs as consecutive little-endian u32 values, with no header or padding. Pass the prompt length in tokens. A dash in the token file position reads stdin.

~~~sh
"$RUNTIME_DIR/ml2-htp" compare "$MODEL_CONTEXT" "$GRAPH_NAME" "$TOKEN_FILE" "$PROMPT_LENGTH"
~~~

The runner feeds the supplied IDs even after a disagreement. Each row records the input position, two largest logits, their margin and the effective blocked mask value. Generated steps also report the expected ID, its logit, and the gap to the device's top choice. Successful traces have `kv_clipped=0`. Clipping reports the position and plane and aborts the request. `kv_max_error` is the largest absolute difference between the decoded delta and the newly committed cache entry. Its `kv_plane` is meaningful only when the error is positive. Even planes are keys, odd planes are values. Zero transfer error still permits quantization inside the graph.

Exit 0 means all requested IDs matched. Exit 3 signals disagreement and retains the diagnostic output. `first_mismatch` is the zero-based continuation index or -1. Other errors invalidate the comparison. Matching a short continuation cannot establish equivalence of the models. The calibration metadata for the tested context digest contains 17 snapshots at positions 0 through 31. A long-context study must independently check later positions against the source graph.

## Calibrate with actual long prefixes

Use [the ML2 calibration wrapper](../../scripts/htp_calibration.py) with Python 3.11+, the trusted sibling exporter's compile_kv.py, ONNX Runtime, ONNX and NumPy. Use a self-contained 8192-position floating-point SmolLM2 ONNX graph from the trusted source weights and its known SHA-256. Supply a JSON list of exactly 8192 unpadded IDs from one public document with the matching tokenizer. Keep held-out prompts and private data out of calibration. The helper cannot verify document provenance from integer IDs.

~~~sh
python3 -B scripts/htp_calibration.py "$ONNX" "$IDS" "$NEW_DIR" \
  --compiler "../Ml Engine/scripts/htp/compile_kv.py" --model-sha256 "$TRUSTED_ONNX_SHA256"
~~~

Reserve about 4 GiB for eleven FP32 cache snapshots in addition to the graph and build artifacts. The default samples only. Add `--compile` in the configured QAIRT environment with a fresh directory to run the quantizer and verify the resulting context manifest. Omit `--compiler` to audit existing outputs. The helper checks the incremental reference results, source and token digests, causal masks, positions, input list and boundary KV rows across all 60 planes. It rejects the previous short-only calibration. It does not convert a failed validation into a hardware qualification. Use the teacher-forced comparison on held-out prompts before considering the new binary.

## Experimental 128-token prompt processing

The standalone runner accepts two explicit HTP graphs. Normal `decode` uses AR1. An explicit Rust HTP request can provide `ML2_HTP_AR128_CONTEXT`, `ML2_HTP_AR128_GRAPH` and `ML2_HTP_AR128_CONTEXT_SHA256` alongside the AR1 settings. Auto excludes both graphs. Verify the provenance and digests of both binaries, the source checkpoint, the tokenizer and the target runtime before invoking this command. Shape checks cannot detect two different sets of weights.

~~~sh
"$RUNTIME_DIR/ml2-htp" decode128 "$AR1_CONTEXT" "$AR1_GRAPH" \
    "$AR128_CONTEXT" "$AR128_GRAPH" "$TOKEN_FILE" "$MAX_NEW" "$EOS_ID"
~~~

Both contexts must implement the same fixed SmolLM2 window C, with 129 through 8,192 slots. Prompts shorter than 128 IDs skip the AR128 context and use AR1 throughout. Prompt length plus maximum generated tokens must fit C. Use the same unpadded little-endian u32 format as `decode`. The second graph follows the sibling exporter's `--chunk 128` contract.

| Tensor | AR128 dimensions | Checks |
|---|---|---|
| tokens | 1 x 128 | Same integer type as AR1 tokens |
| position | 1 | Same integer type as AR1 position, absolute first position |
| past | 60 x (C-128) x 3 x 64 or 60 x 3 x 64 x (C-128) | Same layout, data type, scale and offset as AR1 past |
| logits | 128 x 49152 | All finite. The last row supplies the prediction |
| delta | 60 x 128 x 3 x 64 or 60 x 3 x 64 x 128 | Finite, converted using the past encoding. Saturation rejects the chunk |

The AR128 graph builds its own causal mask. Full chunks share one compact KV allocation with the AR1 graph. The final chunk expands the cache in reverse row order, restores encoded zeros for unused slots and opens the AR1 mask only for committed positions. AR128 releases its execution context before AR1 loads. A partial tail runs through AR1. Aligned prompts use the last chunk's prediction directly. No padding, token replay or CPU substitution occurs. An error aborts the request before generated text is emitted.

The extra stderr line records chunk and tail counts. TTFT includes the change of contexts. Setup includes loading AR128. Use `ML2_HTP_TRACE=1` for either decoding mode. `compare128` runs the two-graph teacher-forced comparison. The [evidence guide](../../docs/HTP_BUNDLE.md) describes log collection and auditing. The host contract tests use synthetic executors for both layouts, exact and partial chunks, two successive chunks, bounds, EOS, quantization overflow and incompatible bindings. They passed under optimized Clang and ASan/UBSan. The Android executable cross-compiled with NDK r30 and QAIRT 2.40. A matched physical AR128 graph is still required to compare logits, cache values, token sequences, memory and timings with AR1 alone.
