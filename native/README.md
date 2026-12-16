# ML2 on Snapdragon

The default GGUF engine uses the [native CPU path](cpu.md). The optional [Adreno kernel](adreno/kernel.md) is part of that decoder. A separate [Hexagon runner](hexagon/README.md) accepts a precompiled graph. The [Snapdragon phone trials](../docs/SNAPDRAGON_NATIVE.md) support keeping CPU as default. Sustained qualification remains open. Measurements from the former Vulkan experiment are historical only.

| Input | Execution | If unavailable |
|---|---|---|
| GGUF with ML2_BACKEND=cpu or unset | Native Rust kernels with runtime ARM feature checks | Portable kernels for supported formats |
| GGUF with ML2_BACKEND=adreno | Qualcomm OpenCL GPU for eligible single-token matrix products, CPU for other work | Explicit initialization error if no matching driver. CPU fallback for declined operations, numerical faults or memory pressure |
| GGUF plus compatible SmolLM2 incremental graph with ML2_BACKEND=htp | Native QNN token loop with KV updates | Explicit failure |
| QNN HTP context and typed tensor files | ml2-htp runs one named graph on the Hexagon backend | Explicit error, no substitution |

See [native routing and qualification](../docs/NATIVE_EXECUTION.md) for ML2_BACKEND=auto, graph bindings, the CPU experiments and limitations.

## Adreno

Build on WSL with the Android ARM64 Rust target and ANDROID_NDK set to the Linux NDK. The feature is separate from the default CPU artifact.

~~~sh
bash scripts/android-arm64.sh --adreno
~~~

The result goes under `$CARGO_TARGET_DIR/adreno/aarch64-linux-android/release/ml2`, with `target` as the default root. Run these commands in a provisioned Android shell using the same executable, model and thread budget for both modes.

~~~sh
ML2_PROFILE=1 ML2_BACKEND=cpu ./ml2 "$MODEL" complete "The board voted to" 12 2 256
ML2_PROFILE=1 ML2_BACKEND=adreno ML2_ADRENO_MIB=128 ./ml2 "$MODEL" complete "The board voted to" 12 2 256
~~~

The dynamic loader requests `libOpenCL.so` in the process's standard library namespace. It accepts GPU devices identifying as Qualcomm Adreno with little-endian storage, round-to-nearest FP32 and a CPU comparison on first use. The optional resident feed-forward path additionally requires FMA and correctly rounded division. The driver compiles the embedded OpenCL C source when attaching. An Android app targeting API 31 or newer must request access to the vendor library inside its application manifest, subject to vendor exposure.

~~~xml
<uses-native-library android:name="libOpenCL.so" android:required="false" />
~~~

This CLI does not require an APK. A shell result alone cannot verify app namespace access. See [Android native library requirements](https://developer.android.com/guide/topics/manifest/uses-native-library-element) and the [Qualcomm OpenCL guide](https://docs.qualcomm.com/doc/80-NB295-11/80-NB295-11_REV_C_Qualcomm_Snapdragon_Mobile_Platform_Opencl_General_Programming_and_Optimization.pdf).

## What runs on each processor

- The CPU owns parsing, integrity checks, tokenization, activation packing, attention, KV, sampling and the worker pool. The decoder can overlap a Q5_0 query with CPU key and value projections or a Q4_K gate with the CPU up projection. Other eligible single-input operations include Q5_0 and wide Q4_K or Q6_K matrices with 4,096 or more columns. Batched prefill stays on CPU. ML2_ADRENO_FFN=1 optionally retains gate, up, activation and down intermediates on device within an eligible feed-forward block. Attention and the inter-layer residual stay on CPU.
- Each session owns one GPU context, in-order queue, kernel, matrix cache and pair of scratch buffers. The blocking packed-input upload finishes before the caller can reuse the staging buffer. Dispatch is flushed for CPU overlap. Readback waits on that same queue. The session associates cached weights with one verified model and checks matrix shape on reuse.
- ML2_ADRENO_MIB defaults to 128 and accepts 1 through 1,024. The cap includes OpenCL weight buffers, device input and output, and the packed host staging area. The original resident GGUF, driver allocations, program and bookkeeping consume additional RAM. When a new matrix exceeds the remaining cap it runs on CPU. Streaming and nonzero CPU panel budgets conflict with this route. Session trim releases the backend.
- The decoder compares each new matrix's first GPU result against its CPU packed reference bit for bit before use. Subsequent calls check finite scores. There is no guarantee of equivalence for every later input. A mismatch or execution error drops the route and uses the existing CPU recovery path. Device attachment alone is insufficient evidence of GPU work.
- Qualcomm HTP requires a context built for a compatible target. The [QNN HTP documentation](https://docs.qualcomm.com/bundle/publicresource/topics/80-63442-10/htp_backend.html) describes supported operations and deployment. A GGUF file cannot be passed to that interface as a context. Token generation currently requires the SmolLM2 incremental ABI. Prefill replays one token at a time.

## Qualification still required

1. Compile both CPU and Adreno artifacts, the OpenCL source on the target driver and the native HTP binary against the matching QAIRT SDK. Exercise the [raw projection fixtures](adreno/kernel.md) and ARM scalar comparisons.
2. Compare identical prompts and model digests. Require identical generated text and token counts, matching prefill and decode logits hashes, positive decode accelerator_calls, zero accelerator_failures and a still-attached backend. Inspect q4k_gpu_calls and q6k_gpu_calls on LFM. Validate forced low-budget and pressure fallback separately.
3. For accurate latency repeat cold and warm runs without profiling. Include GPU initialization and first-use parity in cold time. Track RAM, battery temperature and sustained decode separately. No automatic promotion based on device name.
4. For HTP, verify raw tensors against the exact converted graph's reference. Measure quality separately from graph latency. Auto can compare only an explicitly configured compatible context. No model conversion is performed.
