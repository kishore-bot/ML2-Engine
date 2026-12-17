# ML2 Engine

ML2 loads verified GGUF models and runs completion and chat on ARM64 CPUs. Use the [C API](include/ml2.h) or [Kotlin/JNI binding](docs/ANDROID_CONNECTOR.md) to configure context size, thread count, batch size and the output token limit.

[Android ARM64 master plan](MASTER_PLAN.md) covers the code review, Qualcomm phone evidence, verified loading, worker scheduling, and the Rust runtime, C ABI and C++ connector.

[Phases 58–69](PHASES.md) track implementation through final testing. [Phase 66](docs/PHASE_66.md) adds a CPU kernel simulator, an offline A8xx shader encoder and an optional Adreno access check. The custom path has no OpenCL or Vulkan dependency. The vector-add binary passed offline checks. GPU execution remains disabled. The existing `--adreno` build below uses the earlier OpenCL experiment. [Hexagon](docs/PHASE_67.md) stays experimental. [Auto selection](docs/PHASE_68.md) uses CPU and can reuse offline tuning results.

[Verified loading and execution profiles](docs/PHASES_58_59.md) describe session admission, first-request versus reused weights, the JSON trace and offline regression checks.

[Phase 60 numerical comparisons](docs/PHASE_60.md) cover the independent reference tokenizer, corrected Qwen stop markers, teacher-forced memo fixtures and remaining score differences.

[Phase 61 ARM kernels and scheduling](docs/PHASE_61.md) covers per-phase worker counts, placement, scheduling, instruction ceilings, emulated checks and the Android measurement harness.

The [decoder optimization review](docs/OPTIMIZATION_REVIEW.md) compares vocabulary storage, RMSNorm copies and optional combined Q/K/V scheduling against the Phase 68 build.

[Phase 63 sustained execution](docs/PHASE_63.md) adds a thermal watchdog and separate natural generation and forced capacity checks. Physical SM7635 qualification remains open.

[Phase 64 runtime and ABI](docs/PHASE_64.md) exposes model loading, settings, completion and chat through the C interface and a thin [Kotlin/JNI connector](docs/ANDROID_CONNECTOR.md).

[Phase 65 long context](docs/PHASE_65.md) records host memory and attention work through 7,168 positions. It compares FP16, tiled attention, compressed KV and exact prefix replay.

[Phases 53-57](docs/PHASES_53_57.md) cover ARM math profiling, paired attention and Q5_0 kernels, final-layer pruning and cache layout. Android builds and QEMU parity checks passed. See the [20-minute physical comparison with llama.cpp](docs/measurements/arm57/REPORT.md) including Qwen3-1.7B and the [next engineering priorities](docs/PLAN_AFTER_57.md).

The deployment target is Android ARM64 smartphones. Start with the [ARM phone guide](docs/ARM_PHONE.md) for current features, build commands, verification and hardware limits.

ML2 runs verified GGUF checkpoints with native Rust CPU kernels. The CPU build needs no llama.cpp, ggml, GPU driver or NPU SDK. Models are external.

See [Snapdragon native execution](native/README.md) for ARM64 dispatch, optional Qualcomm Adreno OpenCL projections and the separate Hexagon QNN HTP runner. See [runtime selection and numerical limits](docs/NATIVE_EXECUTION.md) for automatic routing, compressed KV and the optional lookup kernel. See [Nothing Phone (3a) Pro results](docs/SNAPDRAGON_NATIVE.md) for the measured CPU, Adreno and Hexagon paths and outstanding qualification work.

See [phases 33-42](docs/PHASES_33_42.md) for current Snapdragon defaults, reusable sessions and remaining qualification work.

See [phases 43-52](docs/PHASES_43_52.md) for token replay, the two-model x86 compatibility check, ARM kernel flags, bounded residency and physical qualification criteria.

## Android ARM64 build from WSL

~~~sh
bash scripts/android-arm64.sh
bash scripts/android-arm64.sh --adreno
bash scripts/verify-arm-phone.sh
~~~

The verification script packages Android executables in target/arm-phone. It runs ARM code under QEMU without connecting to a phone.

## Optional host diagnostics

Use Rust 1.100 or later. Set the variables to the original, unmodified GGUF files.

~~~sh
export ML2_SMOL=/path/to/SmolLM2-135M-Instruct-Q4_K_M.gguf
export ML2_LFM=/path/to/LFM2.5-1.2B-Instruct-Q4_K_M.gguf
cargo build --release --locked
target/release/ml2 "$ML2_SMOL" complete "The board voted to" 8 2 256
target/release/ml2 "$ML2_LFM" chat "What is the capital of France?" 12 4 512
target/release/ml2 "$ML2_LFM" complete @stdin 96 4 8192 < prompt.txt
~~~

The optional numbers set maximum generated tokens, worker count and total context. Defaults are 32 tokens, hardware-selected threads and 2,048 positions. Each call starts a fresh sequence. The CLI streams normal completions to stdout and sends metrics to stderr. To reuse loaded weights, hold a Rust Session across requests. See [integration tests](crates/ml2-runtime/tests/session.rs).

## Verify

~~~sh
cargo fmt --all --check
cargo clippy --release --locked --workspace --all-targets -- -D warnings
cargo test --release --locked --workspace
cargo test --release --locked -p ml2-runtime --test session -- --ignored --test-threads=1
~~~

For Android, install the aarch64-linux-android Rust target, set ANDROID_NDK to the Linux NDK r30 folder and run `bash scripts/android-arm64.sh`. The resulting Android API 30+ command line executable is under target/aarch64-linux-android/release. For the standalone connector, set `KOTLIN_HOME` and run `bash native/android/build.sh`. The build writes `ml2.jar` and `libml2_jni.so` to `target/connector/`.

[High-level design](docs/HLD.md) | [Implementation](docs/LLD.md) | [Evidence](docs/VERIFICATION.md) | [Roadmap](docs/ROADMAP.md)

## CPU optimization and benchmarking

Run the measured two-worker configuration with the following command on WSL.

~~~sh
ML2_SPLIT_DECODE=1 ML2_MULTI_TOKEN=1 target/release/ml2 "$ML2_LFM" complete "The board voted to" 8 2 256
~~~

See [performance results and reproduction](docs/PERFORMANCE.md) for the default, streaming mode, profiling, llama.cpp comparison and Android harness.

## Async token streaming

Enable the ml2-runtime feature `async-stream` to use the Tokio adapter. A dedicated OS thread keeps one loaded model. It accepts two queued requests and buffers up to eight events per response. Read the response until completion or drop it to cancel before awaiting another response on that engine. The default CLI remains synchronous.

See the [streaming integration test](crates/ml2-runtime/tests/streaming.rs) and [threading and kernel review](docs/THREADING.md).

~~~sh
cargo test --release --locked --workspace --all-features
cargo test --release --locked --all-features -p ml2-runtime --tests -- --ignored --test-threads=1
~~~

## Compiler and worker profiles

[Phases 01-06](docs/COMPILER_STUDY.md) include WSL performance results, reproduction instructions and limits. Standard release keeps worker spinning off. Set ML2_PROFILE=1 for per-phase dispatch, caller, join and logical weight-byte counts. ML2_SPIN is an opt-in bound of 0 to 4096 spin hints after each parallel job.

## Current release

[Phases 07-12 release results](docs/RELEASE_07_12.md) cover host benchmarks, compiler settings, CPU dispatch, the reference batch discrepancy, ARM emulation and the retired GPU experiment. The CPU CLI automatically selects split decode for multiple workers and multi-token processing on AVX2/FMA/F16C hosts. Worker spin, CPU repacking, individual Snapdragon pinning and Adreno remain opt-in.

[Phases 13-18 and numerical parity](docs/RELEASE_13_18.md) cover fused CPU work, session calibration, graph-scoped waits, compatible SmolLM2 arithmetic and the former cooperative GPU route. ML2_GGML_REPACK=1 selects tested x86 reference arithmetic. ML2_TUNE=1 runs calibration before generation. ML2_GRAPH_SPIN=4096 enables bounded graph waits. All three are optional.

See [independent measurements for phases 19-26](docs/PHASE_19_26_ABLATION.md) for per-feature timings, Android controls and reproduction steps.

[ARM phases 19-26](docs/RELEASE_19_26.md) cover verified loading, reusable attention buffers, shared activation packing, parallel decode attention and the guarded Android benchmark matrix. ML2_ARM_TILES=1 opts into paired-row ARM kernels. Later phone trials cover a subset of these options. See the [mobile plan](docs/ARM_MOBILE_STUDY.md).
