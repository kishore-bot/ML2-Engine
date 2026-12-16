# ML2 master plan for Android ARM64

**16 December 2026 · Review baseline `165de97` · First target SM7635, Nothing Phone (3a) Pro**

**Implementation update** — [Phases 58 and 59](docs/PHASES_58_59.md) now implement verified retention and request profiling. The findings below describe the review baseline. Android ARM64 builds successfully. Device measurements still refer to the earlier binary.

[Phase 60 host replay](docs/PHASE_60.md) found and corrected missing Qwen end markers. Score differences persist on all three models. Keep the numerical gate closed while the cause and the earlier Android divergences remain unresolved.

[Phase 61](docs/PHASE_61.md) now reuses workers across width changes within the pool capacity. The pool rebuild finding below describes the original code. Host and emulated ARM parity checks passed on short inputs. Physical placement and sustained timing are pending.

[Phase 62](docs/PHASE_62.md) compares raw and delivered summaries on 51 frozen English documents. The checker can discard required facts and the extractor can combine conflicting instructions. Keep model selection open pending independent review and Android measurements.

**Start with verified loading.** Let an admitted Qwen checkpoint stay in its final buffer during verification. Keep the loaded session alive. In a host comparison using the existing decoder, this removed **1,107,409,472 request bytes** and preserved all 12 generated IDs and both score hashes. The phone latency gain remains unmeasured.

The next performance target is **Qwen prompt processing**. At 189 input tokens the phone took 7.83 seconds to open and produce the first token, versus 5.06 seconds for the reference. Decode was already close. Start a separate numerical investigation on all three models before changing arithmetic. Keep the independent CPU engine usable throughout.

## Scope and priorities

Ship only `arm64-v8a` on Android, initially API 30+ on Qualcomm. Keep host and emulated builds for tests. Use llama.cpp as an external control. The product goal from the existing plans is 7,168 input positions including formatting, 1,024 naturally generated tokens in an 8,192-position context and at least 4 post-first tokens/s under the thermal limits. Startup and first visible output need their own release budgets.

| Order | Work | Decision to make | Repository phases / attached PLAN phases |
|---|---|---|---|
| [A](#a-verified-loading-measurement-and-correctness) | Instrument, replay and fix verified loading | Can a new session avoid a second file read without increasing memory failures? | 58–60 / 58, 59, 62 |
| [B](#b-faster-execution-on-qualcomm-cpus) | Profile projections and workers separately | Which kernels, prefill widths and decode widths earn a default on each model? | 61 / 60–61 |
| [C](#c-modular-engine-and-android-application) | Integrate the Android session, validate quality and long context | Can a user finish real work within the memory and thermal limits? | 62–65 / 59, 62–63 and app testing |
| [D](#d-hardware-acceleration-and-routing) | Qualify Adreno, Hexagon and adaptive selection | Does a correct accelerated route beat tuned CPU including setup and transfers? | 66–68 / 64–65 |

The letters reconcile [the existing roadmap](docs/PLAN_AFTER_57.md) with the supplied `Downloads/PLAN.md`. Keep [the original phone report](docs/measurements/arm57/REPORT.md), scripts and raw runs as the historical baseline. Evaluate all three models. The external ARM study favored LFM for documents and the later roadmap proposed Qwen. Select using held-out results. Follow [PHASES.md](PHASES.md) for the current execution order and final testing in phase 69.

## Evidence and failure analysis

### What the phone actually measured

I recomputed [the raw trials](docs/measurements/arm57/run/trials.jsonl) with [the report script](scripts/arm57-report.py) in preview mode. There were 217 successful requests, one deadline interruption and 72 complete three-way groups. Each launch used a fresh process, four requested threads, batch cap 32, context 1,024 and greedy completion. Filesystem cache state was uncontrolled. Battery peaked at 36 °C during the 20-minute mixed workload.

Each cell gives optimized ML2 / the local llama.cpp I8MM runner. These are medians of nine full-budget pairs per row with matching visible output. Request time to first token (TTFT) starts after open. Open plus first is calculated per trial.

| Model and input length | Open + first, ms | Request TTFT, ms | Decode, tokens/s |
|---|---:|---:|---:|
| Qwen3 1.7B, 4 | 2,521 / 1,886 | 1,425 / 329 | 11.25 / 7.65 |
| Qwen3 1.7B, 189 | 7,831 / 5,062 | 6,764 / 3,572 | 10.55 / 10.71 |
| LFM2.5 1.2B, 5 | 990 / 1,103 | 122 / 126 | 18.55 / 15.48 |
| SmolLM2 135M, 4 | 205 / 219 | 24 / 59 | 61.39 / 18.97 |
| SmolLM2 135M, 189 | 993 / 1,113 | 834 / 916 | 49.88 / 33.12 |

* The four ML2 switches together preserved text and prefill/decode score hashes in 72/72 pairs. SmolLM2 at 189 tokens improved from 1,592 to 834 ms request TTFT. Qwen moved from 6,844 to 6,764 ms. Individual contributions are unknown. [Controls and protocol](docs/measurements/arm57/METHOD.md)
* The reference and ML2 agreed on visible output in 45/72 groups. The 27 differences were nine repeats of **one library memo per model**. Neither a quality percentage nor a diagnosis follows from those repeats. The reference's Qwen short TTFT changed from 10.77–12.09 s to 0.175–0.329 s within the run. Retain both populations and collect traces. [Time series](docs/measurements/arm57/run/WINDOWS.md)
* [The earlier 8K trial](docs/SNAPDRAGON_NATIVE.md) took 183.84 s to first token, including 136.37 s of prefill attention, on a forced-length SmolLM2 run. The separate natural run stopped after seven tokens. Long-input latency and natural output length are open problems even if decode clears 4 tokens/s.

### What to keep from the older engine

Paths below are relative to `Documents/Projects/Ml Engine` at `d078868`. The old results span several revisions and independent and llama.cpp paths. They explain design risks. They cannot establish current ML2 performance.

| Finding in the old source | Consequence for ML2 |
|---|---|
| The CLI used `ScheduledEngine` in `src/main.rs:425`. Android opened other engine paths in `src/ffi/mod.rs:145–201`. The scheduled worker buffered results with an uncancelled flag in `src/runtime/scheduler/worker.rs:80–139`. Kotlin queued work on a single-thread executor in `android/kotlin/MlEngine.kt:210–258`. | Route CLI and app through the same session policy. Retain single-owner native state. Bound queues, propagate cancellation and time the first delivered bytes. |
| The runtime checked a descriptor and llama.cpp later opened a path. Weight copies and workspace were checked in stages in `src/runtime/engine.rs:100–195` and `src/backends/llama_cpp.rs:239`. | Bind verification and reads to the same open file. Account for transient peak memory before allocation. Preserve per-attention-layer KV sizing for hybrid models from `src/backends/kv_size.rs:1–47`. |
| Fily changed the pool and invalidated prefix state on configuration changes in `crates/ml-fily/src/profiles/mod.rs:388–396`. The llama.cpp backend tied prompt and generation thread counts together in `src/backends/llama_cpp.rs:417–446`. | Measure prefill and decode independently. Retain workers across width changes when the measurements justify it. Preserve valid state across scheduling-only changes. |
| Calibration opened multiple placements and left no active worker. Switching could reopen the model. Execution failures could escape without recovery in `src/runtime/scheduler/mod.rs:244–324,393–465`. | Calibrate off the first interactive request, count setup costs and keep the winning session. An error after partial delivery must never duplicate the response. |
| Vulkan full-layer logits failed and FFN output diverged in `src/backends/llama_cpp.rs:205–234`. A narrow output-head trial improved latency, but another graph drifted on reuse in `docs/measurements/sm7635-phase15c.json:31–50,116`. | Preserve the narrow fixtures, scalar oracles, allowed-CPU checks and repeated-run tests. Require each graph to qualify independently. |

### What the old phone logs say about threads

I read the final timing lines of runs 01–04 in `Documents/ml-baselines/results-pool-{smol,lfm25}-r1/*.err` and checked the corresponding `runs.txt` output hashes. Each cell is **prefill / decode tokens per second**, one ordered observation, 507 prompt tokens, batch 32 and 16 outputs. Smol used document 21 and a 128 MiB weight budget. LFM used document 20 and 900 MiB.

| Old engine | Original | Pool, 4 | Pinned pool | Pool, 8 |
|---|---:|---:|---:|---:|
| SmolLM2 | 16.05 / 15.26 | 79.61 / 20.42 | 53.90 / 12.92 | 42.22 / 20.07 |
| LFM2.5 | 21.88 / 5.67 | 21.41 / 5.72 | 19.63 / 5.69 | 27.72 / 5.71 |

The four outputs matched within each workload. Pinning was slower in both samples. Eight workers helped LFM prefill and hurt Smol prefill. LFM ended after run 04 per `INCOMPLETE.txt`. Treat these as leads for a controlled sweep. The cost of contention is still unknown.

In `phone-20261215` at `ce2c51d`, all six `sum-*.err` files end at memory admission requiring **3,213,923,136 bytes**. Counting those as thermal or kernel failures would give the wrong diagnosis. The separate `lfm-{baseline,dotprod,i8mm}-1.err` third trials for 428 input tokens recorded 11,765 / 3,571 / 3,185 ms prefill with four threads. Run order, warmup, clocks and different build flags confound attribution. The separate `Projects/ML2-ARM-Study-20261216/ARM_MOBILE_STUDY.md` and `evidence/` contain WSL diagnostics. Its converted Smol Q4_K_M digest starts `5cab4fa5`, distinct from the deployed `2e8040ce`.

## A. Verified loading, measurement and correctness

### Trace the current path

1. [CLI](apps/cli/src/main.rs#L60) selects settings and calls [candidate admission](crates/ml2-runtime/src/planning.rs#L94). [Session](crates/ml2-runtime/src/lib.rs#L137) checks the governor, selects CPU settings and opens the model.
2. [Session loading](crates/ml2-decoder/src/profiles/request.rs#L113) caps initial retention at 1 GiB. [Model loading](crates/ml2-decoder/src/profiles/mod.rs#L151) opens one file, reserves a buffer, [hashes the file and its pages](crates/ml2-decoder/src/profiles/verify.rs#L30), validates the digest, then parses the [GGUF index](crates/ml2-tensor/src/gguf.rs#L68), [tokenizer](crates/ml2-decoder/src/tokenizer.rs) and [layer plan](crates/ml2-decoder/src/profiles/plan.rs). Unretained models keep up to 16 MiB for parsing.
3. [Generation](crates/ml2-runtime/src/lib.rs#L304) formats IDs, budgets reachable positions, admits a batch and opens private KV, convolution and scratch state. [Request admission](crates/ml2-decoder/src/profiles/request.rs#L277) can [reload the entire file](crates/ml2-decoder/src/profiles/stream.rs#L154) before the first projection. Streaming uses a dedicated reader and two tiles.
4. Intermediate batches append state. The final prompt batch and each subsequent step evaluate the [transformer or hybrid blocks](crates/ml2-decoder/src/profiles/mod.rs#L467), tied output head and greedy selection. Stop IDs are filtered before byte delivery. [Framed calls](apps/cli/src/frames.rs#L28) reuse CPU weights but buffer the complete result. [Async streaming](crates/ml2-runtime/src/streaming.rs) uses one owning thread, two pending jobs and eight output events per response.

### A1. Make the baseline measurable

* Extend [the phone harness](scripts/arm57-phone.py#L64) with versioned JSON metrics. Its regex extracts `final_threads` from the last governor budget. Worker spawn can fail silently. Record requested, allowed, created, active and pinned counts, actual batch history and policy transitions. Reuse [phase counters](crates/ml2-decoder/src/profiles/phases.rs#L23) and the stricter [Android parser](scripts/android-bench.py#L89). A final count of four cannot certify four participating threads throughout.
* [The qualification script](scripts/qualify-arm.py#L23) recognizes only Smol and LFM, enforces zero request reads and ties three ARM controls together. Derive Qwen's prefix behavior from verified IDs, add its exact digest and separate resident, reload and streaming test modes. Keep the zero-read rule for resident qualification. Add negative tests for the wrong hash, wrong token count, silent fallback and missing telemetry.
* Measure first import, fresh process with uncontrolled page cache, new session in a live process, reused session, and first request after trim. Use the same lifetimes for the reference. Log file open, read, whole-file and page hashing, parse, pool setup, retention, tokenization, queue, prefill, first prediction, first visible bytes, checked-summary delivery and decode separately. Preserve wall time where stages overlap.
* Report logical weight bytes, application reads, faults, storage counters where available, peak RSS/PSS, CPU frequency and placement, thermal status, battery and energy where measurable. Mark unavailable counters explicitly. Keep profiling-off timing controls. Record model, binary, NDK, flags, device build and driver identities with each run.

### A2. Remove the second read

Qwen exceeds the cap by **33,667,648 bytes**. All 55 successful ML2 Qwen launches charged a full file during the request. All 54 Smol and 36 LFM launches charged zero. This measures application reads. Page cache may satisfy them.

I tested the staged files against [the recorded digests](docs/measurements/arm57/run/meta.json) on WSL x86-64. With four threads, a 1 MiB tile, 512 MiB reserve, split decode and multi-token enabled, the prompt `The board voted to` produced four Qwen input IDs and 12 greedy outputs.

| Qwen path | Weight bytes read during request | Observation |
|---|---:|---|
| Current fresh session | 1,107,409,472 | No resident copy at open |
| Second request in the same session | 0 | Same generated IDs |
| Existing `Model::open_with_cpu` with exact file budget | 0 | Resident at open, identical IDs and prefill/decode score hashes to the fresh session |
| Explicit two-tile streaming | 13,212,062,320 | Same IDs and scores, repeated logical reads across steps |

For reproduction use `Model::open_for_session` with stream false/true for the controls. For the candidate use the same CPU settings and a verified-size budget of 1,107,409,472. Enable timing, call `open_request(16, 4, 4, 512 << 20)`, evaluate the prompt once and feed back each greedy ID for another 11 steps. Snapshot `take_profile()` after the first prediction and at the end. Expected hashes for this fixture are `8906399742276585390` and `11565784526577512226`. The low-level budget API alone keeps streaming when below file size. The session API explicitly retries retention. This distinction matters for a valid control.

**Implementation**

1. Create a bounded checkpoint descriptor keyed by digest with exact size and conservative peak requirements. Use size only to select a provisional allocation ceiling before verification. Reject unknown identities, truncation and inconsistent metadata. Keep one descriptor and the existing page digests.
2. Admit only when incremental allocations fit the lower of usable system headroom and the app budget. Include weights, verification scratch and page table, tokenizer and plan, live KV and convolution state, tiles, head and other workspace, workers, panels, GPU buffers and reserve. Count existing allocations once. Preserve the current 768 MiB weight headroom floor and configurable reserve. Recheck actual shapes at request admission.
3. Reuse the direct verified buffer. Keep bounded fallback on reservation failure or missing memory data. Under pressure reclaim optional copies, shrink batch, stream or reject safely. Add cooperative cancellation during open and reload. Current request checks cannot interrupt a blocking whole-file read. Test cancellation, changed pages, trim, reopen and failure recovery.
4. Fix the optional candidate loop in [planning.rs](crates/ml2-runtime/src/planning.rs#L109). A nonresident primary can be fully verified, dropped and opened again when alternatives fail. Avoid speculative full scans using preflight estimates, retain one safely reusable primary or defer it, and preserve caller-approved model identity.

**Pass when** a sufficiently provisioned phone shows one verified pass, zero request reload bytes, unchanged IDs and scores, lower paired open-plus-first latency and no peak-budget violation. Exercise just-below and just-above admission thresholds. A forced low-memory case must stream within the budget or return an explicit reason. Measure the slow fallback separately.

### A3. Locate numerical divergence before changing math

Use [teacher replay](crates/ml2-runtime/src/trace.rs), [the reference helper](scripts/llama-replay.cpp), [memo comparison](scripts/memo-parity.py) and [layer audit](crates/ml2-decoder/src/profiles/audit.rs). Freeze exact prompt bytes, template, BOS, stop IDs, tokenizer fallback, positions and teacher IDs. Compare batch 1/32 and one/four threads on ARM. Run completion and chat as separate fixtures.

Find the first differing input ID, score and greedy choice. Save the top two scores and margin, then bisect layer outputs through activation packing, dequantization and bias, RMSNorm, RoPE, KV writes, attention reduction, LFM convolution, FFN and head. Distinguish an arithmetic defect from a near tie. Require regression fixtures for confirmed defects and exact within-mode IDs and score hashes for scheduling or loading changes. Document precision changes and validate them separately on unseen text.

## B. Faster execution on Qualcomm CPUs

### B1. Target the operations each model actually runs

I indexed all three staged GGUFs using ML2's parser. Counts include quantized embeddings. The head reuses [the embedding tensor](crates/ml2-decoder/src/profiles/mod.rs#L623). Its size below is rows × row stride, excluding metadata. Measure its time separately, since prefill projects only the final prediction and generation projects every step.

| Verified GGUF | Q4_K | Q6_K | Q5_0 | Q8_0 | Tied head | First experiment |
|---|---:|---:|---:|---:|---|---|
| Qwen3 1.7B | 168 | 29 | 0 | 0 | Q6_K, 255.3 MB | Q4_K batched projections, Q6_K output head during decode |
| LFM2.5 1.2B | 82 | 11 | 0 | 0 | Q6_K, 110.1 MB | Q4_K and Q6_K, then hybrid convolution |
| SmolLM2 135M | 16 | 14 | 166 | 15 | Q8_0, 30.1 MB | Isolate Q5_0 pairing, then Q8_0 head |

Q5_0 work has zero direct coverage on Qwen and LFM. In the 189-token Qwen candidate, projections accounted for 257.99 billion of 259.98 billion counted prefill multiply-accumulates. [Math counters](crates/ml2-decoder/src/profiles/math.rs) describe logical work. Confirm elapsed time, memory traffic and waits before allocating kernel effort.

1. Log actual calls, rows, tokens, shapes, bytes, duration and fallback reasons by format, operation and instruction path. Use per-worker counters and aggregate at phase boundaries. Separate [USDOT/SDOT row dispatch](crates/ml2-tensor/src/quant/arm.rs#L225) from [SMMLA tiles](crates/ml2-tensor/src/quant/arm/tile.rs#L22). Inspect release disassembly for scalar tails, spills, conversions and redundant packing.
2. Start from the exact arm57 environment. Toggle attention pairing, Q5 pairing, last-layer pruning and layout independently. Next test `ML2_ARM_GEMM`, `ML2_ARM_DECODE`, `ML2_ARM_Q6X4` and applicable Q5 controls. Arm57 did not explicitly enable those first three. Fix cache sizing during these tests. [Several switches](crates/ml2-tensor/src/quant.rs#L30) are cached on first use, so restart the process for each configuration.
3. Benchmark eligible scalar, NEON, DOTPROD and I8MM paths against identical packed inputs, including odd rows, partial batches and awkward widths. Keep baseline code executable on every supported CPU. Guard specialized functions with runtime detection, using [Android hardware capabilities](https://developer.android.com/ndk/guides/cpu-features) for native code. Compare packed panels, QKV activation reuse and final-head work with conversion time and extra memory included.
4. Compare Rust release, thin/fat LTO and device-trained PGO only after selecting shapes. Keep training prompts separate from evaluation. Introduce a native CPU implementation only for a measured bottleneck that survives these tests.

### B2. Determine where worker time goes

The [pool](crates/ml2-decoder/src/profiles/pool.rs#L346) creates up to N−1 workers. The caller computes and remains under Android scheduling. Workers claim chunks dynamically. A job wakes parked workers when present. [Join time](crates/ml2-decoder/src/profiles/pool.rs#L514) includes useful peer work. The current evidence cannot assign a percentage to synchronization.

**Confirmed churn.** [Budget changes](crates/ml2-runtime/src/lib.rs#L364) call [set_threads](crates/ml2-decoder/src/profiles/request.rs#L417). A width or pin-policy change [replaces the pool](crates/ml2-decoder/src/profiles/mod.rs#L401), starting new workers while the old pool still exists. Stable settings already reuse it. Measure rebuilds, transient thread count, lost affinity, hint renewal and latency under alternating pressure.

| Experiment | Controls and observations | Decision |
|---|---|---|
| Width by phase | Screen 1/2/3/4/6 and 8 where allowed. Test prompt batches 1/8/32/64/128 within limits. Hold kernels constant. Measure worker CPU time, idle time, chunks completed, last finisher and waits. | Choose prefill and decode widths separately. Retest the best pairs together including transition costs. |
| Placement | Compare OS placement, eligible fast cluster and per-worker placement. Record caller and worker CPU IDs, effective masks, migrations, clocks, cpuset changes and pin errors. | Keep OS fallback on missing or changing topology. The [clock heuristic](crates/ml2-hardware/src/topology.rs#L44) cannot establish actual capacity. Never hardcode core numbers. |
| Scheduling | Compare current claims with fixed partitions for uniform rows, claims of 1/2/4 for uneven tasks, and serial thresholds for tiny jobs. Start with zero spin. Test bounded spin and Android hints individually. | Promote only repeatable end-to-end improvements under sustained heat and power constraints. |
| Adaptive width | If rebuild cost matters, prototype a fixed maximum pool with a generation number and active subset per job. Park surplus workers. Refresh hint TIDs and affinity at safe boundaries. | Require no stale job access, missed wakeups or writes after return. Test partial spawn, errors, worker panic, rapid width changes, cancellation and shutdown against the existing [retirement protocol](crates/ml2-decoder/src/profiles/pool.rs#L195). |

Keep one owner per live session. Use Tokio for admission and output. Keep compute in the dedicated pool. Avoid nested OpenMP, library or app pools. The [current tuner](crates/ml2-runtime/src/tuning.rs#L20) varies split and multi-token settings. Thread width, placement and device routing still need independent qualification.

## C. Modular engine and Android application

### C1. Language choices verified against the installed NDK

Use Rust for model ownership, verification, tokenizer, execution plan, CPU reference, KV, worker lifetime, policy and metrics. A C ABI gives the app a stable interface. C++ supports vendor APIs and any individually proven faster kernel. A language rewrite has no measured justification.

I compiled and linked minimal **AArch64 Android API 30** programs with NDK r30 `30.0.16248370`, Clang 21.0.0. C++ probes included `std::span`. These are compiler and linker checks only.

| Mode | Local result | Proposed use |
|---|---|---|
| `-std=c++26` | Linked, `__cplusplus=202400L` | New C++ modules may use individually tested features. Keep compile probes for the exact headers and library symbols. |
| `-std=c++23` | Linked, `202302L` | Retain the [existing Hexagon build](native/hexagon/build-android.sh#L9) until its SDK and device tests also pass in C++26 mode. |
| `-std=c23` | Linked, `__STDC_VERSION__=202311L` | C implementation baseline for ABI adapters, capability probes and optional ARM intrinsics. |
| `-std=c2y` | Linked, `202400L` | Experimental build lane for the next C revision. Gate each feature and keep it out of the public header. |

For the requested 2026 C toolchain, [WG14 identifies C23 as the published standard](https://www.open-std.org/jtc1/sc22/wg14/) and [Clang describes C2y support as partial](https://clang.llvm.org/c_status.html). Check [C++26 language features](https://clang.llvm.org/cxx_status.html) separately from [Android libc++ availability and packaging](https://developer.android.com/ndk/guides/cpp-support). Pin compiler versions, use one consistent C++ runtime, and run compile, link and on-device tests before enabling any new dependency.

### C2. Proposed module boundaries

| Component | Responsibility and contract |
|---|---|
| Android View and ViewModel | Follow [Android's architecture guidance](https://developer.android.com/topic/architecture/recommendations). The View observes immutable UI state. `InferenceViewModel` accepts load, generate, cancel and retry actions. Track request IDs, loading progress, text, finish reason and errors. Reattach after rotation and discard stale events. |
| Repository and JNI | A proposed Kotlin `InferenceRepository` owns the long-lived engine handle, forwards lifecycle and memory trim events, and collects bounded events off the UI thread. Decode UTF-8 across token boundaries. A thin JNI adapter calls the public ABI. No Android dependencies inside kernels. |
| `crates/ml2-ffi` and `include/ml2.h` | Add a versioned C interface for open, submit, poll, cancel, trim and close. Use opaque handles, fixed-width status codes, explicit byte lengths, sized option structs and documented ownership. Contain Rust panics and C++ exceptions. Drain in-flight native work before freeing buffers. |
| Rust runtime and decoder | Keep the existing crate split. Move shared route eligibility and summary policy out of CLI-only code before app rollout. One session owns verified weights. Each request owns sequence state. Reuse cleared scratch under a bounded memory budget. |
| Optional C++26 backend modules | Use small interfaces for backend capabilities, preparation, execution and memory reporting. Give `QnnSession`, graph handles and buffers move-only RAII ownership. Compose by backend, keep dynamic dispatch at graph boundaries and use concrete kernels inside loops. Isolate the legacy Rust OpenCL experiment from the new GPU runtime. |
| Optional C23 kernels | Use checked pointer, length, stride and alignment contracts. No model ownership or extra pool. Expose batched functions through the C ABI, benchmark against identical Rust kernels including conversion overhead, and retain the scalar reference. |

The current engine exposes an Android CLI and Rust library. JNI, the UI and these new module names are proposals. Apply MVVM to app state and use object ownership for native resources. Keep the inner tensor loops free of UI state and per-element virtual calls.

### C3. Long context and application reliability

* Start with FP16 KV. Measure [existing exact query reuse](crates/ml2-decoder/src/profiles/attention.rs#L537) and [tiled attention](crates/ml2-decoder/src/profiles/attention/tile.rs) at 512, 2,048 and 7,168 positions. Track page visits, unpack time, cache misses where available and allocation peaks. Test 15/16/17-position boundaries, partial tails and LFM convolution state.
* Compare [KV4 and KV2](crates/ml2-decoder/src/profiles/kv.rs) separately against FP16 for memory, time, logit drift and document quality. Reuse exact prefixes only with the same digest, tokenizer, template, token IDs, positions, precision and compatible state. Isolate users and invalidate on trim or mismatch.
* Test queue saturation, stalled consumers, cancel during loading, prefill, decode and native work, backgrounding, rotation, trim, process death and immediate retry. A full channel can block [the owner](crates/ml2-runtime/src/streaming.rs#L100). Drop or close abandoned responses and measure time to stop and reclaim resources.
* Evaluate at least 50 distinct held-out English documents per candidate with dates, negation, quantities, revisions, late facts and distractors. Score unsupported claims, omissions and evidence spans manually. Report raw generation, [checked edits and extraction](apps/cli/src/summary.rs#L174) separately. Include oversized inputs, section splits and checked delivery latency.

## D. Hardware acceleration and routing

**Adreno history.** [Physical mixed execution](docs/SNAPDRAGON_NATIVE.md) delivered 3.80 versus 53.77 CPU tokens/s on Smol and 4.32 versus 15.87 on LFM. The recorded FP32 flags `0x16` fail the [legacy OpenCL resident FFN check](native/adreno/src/opencl.rs#L201). These measurements describe the previous backend. Keep its benchmark data for comparison.

**Custom GPU research.** [Phase 66](PHASES.md#phase-66--custom-adreno-compute-runtime) defines ML2’s own CUDA-like runtime, kernel compiler and device interface. Exclude OpenCL and Vulkan from the new path. First establish which operations a normal Android app can perform using the installed kernel driver and firmware. Require a verified vector-add dispatch and readback on the actual GPU before moving to quantized projections and resident transformer blocks. Measure transfer, synchronization, setup and thermal costs. If the required interface is unavailable or unqualified, keep CPU execution active and report the reason.

**Hexagon.** The [standalone QNN runner](native/hexagon/README.md) produced 0.79–0.97 tokens/s on the previous Smol W8A16 graph and matched none of three complete CPU continuations. Conversion and precision differ. Establish source weights, calibration data, tensor layout, scales, mask, positions and KV handoff before speed work. [AR128](native/hexagon/prefix128.hpp#L43) rejects clipping while [AR1](native/hexagon/decode.hpp#L236) can saturate and continue. Unify qualification policy, extend [tracing to the chunked branch](native/hexagon/ml2-htp.cpp#L78) and test 127/128/129-token boundaries and partial tails. Measure data movement per synchronous graph call.

**Routing.** Keep CPU as the default. The [previous auto trial](docs/SNAPDRAGON_NATIVE.md) took 22.81 s including ADB and calibration. Cache only qualified choices by checkpoint, device build, driver, runtime, precision, shape and memory class. Compare end-to-end setup, transfer, compute and waits against the strongest fixed CPU result. Use critical-path wall time for overlapping stages. Invalidate on updates, pressure or drift. Fall back before publishing text. After partial delivery, resume only from verified state or report interruption. Keep explicit backend requests truthful about failures.

## Qualification and rollout

1. **Screen cheaply.** Use 4–5, 32, model-specific memo, 128 and 189 input tokens before 512, 2,048 and 7,168. Run single-variable tests, then combine winners. Rotate order, use identical IDs, log early stops and retain rejections. Report paired median changes, dispersion, sample counts and p95 with adequate repeats. Nine pairs are weak tail evidence.
2. **Confirm on the phone.** Proposed promotion rule for speed changes is a repeatable improvement on the target workload in two independent sessions, with a paired 95% confidence interval excluding zero, no unexplained score drift, and no material tail, memory, energy or thermal regression. Establish app latency and memory budgets from the first instrumented runs. Roll back inconclusive defaults behind individual switches.
3. **Qualify endurance separately.** Compare fixed and adaptive policies at matched starting temperature, power state and workload. Require 30 cumulative decode minutes per policy, 7,168 input positions and 1,024 unforced outputs at ≥4 post-first tokens/s in every qualifying run. Report all early stops and first versus final five minutes. Keep forced capacity tests separate. Stop at battery ≥42 °C, severe Android thermal status or missing required telemetry. [The battery watchdog](scripts/qdc-bench.py#L16) and [runtime governor](crates/ml2-runtime/src/control.rs) observe different signals. Add continuous status checks to qualification and an app-level battery guard.
4. **Release per device.** Start on SM7635. Recheck on another 7-series and an 8-series device before broad defaults. Publish supported digests, effective kernels and known limits per build. Keep CPU fallback and per-feature rollback switches.

### Review verification

The review covered first-party source across the five Rust crates, CLI, native backends, benchmark tooling and tests, with focused review of older runtime paths and their measurement artifacts. External SDK internals, vendored libraries and generated builds were outside the source audit.

| Check on the review baseline | Result |
|---|---|
| WSL x86-64 Rust 1.100.1, offline release workspace, all features | 130 passed, 11 initially ignored |
| Explicit ignored runtime suite with verified Smol and LFM | 9 more passed. The Adreno device test and host microbenchmark were outside this run. |
| System Python 3.14, benchmark test discovery | 53 passed |
| Three local GGUFs and Qwen host comparison | Digests matched, tensor inventory checked, request bytes and predictions reproduced |
| Android language probes | Minimal C23, C2y, C++23 and C++26 programs linked. Matching QAIRT headers were unavailable for a full C++26 Hexagon build. |

No new phone run, energy measurement or production speedup is claimed. The next implementation should land the counters and Qwen regression fixture together, then change admission in a separate patch so the phone comparison can isolate its effect.
