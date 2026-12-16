# ML2 implementation phases 58–69

**Target** — Android ARM64 on Qualcomm Snapdragon, starting with SM7635 and Adreno 810. The [master plan](MASTER_PLAN.md) contains the code review and evidence. These phases continue [phases 53–57](docs/PHASES_53_57.md) and retain the numbering of the [earlier roadmap](docs/PLAN_AFTER_57.md).

**Phases 58 and 59 are implemented.** [Host checks and Android instructions](docs/PHASES_58_59.md) cover the loader and profiler. The Android ARM64 release builds. Physical SM7635 qualification and latency measurements remain open.

[Phase 60](docs/PHASE_60.md) has a reproducible host comparison. Numerical promotion remains blocked. [Phase 61](docs/PHASE_61.md) has working scheduling controls and host and emulated ARM checks. The phone sweep remains open. [Phase 62](docs/PHASE_62.md) has a shared corpus and provisional host results for all three checkpoints. Phases 63–69 are planned. Keep Rust CPU execution available throughout. GPU and NPU research may finish with a documented unsupported result for a device. Neither blocks the CPU test run. **Phase 69 is the final testing phase.**

## Phase 58 — Verified model loading

- [x] Record the previous Qwen request reads and output hashes before changing admission. Use the same verified checkpoint and prompt for each comparison.
- [x] Replace the fixed 1 GiB retention cap with bounded admission for known file sizes. Include verification scratch, tokenizer, KV, workspace and memory reserve. Check optional device buffers at request admission.
- [x] Read into the final allocation when admitted. Preserve whole-file and page verification, cancellation, trim, bounded streaming and explicit rejection on insufficient memory.

**Exit when** admitted Qwen sessions avoid the extra 1,107,409,472-byte request read and retain the original token IDs and score hashes.

## Phase 59 — Startup and execution profiling

- [x] Add versioned machine-readable metrics for file I/O, hashing, parsing, tokenization, prefill, first visible output, decode, memory, worker activity and actual kernel dispatch.
- [x] Extend the Android harness to recognize verified Qwen inputs and distinguish resident, reload and streaming cases. Compare fresh processes, reused sessions and requests after trim.

**Exit when** one trace explains where a request spent time and identifies its actual CPU or accelerator path, including fallback reasons.

## Phase 60 — Numerical correctness

- [x] Replay the library memo on Qwen3 1.7B, LFM2.5 1.2B and SmolLM2 135M. Match prompt IDs, templates, BOS, stop rules and teacher tokens against the reference.
- [x] Locate the first differing score and prediction on the host. Compare corresponding activation rows, record margins and add a regression for the confirmed Qwen stop-rule defect.
- [ ] Explain the remaining tensor and score differences. Repeat on Android ARM64 before approving the affected numerical paths.

**Exit when** each model has a reproducible comparison and unexplained numerical changes block promotion of the affected path.

## Phase 61 — ARM kernels and worker scheduling

- [x] Separate Q4_K and Q6_K dispatch, Q5_0 pairs and the Q8_0 head. Check NEON, DOTPROD, I8MM and unsupported-instruction fallback under AArch64 emulation.
- [x] Add independent prefill and decode controls, OS placement, fast-cluster affinity, individual pinning, static partitions and dynamic claims. Exercise 1, 2, 3, 4, 6 and 8 threads on the host.
- [x] Measure worker creation, wakeups, work distribution and joins. Vary the active worker count inside a persistent pool.
- [ ] Run the guarded sweep on SM7635 for each checkpoint and workload. Retest selected width pairs and verify score parity, real instruction dispatch and sustained performance before promoting device settings.

**Exit when** each model has a reproducible fixed CPU baseline by workload, with a safe fallback for unknown topology or unsupported instructions.

## Phase 62 — Document quality

- [x] Prepare at least 50 held-out English documents covering dates, revisions, negation, quantities, late facts and distractors. Keep these separate from tuning inputs.
- [x] Record raw generation, checked edits and extractive fallback separately. Track factual errors, omissions, evidence locations and time to usable text.

[51 documents and 116 required facts](docs/PHASE_62.md) cover all three checkpoints at two output budgets. The semantic labels are model-assisted. Independent human review and phone measurements remain open.

**Exit when** every candidate can be evaluated with the same corpus and scoring rules.

## Phase 63 — Sustained execution and thermal control

- [ ] Record battery temperature, Android thermal status, effective thread count, frequency where available, memory and decode rate throughout a request.
- [ ] Implement continuous qualification guards for battery ≥42 °C, severe Android thermal status or missing required telemetry. Keep forced-length capacity runs separate from natural generation.

**Exit when** the harness records every throttle, recovery, early stop and abort with its cause.

## Phase 64 — Modular runtime and Android MVVM

- [ ] Keep model ownership, policy, session state and CPU execution in Rust. Expose a versioned C ABI for open, submit, poll, cancel, trim and close.
- [ ] Use C23 for low-level interfaces and C++26 for native resource ownership where supported by the pinned NDK. Keep draft C2y features experimental.
- [ ] Connect Android View → ViewModel → repository → JNI → session. Bound request and token queues, preserve split UTF-8 characters and cancel abandoned requests.

**Exit when** the app and CLI use the same session policy and expose consistent results, timing, cancellation and failure reasons.

## Phase 65 — Long context and memory

- [ ] Profile attention, KV page visits, memory copies and scratch reuse at 512, 2,048 and 7,168 input positions. Include LFM convolution state.
- [ ] Keep FP16 KV as the reference. Evaluate KV4, KV2, tiled attention and exact prefix reuse independently. Invalidate cached state on identity or precision changes.

**Exit when** the engine accounts for peak memory per workload and exposes a bounded fallback under pressure.

## Phase 66 — Custom Adreno compute runtime

Build a CUDA-like programming model for ML2's own kernels. The new path excludes OpenCL, Vulkan, CUDA libraries and third-party GPU inference frameworks. CUDA source and binary compatibility are outside the goal. The phone's kernel driver and firmware remain prerequisites.

| Step | Work | Evidence required to advance |
|---|---|---|
| 66.1 Device access | Identify the kernel interface and GPU revision exposed to a normal app on the target build. Establish whether the app can create a context, allocate and map memory, submit work and wait for completion. | Document permitted operations and the exact interface version. A shell-only result cannot qualify the app. Stop device work if access or required documentation is unavailable. |
| 66.2 Runtime API | Implement device discovery, typed buffers, kernel arguments, launch dimensions, streams, events and error reporting. Use Rust for ownership and a narrow C ABI for the device interface. | A CPU simulator exercises bounds, dependencies, cancellation and resource lifetimes. Simulation results stay labeled as CPU. |
| 66.3 Compiler | Define a small typed kernel representation with indexing, bounded loads and stores, integer arithmetic and simple control flow. Build an interpreter, validator, instruction selector, register allocator and code emitter for the verified GPU revision. | The compiler emits a vector-add kernel and rejects unsupported instructions, layouts and targets. |
| 66.4 First device execution | Launch vector addition from the Android app. Wait on an event and compare readback against the interpreter for aligned and partial workgroups. | Correct repeated results, unchanged guard regions and confirmed GPU execution with CPU fallback disabled for this probe. |
| 66.5 Inference kernels | Add reductions, Q4_K, Q6_K and Q5_0 projections, RMSNorm, RoPE, attention and FFN in that order. Keep reusable weights and intermediates resident within the memory budget. | Compare each operation against CPU, then measure consecutive layers including transfers, synchronization and setup. |

**Exit when** the device has a documented support status. If access, correctness or performance fails, keep GPU routing disabled and report the reason. The existing OpenCL experiment stays separate from the new build. See [Android's application sandbox](https://source.android.com/docs/security/app-sandbox) for why app access must be established on the target device.

## Phase 67 — Hexagon research

- [ ] Keep the existing QNN runner isolated from the custom GPU runtime. Match source weights and calibration data, then compare logits, masks, positions, clipping and KV updates.
- [ ] Exercise AR128 prefill, partial tails and the AR1 transition at 127, 128 and 129 tokens. Measure setup and full generation time.

**Exit when** the graph is qualified for a specific model and device or explicitly excluded from automatic routing.

## Phase 68 — Backend selection

- [ ] Select only qualified routes. Include setup, memory pressure, data movement, synchronization and heat in the decision. Keep calibration off the interactive startup path.
- [ ] Cache results by model digest, hardware revision, driver, runtime, precision and workload shape. Invalidate stale profiles and retain the tuned CPU baseline.
- [ ] Fall back before publishing output. If execution fails after partial delivery, resume from verified state or return an interruption without duplicating text.

**Exit when** the runtime explains every backend choice and can disable each experimental path independently.

## Phase 69 — Testing

Run the final suite against a fixed build. Archive raw trials, binary and checkpoint hashes, device details, configuration, failures and rejected runs.

| Test | Pass criteria |
|---|---|
| Regression and correctness | Rust, Python and native fixtures pass. All three verified models preserve expected IDs and score hashes for exact-mode changes. Every intentional precision difference is documented and evaluated separately. |
| Loading and memory | Compare fresh, reused, trimmed and low-memory sessions. Admitted Qwen has zero extra request reload bytes and lower paired open-plus-first latency. Corrupt files fail verification. Pressure triggers bounded streaming or a clear rejection. |
| CPU and scheduling | Rotate matched trials across short prompts, memos and 32, 128, 189, 512, 2,048 and 7,168 tokens. Report median, p95, spread, sample counts, actual worker placement and peak memory. Compare adaptive routing with tuned fixed CPU. |
| Custom GPU and NPU | Require direct execution evidence, repeated numerical agreement within the declared precision mode, and end-to-end improvement before enabling a route. Mark unavailable devices and failed probes explicitly. Verify CPU fallback independently. |
| Android lifecycle | Exercise queue saturation, cancellation, slow consumers, rotation, backgrounding, memory trim, restart and retry. Require no duplicate text, stale output or retained abandoned requests. |
| Document quality | Review at least 50 held-out documents per candidate. Report unsupported claims, omissions and delivery latency separately for generated, edited and extracted output. |
| Endurance | Require 7,168 input positions including formatting, 1,024 natural output tokens and ≥4 post-first tokens/s in every qualifying run. Accumulate 30 decode minutes per policy within the Phase 63 limits. Report early stops separately. Forced output cannot qualify. |

Publish a pass, fail or unsupported result for every model and device route. Start with SM7635. Require independent confirmation on another 7-series and an 8-series device before adopting broader Snapdragon defaults.
