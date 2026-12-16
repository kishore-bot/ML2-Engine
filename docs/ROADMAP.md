# Roadmap

## Active work

See the [20-minute phone comparison](measurements/arm57/REPORT.md) and [prioritized plan](PLAN_AFTER_57.md). The next CPU target is Qwen3-1.7B startup and prefill.

See the [phases 33-42 implementation and verification table](PHASES_33_42.md). The physical measurements below predate the new release. Device confirmation, long-duration testing, cross-layer GPU execution and replacement Hexagon graphs remain open.

## Native Snapdragon revision

See the [3a Pro optimization study](SNAPDRAGON_OPTIMIZATION.md) for ARM defaults, firmware observations and the next measurements.

- [x] [Native execution](NATIVE_EXECUTION.md) includes ARM64 kernels, the Adreno feed-forward chain, SmolLM2 HTP token loop and opt-in route calibration.
- [x] [Tiled attention and experimental KV compression](ATTENTION_KV.md), Q4_K bit lookup, [offline AWQ scaling](AWQ.md) and [QDC harness](QDC.md).
- [ ] Resolve lossy KV quality regressions and validate AWQ on real FP32 layers before integrating any new format into GGUF inference.
- [x] Run the [physical CPU, OpenCL and incremental Hexagon comparisons](SNAPDRAGON_NATIVE.md) and exercise automatic rejection of a divergent graph.
- [ ] Diagnose the first differing HTP prediction against the source graph and the LFM2.5 ARM output difference against llama.cpp.
- [ ] Extend Adreno residency from the feed-forward chain to attention, KV and consecutive blocks. Measure on the device.
- [ ] Complete the guarded 8K workload, thermal qualification and independent summary-quality evaluation.

## Earlier CPU milestones and pending validation

- [x] Independent CPU workspace, streaming integrity checks, quantized kernels, paged KV, chat and completion.
- [x] Cancellation, reusable sessions, memory budgets, thermal policy and CPU worker adjustments.
- [x] WSL host checks with two real checkpoints and Android ARM64 cross-compilation.
- [x] Pre-resolved tensor spans, fused residual updates, request scratch reuse, direct greedy prediction, cache eviction and phase telemetry.
- [x] Compare the saved build, four CPU configurations and llama.cpp on WSL. Test bounded streaming separately. See [measurements](PERFORMANCE.md).
- [x] Phases 01-06 on WSL. Profile worker timing, compare ThinLTO, FatLTO and PGO, bound spinning, remove chunk locks and align activation rows. See [compiler study](COMPILER_STUDY.md).
- [x] Phases 07-09. Four-row Q5_0, bounded optional panels and reference batch isolation. See [release review](RELEASE_07_12.md).
- [x] Phases 10-12 code. ARM dispatch and Snapdragon affinity option. The earlier GPU experiment was retired.
- [x] Phase 09 follow-up. Match 18 SmolLM2 cases with optimized llama.cpp in x86 compatibility mode. See [measurements and limits](RELEASE_13_18.md).
- [x] Phases 13-16 on WSL. Graph waits, fused FFN work, x86 arithmetic and opt-in CPU tuning.
- [ ] Phase 17 full GPU-resident transformer blocks. Extend beyond Q5_0 and measure transfer costs.
- [ ] Verify physical Adreno results, cooperative scheduling and speed.
- [x] Exercise ARM tensor kernels and battery telemetry on Snapdragon 7s Gen 3.
- [ ] Validate affinity, memory pressure and broader output parity on Snapdragon 7s Gen 3.
- [ ] Repeat the batch and residency comparison against tuned llama.cpp on the phone. Record load, time to first token, prefill, decode, peak RSS and energy separately.
- [ ] Qualify sustained 7,168 input plus 1,024 output positions and test summary quality in a separate application layer.

## ARM-first execution

See the [study and plan](ARM_MOBILE_STUDY.md) and [release results](RELEASE_19_26.md).

- [x] [Independent phase 19-26 comparisons](PHASE_19_26_ABLATION.md) on WSL and emulated ARM correctness checks. Physical ARM timings remain open.
- [x] Phase 19 benchmark harness and offline checks.
- [x] Phases 20-23 CPU changes and host correctness checks.
- [x] Phases 24-26 opt-in ARM kernels and cache sizing. ARM emulation passed.
- [ ] Phase 19 physical baseline and counters, then phases 20-26 device qualification. Keep unmeasured ARM defaults unchanged.
- [ ] Phases 27 and 29 have experimental CPU paths. Prefix caching, speculative verification and remaining device work are open.
- [ ] Phase 31 physical Adreno numerical and performance qualification, batched prefill and GPU residency work.

## [Phases 43-52](PHASES_43_52.md)

- [x] Compare both models on WSL using a fixed token history and free-running memo completions.
- [x] Implement opt-in ARM kernels, worker claims, exact query tiles and memory admission.
- [x] Build Android variants, add session calibration, OpenCL event tracking and standalone AR128 to AR1 handoff.
- [ ] Run phone replay, profiling, PGO training and guarded thermal qualification.
- [ ] Supply matched Hexagon graphs and verify real logits and cache quality.
- [ ] Evaluate at least 50 distinct held-out English documents and review factuality.

## [ARM smartphone execution](ARM_PHONE.md)

- [x] ARM64 attention blocking, KV refinement, additional low-bit kernels and Qwen3 chat.
- [x] Batched Adreno feed-forward chain, phase selection and paired Hexagon graph dispatch.
- [x] Source-backed summary checks and ARM64 emulation.
- [ ] Verify larger checkpoints, Android driver accuracy, cross-layer GPU residency and end-to-end phone performance.

## [Phases 53-57](PHASES_53_57.md)

- [x] Profile arithmetic, timing and skipped operations by phase.
- [x] Implement paired ARM attention, Q5_0 tiles, final-layer pruning and cache-aware layouts.
- [x] Cross-build Android ARM64 and compare real GGUF output and score hashes under ARM QEMU.
- [x] Compare the four switches together on the 3a Pro with Qwen3-1.7B, LFM2.5-1.2B and SmolLM2-135M.
- [ ] Isolate the switches, compare warm sessions, resolve memo differences and run guarded 8K qualification.
