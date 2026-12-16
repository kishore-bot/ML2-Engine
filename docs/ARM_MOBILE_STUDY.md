# ML2 on mobile Arm | Performance study and implementation plan

> Historical record. The Vulkan implementation was removed. See [current Snapdragon backends](../native/README.md) for the replacement and outstanding checks.

16 December 2026 ? Nothing Phone (3a) Pro ? SM7635 ? planning only

## Decision

Start with LFM2.5 1.2B Instruct as the candidate for English document summarization. Use SmolLM2 135M as a quick correctness and kernel test. This is a workload choice pending a blinded comparison of summaries. Keep independent Rust CPU inference as the baseline. Use an optimized llama.cpp build as an external control. An emulator or a desktop cannot establish Snapdragon performance. The proposed phone qualification is 7,168 total input positions including template and 1,024 generated positions inside 8,192. Record a second workload with natural early stops.

## What to do after Phase 18

Start Phase 19. The four bottlenecks are work items in Phases 19–32. Record the current release on the phone before changing the defaults. In parallel, begin the loading investigation with the existing CPU release. No device result is assumed here.

| Finding | First experiment | Decision |
|---|---|---|
| ARM split decode defaults off | Compare ML2_SPLIT_DECODE=0 and 1 with ML2_MULTI_TOKEN=0 and 1 independently. Keep graph spin at zero. Check actual worker participation, output, token gaps and temperature. | Phase 20 can promote a setting for a measured device and model combination. Preserve an explicit override. |
| Repeated work during open | Time first import, reopening verified files and a second request on the same Session. Separate storage reads, copying, hashes, tokenizer creation and first use. | Phase 21 starts with warm-session reuse. Change storage or verification only if the remaining launch delay warrants it. |
| Matrix projections dominate short decode | Measure Q4_K and Q6_K rows and batches independently on the target. Compare packing, dot product, worker coordination and effective bytes/s. Repeat at long context. | Phases 22–26 address redundant work and CPU kernels. Optimize the largest measured contributor first. |
| Q5_0 Vulkan cannot run LFM projections | Prove a Q4_K gate/up and Q6_K down path against CPU outputs on Adreno. Include upload, readback, idle waits and peak resident bytes. | Phases 31–32 require a faster end-to-end region before enabling automatic selection. |

For short interactive requests, prioritize launch-to-first-visible-text time. For long documents, report prompt throughput and sustained decode separately. A faster kernel can still lose overall if it requires an expensive repack every time the app opens.

### Proposed ML2 phases

These phase numbers continue the ML2 release sequence. Everything below is proposed and awaits qualification.

| Phase | Work | Priority |
|---|---|---|
| 19 | Physical ARM baseline, profiling and counters | P0 |
| 20 | Parallel decode and worker scheduling | P0 |
| 21 | Verified weight reuse and faster loading | P0 |
| 22 | Reuse scratch buffers and reduce telemetry reads | P0 |
| 23 | Share compatible Q/K/V activation packs and rotary tables | P0 |
| 24 | Q4_K and Q6_K ARM kernels | P0 |
| 25 | Interleaved packing and multi-token GEMM | P0 |
| 26 | Cache-aware matrix tiling | P1 |
| 27 | Tiled ARM attention | P1 |
| 28 | Prompt-prefix caching | P1 |
| 29 | Q8 KV and long-context optimization | P1 |
| 30 | Document prompt lookup and speculative verification | P1 |
| 31 | Adreno Q4_K and Q6_K kernels | P1 |
| 32 | GPU-resident transformer regions | P1 |
| 33 | Adaptive CPU/GPU scheduling | P1 |
| 34 | Hexagon NPU feasibility and qualification | P2 |
| 35 | Experimental low-bit kernels | P2 |
| 36 | Sustained performance and summary quality qualification | P0 release gate |

### What to learn from other engines

| Reference | Technique to study | Experiment in ML2 |
|---|---|---|
| [llama.cpp](https://github.com/ggml-org/llama.cpp) | Weight layouts, ISA dispatch and benchmarks | Report the actual kernel and amortized repacking cost per projection shape. |
| [Arm KleidiAI](https://github.com/ARM-software/kleidiai) | Separate decode and prefill microkernels | Compare SDOT and matrix instructions on supported layouts with identical input data. |
| [MNN](https://github.com/alibaba/MNN) | Separate weight and KV storage policies | Compare verified resident, streamed and mapped weights under memory pressure. |
| [FlashAttention](https://arxiv.org/abs/2205.14135) and [KIVI](https://arxiv.org/abs/2402.02750) | Tiled attention and different key/value quantization designs | Measure long-context traffic and accuracy independently before combining them. |
| [MLC LLM](https://github.com/mlc-ai/mlc-llm) | Mobile GPU execution | Benchmark consecutive projections including transfers and synchronization. |
| [LiteRT-LM](https://github.com/google-ai-edge/LiteRT-LM) and [ExecuTorch](https://docs.pytorch.org/executorch/stable/using-executorch-android.html) | Device-specific deployment and backend contracts | Check model conversion, supported operators and KV ownership before planning NPU routing. |
| [MIT AWQ](https://arxiv.org/abs/2306.00978) and [T-MAC](https://arxiv.org/abs/2407.00088) | Calibration-aware weights and low-bit table lookups | Evaluate separately against the same original weights and held-out summaries. |

### Execution architecture

Application → reusable ML2 Session → measured execution plan → ARM CPU, experimental Adreno or future Hexagon. A shared memory budget covers model storage, packed panels, scratch buffers, KV pages and duplicate device allocations. The CPU remains the correctness fallback.

Use dedicated CPU workers for mathematical kernels. Async application I/O can run separately. Use aligned buffers where layout matters. Box alone provides no SIMD guarantee. Keep unsafe code behind checked boundaries and compare with a portable reference on partial tiles and unsupported CPUs.

The study below records the evidence behind this sequence. Its engineering sections group related work by topic. Use the table above for phase numbers.



## Fresh evidence

No source or project files were edited. Numbers below are diagnostics from WSL x86-64, CPU only. Existing Android output is cross-compiled. Evidence for the older Ml Engine project does not qualify ML2.

Four alternating fresh launches per engine and model using the existing ML2 release and the companion fixed llama.cpp runner. Prompt "The board voted to", greedy generation, two threads, batch 32, context 256, 16 output tokens. ML2 split and multi-token paths enabled. SmolLM2 uses ML2_GGML_REPACK=1, a host-only compatibility setting. Visible hashes matched between engines on this prompt. Filesystem caches were uncontrolled. Median load and request time to first token use each CLI's own instrumentation. Wall time covers the whole process.

| Model | Engine | Open ms | Request TTFT ms | Tokens/s after first | Process ms |
|---|---|---:|---:|---:|---:|
| SmolLM2 | ML2 | 201.34 | 32.85 | 68.77 | 478.13 |
| SmolLM2 | llama.cpp | 79.00 | 19.96 | 124.38 | 236.51 |
| LFM2.5 | ML2 | 1571.70 | 156.58 | 18.90 | 2619.46 |
| LFM2.5 | llama.cpp | 443.00 | 102.96 | 25.99 | 1177.49 |

The largest short-request delay for LFM is opening the model. The LFM open gap is 1,129 ms versus a 54 ms request TTFT gap. The reference and ML2 perform different integrity work. Neither open time alone nor a single RSS snapshot establishes storage throughput. Compare verified first import, a new process reopening an installed model and a reused session separately.

### What the raw GGUFs contain

Read the tensor directories and counted bytes between tensor offsets. SmolLM2 Q4_K_M contains 53.68 MB Q5_0, 31.73 MB Q8_0, 10.16 MB Q6_K and 7.96 MB Q4_K. LFM2.5 Q4_K_M contains 506.07 MB Q4_K and 221.92 MB Q6_K. Small FP32 tensors excluded from those subtotals. The current experimental Q5_0 Vulkan adapter therefore covers zero LFM matrices.

One separate two-thread profile over seven decoded steps recorded 499 ms of projection time in 507 ms of LFM decode. Q4_K consumed 366 ms and Q6_K 110 ms including worker coordination. The head is nested inside projections. This short-context run cannot predict attention cost at 8K. The equivalent SmolLM2 profile attributed 48 ms of 88 ms decode to Q5_0. No DRAM bandwidth counter was measured.

### Quantization study

Converted local HuggingFaceTB/SmolLM2-135M-Instruct BF16 safetensors into BF16 GGUF. Selected the available GPT-style tokenizer.json route in memory because the converter attempted to import unavailable SentencePiece first. Used local llama-quantize b12377 for each derivative directly from BF16. No source file changed. These files are distinct from the ML2 checkpoint allowlist. The generated Q4_K_M SHA-256 begins 5cab4fa5, while the installed one begins 2e8040ce. No new checkpoint was trusted by ML2.

The fixed CPU reference ran six rotated trials of each format at 6 generated tokens because Q4_0 stopped at 7 in the longer trial. Each recorded 4 input tokens. These short request medians are useful for load and TTFT comparisons. Use the longer synthetic benchmark below for throughput.

| Format | MiB | Load ms | Request TTFT ms | Same output as BF16 with 16-token cap |
|---|---:|---:|---:|---|
| BF16 | 258.3 | 72.0 | 26.82 | baseline |
| Q8_0 | 138.1 | 77.0 | 20.71 | yes |
| Q6_K | 132.0 | 75.5 | 22.77 | no |
| Q5_0 | 100.1 | 76.5 | 21.66 | no |
| Q4_K_M | 100.6 | 76.5 | 19.32 | no |
| Q4_0 | 87.5 | 98.5 | 16.23 | no, ended at 7 |

A different continuation does not establish lower quality. BF16 comparison measures fidelity. Factual accuracy needs separate test data. A separate Fily-700M check gave 39.18 vs 23.92 tokens/s on Q4_0 vs Q8_0 in the reference engine. These two preexisting files share architecture and naming, but common parent weights were not verified. ML2 rejected one identity and the other instruction template. Do not use those figures as an ML2 result.

### Fixed-length throughput and quality probe

Separate llama-bench b12377 runs used CPU only, two threads, 128 synthetic prompt tokens and 64 synthetic decode steps, three repetitions each. Values are mean tokens/s. These runs were sequential by format and may include clock drift. llama-perplexity evaluated four chunks of 256 positions from concatenated ML2 LLD, HLD and README documents. Lower perplexity means better next-token likelihood on this sample. The reported errors are wide, the sample is technical prose, and these measurements cannot decide summarization quality.

| Format | Prefill tokens/s | Decode tokens/s | Perplexity and reported uncertainty |
|---|---:|---:|---:|
| BF16 | 493.39 | 82.80 | 169.47 +/- 26.94 |
| Q8_0 | 556.86 | 87.15 | 169.99 +/- 26.99 |
| Q6_K | 634.03 | 113.64 | 171.62 +/- 27.20 |
| Q5_0 | 473.12 | 129.15 | 182.63 +/- 28.65 |
| Q4_K_M | 484.39 | 131.51 | 176.69 +/- 27.60 |
| Q4_0 | 901.82 | 178.78 | 226.31 +/- 37.69 |

The small Q4_0 file took longer to open here. Smaller files can incur extra conversion or repacking work. Instrument those costs before attributing the delay. Keep Q4_K_M and Q6_K in the quality comparison. Use Q4_0 to explore packed integer kernels. Use Q8_0 and BF16 as quality controls. This is a reference-engine comparison on one model, not an ARM ranking.

## Audit of the pasted report

Source paths are relative to ML2-Engine. Code was inspected in a live working tree. The release executables were reused without rebuilding.

| Claim | Checked result and implication |
|---|---|
| ARM split decode unknown | crates/ml2-runtime/src/lib.rs Kernels::for_host only turns the two flags on automatically for qualified x86-64. apps/cli/src/main.rs allows explicit overrides. With split off the main single-input project_batch route calls serial project in crates/ml2-decoder/src/profiles/stream.rs. This does not make all prefill or all runtime work serial. |
| Every job wakes everyone | profiles/pool.rs checks parked workers before notify_all. Measure dispatch, caller work, join, worker idle and migrations. Join can include useful compute. No evidence for a fixed microsecond cost. |
| Pinning always on or always off | crates/ml2-hardware/src/cpu_settings.rs can choose FastCluster if topology is known. Worker masks are conditional. Snapdragon individual placement is separate. The caller is outside worker placement. Explicit thread counts can exceed four. The CLI uses ML2_* settings and positional threads. |
| Runtime ISA race | crates/ml2-tensor/src/quant/arm.rs checks features in priority order for affine rows. I8MM selects USDOT, then DOTPROD selects SDOT, then widening NEON. This is not an SMMLA tile or a timed core competition. |
| Fourfold Q5 traffic | quant/repacked.rs stores four rows of 32 i8 values and four f32 scales in 144 bytes versus 88 bytes raw. Ratio 1.64 for full groups, plus any retained raw copy. Actual memory traffic needs counters. The raw Q5_0 path already uses ARM DOTPROD. The expanded panel lacks equivalent dedicated ARM SIMD. |
| All FP16 operations are software | profiles/attention/arm.rs already uses FCVTN/FCVTL and checks FPCR. Other scale paths still merit inspection. ML2_ATTN_FP32=1 already exists and changes rounding. |
| Per-token memory sampling | profiles/mod.rs hidden() reads available_memory per batch or decode step. crates/ml2-policy/src/lib.rs reads /proc/meminfo on Android/Linux. None can cause discard. Admission also limits initial residency. Unknown memory cannot be treated as unlimited free RAM. |
| No prefetch | profiles/stream.rs already overlaps tile I/O. Opening still reads every byte and computes full and page digests in profiles/verify.rs. No mapped weight path was found. |
| Model compatibility | Four digest entries in profiles/mod.rs do not imply four usable CLI models. profiles/request.rs also requires an approved template even before completion. Keep identity, tokenizer, architecture and chat-template validation separate. |
| GPU and NPU | The retired Vulkan experiment was a separate binary that depends on the sibling Ml Engine Vulkan crate. It uses mapped coherent buffers, CPU Q8 activation packing, queue submission and host readback. Q can overlap CPU K/V. Gate and up share a device intermediate. No end-to-end GPU block or ML2 QNN backend was found. |

## Engineering plan in dependency order

### 0. Establish a phone baseline before changing defaults

1. Record the Android build, CPU affinity and clusters, HWCAP and HWCAP2, actual loaded kernel names, frequency ranges, cache sizes if exposed, Vulkan driver and memory heaps, available RAM and storage. Use [Android NDK CPU discovery](https://developer.android.com/ndk/guides/cpu-features). Do not infer ISA from a Snapdragon marketing name.
2. Compare ML2 against optimized ARM llama.cpp on identical files, tokens, context, batch, thread budget and temperature. Confirm the reference uses its best supported CPU variant and log repacking. Include both stock and tuned controls. Keep output equality checks separate from fixed-token throughput.
3. Time open, verification, parsing, tokenizer, packing, page faults, first prompt step, prefill, first emitted bytes, subsequent token gaps and complete process time. Use monotonic clocks. Record PSS, RSS, private dirty, file-backed pages, device allocation and KV bytes without double-counting shared pages. Use [Android Simpleperf guidance](https://developer.android.com/topic/performance/memory/guide/locality) for cycles, instructions and cache events when permitted. Mark unavailable counters missing.
4. Screen split and multi-token independently with the four flag combinations on 2, 3 and 4 threads. Start with zero spin. Test bounded waits and caller affinity only on the two best. Compare 128, 512, 2,048 and 7,168 input positions. Use at least five rotated paired repetitions for screening, more samples for tail latency. Track CPU seconds per token and sustained output under the existing thermal cutoff.

### 1. Reduce the time from opening a document to visible text

- Separate ModelStore, immutable VerifiedWeights, reusable Session and request-specific SequenceState. Route repeated requests through a warm session. Keep cancellation and trim paths working. Never retain a previous user's prompt implicitly.
- Time the copy, digest pair, GGUF index, vocabulary maps and regex independently. For fully resident weights, test direct reads into the final allocation. Maintain verification at import. For persistent reuse, bind page digests to a trusted model identity and authenticated manifest. Recheck pages before use when files can change. On systems exposing [fs-verity](https://docs.kernel.org/filesystems/fsverity.html), validate the expected root. Otherwise retain full verification as a fallback. Never trust path, size or timestamp alone.
- Compare verified resident storage against read-only mapping with bounded read-ahead. A full prefault can relocate latency into open. Measure open plus first generated text. Avoid unsafe mapping of writable or truncatable files. Measure memory pressure and refaults.
- Cache system telemetry for a bounded interval while forcing fresh checks before large allocations, on pressure and when stale. Separate unknown, low and healthy states. Keep conservative admission and thermal stops. Use the Android app's [MemoryInfo](https://developer.android.com/reference/android/app/ActivityManager.MemoryInfo) when integrated.
- Store a bounded cache of tokenized fixed prompts. Cache exact reusable KV prefixes only after measuring reuse. Include tokenizer, model digest, arithmetic mode, prompt IDs, positions and template version in keys. For LFM, snapshot convolution state as well as KV. Enforce session isolation, expiry and memory pressure eviction.

### 2. Make Arm CPU computation match the workload

Decode computes y = Wx with one activation. Prefill computes Y = WX for multiple input columns. A decode kernel wants to read each compressed weight once. A prefill kernel wants to reuse the same unpacked weight across several tokens before eviction. Use separate kernels and tuning records.

- Prioritize Q4_K and Q6_K for LFM, then Q5_0 and Q8_0 for SmolLM2. Select per tensor from a KernelPlan built once per session. Check the last partial tile and nonmultiple shapes. Retain the existing portable path for every unsupported format.
- Fuse Q/K/V activation packing by compatible activation representation. SmolLM2 has different projection weight types. Share the packed row only where scale, rounding, block width and sum layout agree. Combine independent jobs into one work distribution. Reuse RoPE sine/cosine tables keyed by dimensions, frequency schedule and position across compatible layers. Recycle attention result and softmax buffers per worker.
- For Q4_0 test compact interleaved 4-row and 8-row layouts. For Q4_K preserve subblock scales and minima. Compute sum((s*q - m)*x) as s*dot(q,x) - m*sum(x) per scale group. Reuse activation sums and compare exact rounding. Keep Q6_K signed reconstruction and scales separate. Avoid expanding all weights to int8 at load.
- Decode candidates include widening NEON, SDOT and USDOT with multiple independent accumulators. Prefill candidates include 4x4, 4x8 and 8x8 output tiles, where dimensions mean rows by tokens. Evaluate SMMLA only for compatible signed layouts and I8MM-capable cores. Compare packed weight bytes, scale bytes, activation and accumulator working sets against available cache. Reject extra packing whose cost cannot amortize over expected requests.
- Use [Arm KleidiAI](https://github.com/ARM-software/kleidiai) as a microkernel control. Check [llama.cpp runtime repacking](https://github.com/ggml-org/llama.cpp/blob/master/ggml/src/ggml-cpu/repack.cpp) and [build settings](https://github.com/ggml-org/llama.cpp/blob/master/ggml/CMakeLists.txt). A kernel for a symmetric four-bit layout cannot be applied directly to grouped affine weights. [MIT AWQ](https://arxiv.org/abs/2306.00978) motivates calibration-aware alternatives only when the model conversion path is controlled.
- Keep safe shape, length, alignment and feature checks at dispatch. Limit unsafe intrinsics or assembly to small reviewed kernels. Box alone does not improve vectorization or cache alignment. Inspect emitted instructions, differential-test odd tails and run release benchmarks on silicon. No global fast-math or unconditional target features.

### 3. Improve context capacity and long-document TTFT

FP16 KV bytes equal 2 for K and V times 2 bytes per element times positions times the sum of KV widths across attention layers. At 8,192 positions SmolLM2 uses 30 x 192 x 4 x 8,192 = 180 MiB. LFM2.5 uses 6 x 512 x 4 x 8,192 = 96 MiB plus convolution state. These exclude page tables, allocator overhead, activations, weights and any duplicate device copies. The 8,192 runtime cap and maximum microbatch of 32 are independent of the larger context recorded in LFM metadata.

- Existing attention shares decoded KV data across grouped query heads for each query. Extend this to a small tile of queries, reusing each causal KV tile with separate online maxima, normalization sums and value accumulators. [FlashAttention](https://arxiv.org/abs/2205.14135) reduces data movement. Exact dense attention remains quadratic in prompt length.
- Parallelize long decode attention over disjoint KV head groups first, preserving within-head order. Compare with splitting sequence ranges and merging online softmax states only in a separate numerical mode. Test partial pages, causal masking, cancellation, empty prefixes and long-context drift.
- Test Q8 KV before Q4. Q8 roughly halves payload before scale metadata. Measure quantization overhead and quality. [KIVI](https://arxiv.org/abs/2402.02750) supports investigating different key and value groupings. The 96 MiB LFM KV footprint makes CPU projection throughput a higher initial priority.
- For repeated document excerpts, evaluate [prompt lookup speculation](https://github.com/ggml-org/llama.cpp/blob/master/docs/speculative.md) only after multi-token verification is fast. Greedy token verification needs logits at every candidate position. The current last-row-only FFN shortcut cannot verify the whole draft. Snapshot and roll back KV plus LFM convolution state. Disable on low acceptance.
- Beyond 8K use section-aware chunking and grounded consolidation with source spans and preserved numbers. Label this as document processing rather than a single longer context. Increasing the context cap requires position, model, memory and quality validation.

### 4. Accelerators and sustained performance

- Test Adreno on consecutive Q4_K and Q6_K projections including the down projection. Keep weights, activation pack, gate, up and output on device for the longest supported region. Account for preprocessing, submissions, fences, synchronization, temporary buffers, CPU fallback, and duplicated memory. HOST_VISIBLE and HOST_COHERENT do not guarantee a shared copy of the CPU model. Release the redundant representation only when fallback remains viable.
- Compare Vulkan against [llama.cpp Adreno OpenCL](https://github.com/ggml-org/llama.cpp/blob/master/docs/backend/OPENCL.md) and [MLC's mobile approach](https://github.com/mlc-ai/mlc-llm). Use [MNN](https://github.com/alibaba/MNN/blob/master/transformers/README.md) to study separate weight and KV storage controls. Candidate scheduling cost is measured compute plus unhidden synchronization and transfers plus amortized setup. Reject candidates outside the RAM and thermal budgets. Never assume CPU and GPU bandwidth add.
- Treat Hexagon as a separate model deployment exercise. Verify provider and driver availability, operator coverage, calibration data, compiled graph shape buckets and KV state transfer. Compare [LiteRT-LM](https://github.com/google-ai-edge/LiteRT-LM) and [ExecuTorch Android QNN](https://docs.pytorch.org/executorch/stable/using-executorch-android.html). GGUF support does not imply NPU support. Keep [T-MAC](https://arxiv.org/abs/2407.00088) as a separate experiment for compatible low-bit models.
- Use [Android thermal headroom](https://developer.android.com/games/optimize/adpf/thermal) where available, with status fallback and hysteresis. Do not require privileged frequency control. Compare fixed and adaptive runs from comparable starting temperature, ambient, battery and charging conditions. Log which temperature sensor supplies the project's 42 degree Celsius stop. Respect that cutoff and Android severe status. Stop and report partial results if either trips.

## Acceptance criteria and order of work

1. Correctness gates include CPU reference comparisons, actual token IDs, top logits and margins, finite scores, cancellation, bounded memory and repeatability. Use strict equivalence for rearrangements intended to preserve arithmetic. Keep lower-precision alternatives explicitly separate.
2. Quality gates use a fixed English set of short and long plain-text and Markdown documents with known dates, amounts, names and supporting spans. Score required fact recall, unsupported claims, numbers, citations and early stops. Test facts near the beginning, middle and end. Keep held-out documents separate from tuning.
3. Ship each optimization only with repeatable paired gains above run variability on its intended device and workload, with no unacceptable energy, latency or quality regression. Keep the fallback. No fixed 2x, 3x or speculative decoding gain is assumed.
4. Final phone gate uses matched 30-minute runs with 7,168 input and up to 1,024 output positions, repeated requests, at least 4 decode tokens/s sustained and no thermal stop. Report prefill, true user-visible TTFT, total document time, last five minutes versus first five, peak PSS and early stops. At 4 tokens/s 1,024 outputs take about 256 seconds before accounting for prefill. A fast short decode alone cannot pass.

The first implementation milestone is reproducible ARM profiling plus safe warm-session reuse, followed by split-decode and shared packing trials. Leave GPU and NPU promotion contingent on measured results.

