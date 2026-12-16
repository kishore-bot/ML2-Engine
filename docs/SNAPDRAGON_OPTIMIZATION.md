# ML2 on the Nothing Phone (3a) Pro

Optimization study, 16 December 2026. This updates the [ARM study](ARM_MOBILE_STUDY.md) using the [phone results](SNAPDRAGON_NATIVE.md), the current Rust sources and a read-only inspection of the connected phone. No performance defaults or firmware were changed during this study.

## Decision

Keep the native CPU route for delivery. Use LFM2.5 1.2B Q4_K_M for English summary evaluation and SmolLM2 135M Q4_K_M for fast regression checks. Resolve the ARM reference disagreement on LFM before using its comparative speeds. The highest-priority performance experiments are ARM dispatch in ordinary sessions, avoiding repeated startup and exact attention with shared KV reads. Preserve the Adreno and Hexagon experiments behind explicit selection.

## What the measurements support

| Question | Evidence | Implication |
|---|---|---|
| Why is long prefill slow? | In the [four-thread fixed-length trial](measurements/native/stress-device.json), attention took 136.37 of 183.84 s before the first token (74.2%). Projections took 45.22 s. | Start with attention. Doubling only attention speed would yield about 115.66 s TTFT if all other work stayed constant. Even eliminating all attention would leave about 47.47 s. |
| Why does long decode slow down? | Attention took 60.56 of 76.69 s after the first token (79.0%). Projections took 14.92 s. | The same hypothetical twofold attention speedup gives about 22.0 tokens/s versus 13.34. This is a sensitivity calculation for SmolLM2, not a forecast for LFM. |
| Is thread synchronization the biggest loss? | The profile records 71,073 prefill jobs, 3.92 s dispatch and 9.01 s join. Decode recorded 76,725 jobs, 1.27 s dispatch and 2.60 s join. | These counters overlap operator timings. Trace scheduling delays before revising the pool. Adding these times to attention or projection would double count. |
| Is short decode competitive? | [Three matched SmolLM2 rotations](measurements/native/compare-neon-smol.json) gave 54.04 vs 84.14 tokens/s for ML2 vs the llama.cpp runner. | Reaching that control requires about 56% higher ML2 throughput. A 9.73 ms request TTFT lead excludes loading. ML2's median open took 17.77 ms longer. |
| Is startup worth addressing? | [One short LFM CPU request](measurements/native/neon-lfm.json) took 1,413 ms to open and 160 ms to first token after open. [Auto selection](measurements/native/auto-device.json) took 22.81 s wall time including initialization and ADB on SmolLM2. | Report cold launch, warm process, reused session and first visible text separately. Reuse a verified Session. Profile storage, digest, tokenizer and allocation costs before changing file handling. |

A synthetic 7,168-token prefix followed by 1,024 forced tokens verifies capacity for one request. Natural stopping produced seven tokens in the earlier run. Neither trial establishes sustained 30-minute performance or document quality. LFM preserved three facts on [one short memo](measurements/native/summary-smoke.json). Its hybrid layer mix deserves a separate long profile.

## Android and firmware observations

Read-only Windows ADB inspection returned A059P, SM7635, build `C5.0-261106-1007`, API 37, system patch 2026-11-01, vendor patch 2026-04-05, vendor incremental 2611061007, kernel `6.1.172-android14-11-g4538f521463f-ab16467005`, and 4,096-byte pages. KGSL reported Adreno810v1. The earlier OpenCL probe reported driver 0800.77. Firmware identity and GPU runtime identity should be recorded separately. No DSP firmware revision was established.

| Policy | CPUs | Scaling range at inspection | Governor |
|---|---|---|---|
| policy0 | 0-3 | 595.2-1804.8 MHz | walt |
| policy4 | 4-6 | 633.6-2400 MHz | walt |
| policy7 | 7 | 633.6-2496 MHz | walt |

These are [CPUFreq policy limits](https://www.kernel.org/doc/html/latest/admin-guide/pm/cpufreq.html). Actual clocks during inference require a trace. The shell could use 0-7. Recheck the app's own allowed mask, foreground state and actual placement. The CPU, Adreno and Hexagon blocks are listed in [Qualcomm's platform brief](https://docs.qualcomm.com/doc/87-78936-1/87-78936-1_REV_A_Snapdragon_7s_Gen_3_Mobile_Platform_Product_Brief.pdf). Their presence does not imply a particular graph, driver capability or shared address layout. GPU frequency access was denied. Leave clocks, voltage, system policy and thermal protection under Android control.

On CPUs 0, 4 and 7, sysfs did not provide the sampled cache size or line size attributes. [common_l1_bytes](../crates/ml2-hardware/src/topology.rs) requires an L1 size for every eligible CPU. When unavailable, [weight_panel_rows](../crates/ml2-decoder/src/profiles/stream.rs) chooses clamp(16384 / stride, 1, 16). The 16 KiB value is a panel budget. The stress run had cache sizing off, so its zero L1 field alone could not establish a failed lookup. Instrument actual panel rows and tail counts. Benchmark the fallback vs 2, 4, 8 and 16 rows by weight kind and stride under the same memory budget. Keep the fallback where no stable winner exists.

## Work in order

### 1. Establish ARM parity and measure the real default

[Session::open](../crates/ml2-runtime/src/lib.rs) obtains defaults through Kernels::for_host. Its enabled branch is x86-64 only. Session::open_with_kernels replaces the automatic CPU settings for thread count, split decode and multi-token execution. [The CLI](../apps/cli/src/main.rs) permits explicit overrides. The published phone benchmark enabled both. A caller using the default ARM Session gets neither optimization. This does not imply all CPU work is serial.

1. Record prompt token IDs, template, BOS/EOS, batch and quantization for [the divergent LFM prompt](measurements/native/lfm-phone-comparison.json). Feed identical token IDs after the first disagreement so that later comparisons remain meaningful. Capture top candidates, top-two margin, maximum absolute logit error and the first mismatching layer. Compare scalar, NEON, DOTPROD and I8MM against the same inputs. For LFM also check convolution state and RoPE position.
2. On the passing SmolLM2 case, use [android-bench.py](../scripts/android-bench.py) with `--matrix --runs 5` and the legacy reference option where required. Rotate split/multi 00, 01, 10, 11 against the reference at 2, 3 and 4 workers separately. Repeat for LFM only after the output gate passes. Use a separate diagnostic for mismatches. A failed parity pair never earns a speed ranking.
3. Compare OS placement, fast-cluster mask and `ML2_PIN_WORKERS=1` within the fast mask. The [pool](../crates/ml2-decoder/src/profiles/pool.rs) leaves its participating caller unpinned. Three pinned helpers in a four-thread run give no proof where the caller ran. Use [Perfetto scheduling](https://perfetto.dev/docs/data-sources/cpu-scheduling) and [Simpleperf](https://developer.android.com/ndk/guides/simpleperf) for migrations, runnable delay, cycles, instructions and available cache counters. Both binaries were present. Check event access separately.
4. Promote a configuration only after repeated improvement, numerical checks and thermal validation. Retain explicit overrides, memory limits and an unknown-device fallback. Cache eligibility by model digest, graph or quantization, engine build, OS build, driver/runtime and context range. Invalidate on changes or execution errors. Cache no document text. Avoid three full-prompt engine probes on each user request.

### 2. Reuse KV work without changing arithmetic

[Default prefill](../crates/ml2-decoder/src/profiles/attention.rs) scans the visible history independently per query. [Tiled attention](../crates/ml2-decoder/src/profiles/attention/tile.rs) already shares a decoded 16-position page across up to four queries, but changes accumulation. The [512-token trial](measurements/native/attention-512.json) changed text. Adopt the locality idea from [FlashAttention-2](https://arxiv.org/abs/2307.08691) while retaining the CPU numerical contract.

- Begin with uncompressed FP16 KV and query tiles of two or four. Iterate KV groups and pages. Unpack each key/value once for the tile, use a separate running peak, mass and output per query head, and mask positions beyond each query's causal limit. Preserve ascending positions, the [32-lane NEON dot reduction](../crates/ml2-decoder/src/profiles/attention/arm.rs) and every existing half-rounding point. Bound scratch per worker under the pool's 128 KiB stack. Avoid materializing a context-by-context score matrix.
- Test dimensions 64 and 128, page and batch tails, rescaling, one query, mixed head ratios and lengths 15/16/17, 511/512/513, 7168 and 8192. Require reference score hashes and text on the exact path. Measure decode separately because single-token decode cannot benefit from sharing across four queries. For decode test reuse across heads and contiguous page access without changing the reduction order.
- Keep compressed KV and reordered FP32 opt-in. [Variant measurements](measurements/native/phone-variants.json) show changed hashes with both bit widths and changed LFM output at two bits.

### 3. Tune Rust where the phone spends cycles

Keep persistent native workers. Isolate app I/O and streaming callbacks from dispatch and reductions. Avoid a separate asynchronous task for every dot product. Use [Rust ARM feature detection](https://doc.rust-lang.org/stable/std/arch/macro.is_aarch64_feature_detected.html) to gate specialized functions. Compare generated AArch64 assembly and actual counters for vectorized dot products, integer matrix instructions, scalar tails, spills and conversion costs. Study [Arm KleidiAI's packing and microkernels](https://github.com/ARM-software/kleidiai/releases) as design references. Verify GGUF scale layout and reduction order before considering an adapter.

The workspace already uses one release codegen unit and offers thin and fat LTO. Compare these against [profile-guided optimization](https://doc.rust-lang.org/rustc/profile-guided-optimization.html) trained on representative ARM runs with separate evaluation documents. [Rust compiler options](https://doc.rust-lang.org/rustc/codegen-options/) define native CPU selection relative to the host. Avoid host-native targeting in a WSL-to-Android cross-build. Preserve worker panic containment and finite-score checks.

### 4. Integrate Android feedback and requalify accelerators

- [Thermal monitoring](../crates/ml2-hardware/src/thermal.rs) currently reads Android status. Add optional [thermal headroom](https://developer.android.com/ndk/reference/group/thermal) at a slow cadence, with an explicit unavailable state for NaN. At most one read per second is sufficient. Use manufacturer thresholds when available. Retain the 42 C battery test stop independently. Test [Performance Hint sessions](https://developer.android.com/ndk/reference/group/a-performance-hint) on supported app builds with long-lived worker IDs and measured recurring decode durations. Compare against OS placement without hints. Never assume hints fix a frequency.
- Adreno matched short text and scores but made 1,320 decode calls for SmolLM2 and 132 for LFM. Use [Qualcomm's OpenCL guide](https://docs.qualcomm.com/doc/80-NB295-11/80-NB295-11_REV_C_Qualcomm_Snapdragon_Mobile_Platform_Opencl_General_Programming_and_Optimization.pdf) to separate queue, kernel, packing, upload and blocking readback time. Test batched prefill and resident buffers before further single-token offload. Preserve the resident chain capability checks on this driver.
- Hexagon matched zero of three complete CPU texts. Compare the exported floating-point graph, quantized host graph and HTP graph on identical tokens and cache states. Check scale, zero point, mask, position and KV update for the first divergent step. GGUF and W8A16 are distinct weight representations. Once parity is understood, evaluate separate prompt and one-token graphs following [Qualcomm's LLM onboarding guide](https://github.com/qualcomm/ai-hub-models/blob/main/tutorials/llm/onboarding.md). Keep automatic fallback.

## Acceptance

Record model and build hashes, effective settings, load time, end-to-end first visible token, prefill tokens/s, median and p95 token gaps, peak RSS, battery and Android thermal status. Report energy only with a validated sensor or external measurement. Rotate controls, match starting conditions and disclose every aborted run. Recheck app performance after OS or driver updates. For 8K, separate fixed-length stress, natural summaries with fact and number checks, and the [30-minute cumulative decode protocol](QDC.md). A short run or forced output alone cannot close the sustained milestone.
