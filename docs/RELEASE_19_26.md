# ML2 ARM release work, phases 19-26

> Historical record. The Vulkan implementation was removed. See [current Snapdragon backends](../native/README.md) for the replacement and outstanding checks.

The [follow-up measurements](PHASE_19_26_ABLATION.md) isolate each optimization. The individual ARM switches now override ML2_ARM_TILES.

## Decision

Keep the existing Android defaults pending physical measurement. ML2_ARM_TILES=1 enables the paired-row kernels together. CPU split decode and multi-token prefill remain independent controls. ADB showed no attached device during this pass. No Snapdragon speed, core placement or thermal result is claimed.

## Release comparison

WSL x86-64, two threads, greedy completion of "The board voted to", 16 generated tokens, context 256, batch 32. Six fresh launches per build and model in rotating order. Both ML2 builds used split decode and multi-token prefill, zero spin and SmolLM2 x86 compatibility arithmetic where applicable. The reference is the companion engine's fixed llama.cpp CPU command. All output, length and end-status comparisons passed. Measurements are medians. Request TTFT excludes model open. Load covers different verification work across engines. Filesystem caches were uncontrolled.

| Model | Build | Open ms | Request TTFT ms | Decode tokens/s | Process ms |
|---|---|---:|---:|---:|---:|
| [SmolLM2](measurements/arm26/Smo-clean.json) | Prior ML2 | 148.54 | 29.92 | 73.59 | 395.79 |
| SmolLM2 | Current ML2 | 130.54 | 28.66 | 76.76 | 372.45 |
| SmolLM2 | llama.cpp | 76.50 | 18.89 | 147.30 | 214.67 |
| [LFM2.5](measurements/arm26/LFM-clean.json) | Prior ML2 | 838.30 | 123.20 | 20.19 | 1,737.57 |
| LFM2.5 | Current ML2 | 771.19 | 119.85 | 20.37 | 1,679.30 |
| LFM2.5 | llama.cpp | 329.00 | 92.44 | 27.94 | 1,017.07 |

Open time improved about 12% on SmolLM2 and 8% on LFM. The LFM decode difference is under 1% and may be noise. The x86 process never executes the new ARM kernels. An earlier pass overlapped QEMU activity and is retained separately as Smo.json and LFM.json. See [binary hashes](measurements/arm26/binaries.sha256).

## Implementation status

| Phase | Implemented | Remaining qualification |
|---|---|---|
| 19 | Android benchmark matrix rotates four ML2 configurations and a fixed reference. Device metadata, battery guard, load and request timings, optional phase counters and output checks. | Physical runs and hardware performance counters. |
| 20 | With split decode enabled and enough KV history, divide a single query by whole KV head groups, leaving each head's token order unchanged. Reuse the pool when only kernel selection changes. | Measure thread count, placement and thresholds under load. |
| 21 | Read verified resident models into the admitted final allocation. Preserve whole-file and per-page digests. Use direct tokenizer byte mapping and reusable merge storage. ML2_WARMUPS=1 exercises a second request on one session. | Measure Android cold and warm launch. No persistent trust cache or mapped-weight path added. |
| 22 | Cache healthy memory samples for up to 250 ms inside a request. Low and missing values force a fresh sample. Keep admission and governor independent. Reuse attention output and small softmax storage. | Test memory pressure on device. Unknown RAM still limits retention. |
| 23 | Pack compatible Q/K/V inputs once. Reuse per-position rotary coefficients across attention layers in a batch. Keep separate paths for different arithmetic, GPU and repacked Q5 cases. | Verify packing time on phone. |
| 24 | Opt-in dual-row Q4_K SDOT and Q6_K NEON or SDOT decode. | Compare each supported ARM core class. |
| 25 | Q4_K two-row by four-token SMMLA with in-register interleaving. Q6_K two-row by two-token SDOT. Unsupported shapes and tails retain earlier kernels. | Measure register interleaving cost. No persistent interleaved K-weight copy. |
| 26 | Opt-in L1-aware weight panel height with activation and scratch allowance. Use the smallest readable L1 data or unified cache across eligible cores. Fall back to the previous 16 KiB weight budget when unavailable. | Compare panel choices and cache misses on silicon. |

## Checks and evidence

- [81 workspace tests](measurements/arm26/tests.txt) with all features, real checkpoints and ignored tests enabled. Strict release Clippy and formatting passed. Android ARM64 CLI and Vulkan example built.
- [18 SmolLM2 compatibility cases](measurements/arm26/parity.json) match optimized llama.cpp visible output at six batch limits.
- QEMU ARM tensor suite passed on [Cortex-A53](measurements/arm26/cortex-a53.log), [Cortex-A76](measurements/arm26/cortex-a76.log) and [max](measurements/arm26/max.log). Each ran 23 tests. The Linux ARM64 CLI generated four tokens on QEMU max with tiles off and on. The [SmolLM2 baseline](measurements/arm26/smol-0.log) and [tiled run](measurements/arm26/smol-1.log) matched text and both score hashes. So did [LFM baseline](measurements/arm26/lfm-0.log) and [tiled run](measurements/arm26/lfm-1.log). QEMU timing is unsuitable for phone predictions.
- [Software Vulkan](measurements/arm26/vulkan.txt) passed four release tests and matched CPU score hashes on cold and warm SmolLM2 runs. This is still the Q5_0 experiment. LFM Q4_K and Q6_K GPU kernels are outside this release.
- Four offline Android harness tests cover rotation, timing, counter parsing and bad temperatures.
- A [2,074-token SmolLM2 prompt](measurements/arm26/long.json) and four outputs matched the prior ML2 release's text, prefill and decode hashes. All 90 decode attention calls changed from single-thread eligibility to two-thread eligibility. This checks correctness and dispatch, not thread occupancy.

## Reproduction

Use the saved prior release in PREVIOUS and the companion fixed CPU runner in REF. Rebuild the current CLI in release mode. For a reused-session profile set ML2_WARMUPS=1 and ML2_PROFILE=1. Only the final request writes generated text to stdout.

~~~sh
python3 -B scripts/compare.py "$ML2_SMOL" --baseline "$PREVIOUS" --reference "$REF" --optimized-pair --ggml-repack --tokens 16 --threads 2 --batch 32 --context 256 --runs 6
python3 -B scripts/compare.py "$ML2_LFM" --baseline "$PREVIOUS" --reference "$REF" --optimized-pair --tokens 16 --threads 2 --batch 32 --context 256 --runs 6
python3 -B scripts/test_android_bench.py
~~~

For physical screening use preinstalled executables and a verified model at the absolute Android paths below. Start on the same device and compare the same thread count. The guard stops at 42 degrees Celsius battery temperature or invalid telemetry. Use a separate --profile run for counters because profiling adds overhead. Repeat with --arm-tiles, and compare with the baseline at comparable temperatures. The script rejects output mismatches and early ends. Do not report mismatched trials as speedups.

~~~sh
python3 scripts/android-bench.py --serial "$SERIAL" --ml2 "$DEVICE_ML2" --reference "$DEVICE_REF" --model "$DEVICE_MODEL" --prompt "The board voted to" --threads 2 --batch 32 --context 256 --tokens 16 --matrix --runs 5
~~~
