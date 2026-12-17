# Snapdragon SM7635 CPU comparison, 17 December 2026

The Nothing Phone (3a) Pro reported A059P, SM7635 and build `C5.0-261106-1007`. ML2 detected NEON, DOTPROD and I8MM. These measurements are from the Android shell with USB connected. See [Phase 66](PHASE_66.md) for the separate direct KGSL experiment.

## Results

**Q4_K prefill was the clearest improvement.** In the [isolated Qwen3 follow-up](measurements/sm7635-1217/q4.json), the C++26 four-token projection reduced median TTFT from 5,862.7 to 5,539.7 ms (5.5%). All four alternating pairs favored Q4_K. The tested four-token outputs and both logit hashes agreed. Both builds kept Rust normalization and Q6_K. This is a short follow-up on one prompt. Use `--native-q4` to isolate this change.

The guarded window covered 1,202.6 seconds, including shutdown at the deadline. The 1,194 samples span 1,201.05 seconds with a maximum gap of 1.46 seconds. Battery temperature stayed at 35–36 °C and Android reported status 0. No ML2 budget changes were recorded. Of 134 completed requests, 130 formed complete groups. The last reference request hit the time limit. Four completed ML2 requests in that group were excluded from medians. SmolLM2 and LFM2.5 have nine samples per build, Qwen3 has eight.

| Model | Build | Median load (ms) | Median TTFT (ms) | Median decode (tokens/s) |
| --- | --- | ---: | ---: | ---: |
| SmolLM2 | Rust | 106.6 | 1821.0 | 42.24 |
| SmolLM2 | Rust + C | 99.9 | 1824.2 | 42.25 |
| SmolLM2 | Rust + C + Q6 | 94.2 | 1820.8 | 42.27 |
| SmolLM2 | All native kernels | 94.0 | 1819.1 | 42.30 |
| SmolLM2 | llama.cpp I8MM | 163.0 | 12852.1 | 32.66 |
| Qwen3 | Rust | 792.7 | 5827.6 | 10.27 |
| Qwen3 | Rust + C | 784.6 | 5812.2 | 10.24 |
| Qwen3 | Rust + C + Q6 | 772.1 | 5823.4 | 10.27 |
| Qwen3 | All native kernels | 810.1 | 5063.0 | 10.33 |
| Qwen3 | llama.cpp I8MM | 1539.5 | 3500.6 | 10.52 |
| LFM2.5 | Rust | 500.8 | 3096.6 | 15.51 |
| LFM2.5 | Rust + C | 503.4 | 3094.3 | 15.38 |
| LFM2.5 | Rust + C + Q6 | 536.1 | 3087.3 | 15.46 |
| LFM2.5 | All native kernels | 496.8 | 2887.9 | 15.61 |
| LFM2.5 | llama.cpp I8MM | 903.0 | 2061.4 | Excluded |

- **Qwen3** produced matching text for all 64 tokens. The all-native build reduced median TTFT by 13.1% compared with Rust in this window. The isolated result above is a better estimate of Q4_K's contribution. The reference reached the first token earlier and decoded slightly faster. ML2 reported shorter model loads.
- **SmolLM2** produced matching text for all 64 tokens. The reference varied from 17.45 to 44.69 tokens/s and had unusually long TTFT outliers. ML2's higher median in this window does not establish a general lead.
- **LFM2.5** stopped after 10 tokens on ML2 and 13 on the reference with different output. Compare only the ML2 variants. Investigate the first score divergence before ranking engines.
- **Defaults** remain unchanged. All ML2 variants agreed on output and prefill/decode hashes. C23 and C++ Q6_K alone showed little consistent decode benefit. Keep Q4_K available separately for prompt-heavy Qwen3 trials. Next compare fixed CPU placements, batch sizes and sustained long prompts before promoting a device policy.

## Where Qwen3 loses time

Across the eight complete Qwen3 groups, median all-native prefill compute was 5,058 ms. ML2 recorded 4,513 ms in projections, including 3,371 ms in the feed-forward network. Attention was 329 ms and normalization 24 ms. The reference reported 3,396 ms for prefill. The timers can overlap. They locate the cost inside ML2 without establishing which internal reference kernel explains the difference.

The main target is batched feed-forward projection. Test larger tiles, shared activation packing and core placement with the same scores. The median TTFT gap was 1,562 ms. The load advantage was 729 ms. Decode was only about 1.8% behind on median tokens per second. The [separate GPU experiment](ADRENO_SMOL.md) currently covers SmolLM2 only.

## How to read the comparison

Each group runs five fresh processes on the same GGUF and the same [Phase 57 counting prompt](measurements/arm57/run/meta.json). Starting order rotates between groups and models. File caches can stay warm. The runner hashes the device files before the clock starts. SmolLM2 and Qwen3 used 189 prompt tokens and LFM2.5 used 151. The output limit was 64, with natural stopping. The runner used four threads, batch 32 and context 1,024. ML2 used dynamic scheduling, fast-cluster worker placement, separate Q/K/V jobs, profiling, progress records and an adaptive resource budget. The pinned llama.cpp I8MM reference used its fixed CPU mode. Scheduling, instrumentation and load accounting differ between implementations.

Load and time to first token (TTFT) are the individual engines' reported times. TTFT starts after loading. The post-first-token rate is `(generated - 1) * 1000 / (elapsed_ms - ttft_ms)`. Only whole five-build groups enter medians. Output equality across engines compares normalized stdout, natural stop status and length. ML2 also compares its prefill and decode logits hashes across all four builds. Equal generated text does not establish [full-vocabulary numerical parity](PHASE_60.md).

The wall-clock window includes process launch, verification during open, prompt processing, generation, monitoring and transitions. The guard stops on a missing required sensor, stale sample, battery temperature at or above 42 °C or Android thermal status at or above 3. [Phase 63](PHASE_63.md) separately requires 30 minutes of decode per policy. This experiment does not qualify that gate, a cold start, a long context, a different device or a newer llama.cpp revision.

Two preliminary windows stopped early. At 551 seconds a reference process exited during RSS sampling. At 627 seconds a sensor line interrupted runtime stderr. Both attempts were excluded. The guard now rechecks a departing process and buffers sensor lines separately from the child's progress output. A missing RSS value for a live process still fails the run.

## Reproduce

Build the four CLI variants using [the native build switches](OPTIMIZATION_REVIEW.md#native-math-experiment). Place the default, `--native-math`, `--native-q6` and `--native-all` executables in a private test directory on the device as `rust-arm64`, `native-arm64`, `cpp-arm64` and `all-arm64`. Use the pinned `ref-i8mm`, `smol.gguf`, `lfm.gguf` and `qwen.gguf` from the Phase 57 manifest. The optional follow-up uses `--native-q4` as `q4-arm64` alongside a fresh default build.

~~~sh
python3 -B scripts/phone-crossover.py --serial "$serial" --remote "$remote" > window.jsonl
python3 -B scripts/phone-crossover.py --report window.jsonl --csv trials.csv > summary.json
python3 -B scripts/phone-crossover.py --serial "$serial" --remote "$remote" --tokens 4 --q4-pairs 4 > q4.json
~~~

The [measurement summary](measurements/sm7635-1217/summary.json) includes hashes, dispatch counts and ranges. [Individual trials](measurements/sm7635-1217/trials.csv) include sampled thermal maxima and process peak RSS. The raw phone log stays local.
