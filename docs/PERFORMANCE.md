# CPU optimization results

> Historical record. The Vulkan implementation was removed. See [current Snapdragon backends](../native/README.md) for the replacement and outstanding checks.

WSL2 x86-64, Rust 1.100.1 release. Three fresh processes per configuration and model, rotating launch order, warmed filesystem caches, two requested workers, batch 32, greedy completion, eight generated tokens. The short prompt was "The board voted to". The comparison uses the existing Ml Engine fixed CPU runner backed by llama.cpp. This includes different model loading and verification policies. The model files, prompts, requested worker limits, token budgets and context limits match. Default ML2 uses a single worker for decode. Split mode enables parallel rows.

The first latency column is the median of each trial's load time plus its reported request time to first token. This excludes process startup. Request TTFT alone omits loading. Decode rate divides seven tokens by the remaining request time including output overhead. All configurations in each comparison matched visible bytes, token counts and EOS status.

| Model and prompt | Configuration | Load + first (ms) | Request TTFT (ms) | After first (tokens/s) |
|---|---|---:|---:|---:|
| SmolLM2 135M, 4 tokens | Before | 319.2 | 151.3 | 48.5 |
| | Current default | 239.4 | 43.7 | 50.4 |
| | Both options | 225.5 | 28.4 | 62.2 |
| | llama.cpp | 86.2 | 17.7 | 152.9 |
| LFM2.5 1.2B, 5 tokens | Before | 2166.4 | 1137.1 | 10.9 |
| | Current default | 1396.2 | 186.9 | 10.6 |
| | Both options | 1404.9 | 152.6 | 17.2 |
| | llama.cpp | 388.1 | 83.9 | 29.9 |
| SmolLM2 135M, 172 tokens | Before | 1966.1 | 1789.6 | 43.5 |
| | Current default | 1854.5 | 1642.7 | 43.3 |
| | Both options | 1184.6 | 983.8 | 54.1 |
| | llama.cpp | 541.9 | 472.9 | 124.9 |

The dominant short-prompt startup improvement came from avoiding a second read of verified weights. Opening takes longer as a result. Split decode drove throughput. The multi-token kernel helped the longer prefill. Default LFM decode was slightly slower than before. These small samples cannot establish sustained speed or a device-wide default.

A separate 17-token SmolLM2 prompt with batch 8 and four outputs tested bounded streaming twice. Peak process RSS fell from 116 to 32 MiB while decode fell from 51.8 to 9.0 tokens/s. Use streaming when the weight copy would exceed the memory budget.

## Reproduce

Use Python 3.11+ on Linux. Set REFERENCE to the llama.cpp-backed ml-engine executable from Ml Engine. BEFORE is an optional saved pre-change ML2 binary. Omit its argument when unavailable.

~~~sh
python3 scripts/compare.py "$ML2_SMOL" --reference "$REFERENCE" --baseline "$BEFORE" --matrix
python3 scripts/compare.py "$ML2_LFM" --reference "$REFERENCE" --matrix
python3 scripts/compare.py "$ML2_SMOL" --reference "$REFERENCE" --stream --batch 8 --runs 2 --tokens 4 --prompt "The board reviewed the financial report and the mayor requested another meeting. The board voted to"
ML2_PROFILE=1 ML2_SPLIT_DECODE=1 ML2_MULTI_TOKEN=1 target/release/ml2 "$ML2_LFM" complete "The board voted to" 8 2 256
cargo test --release --locked -p ml2-decoder benchmark_8k_grouped -- --ignored --nocapture
~~~

[SmolLM2](measurements/SMOL.json), [LFM](measurements/LFM.json), [longer prompt](measurements/prefill.json) and [streaming](measurements/stream.json) contain raw trials, model hashes and prompt text. The matrix labels ml2, split, multi and both denote neither switch, split decode, multi-token and both switches. ML2_BATCH controls prefill batch and ML2_STREAM=1 forces bounded weight reads. Profiling is disabled in timed trials. The [SmolLM2](measurements/SMOL.profile) and [LFM](measurements/LFM.profile) profiles list kernel durations in F32, F16, Q4_0, Q5_0, Q8_0, Q4_K, Q5_K, Q6_K order. Q5_0 and Q4_K dominate their respective decode profiles.

The 8K attention microbenchmark exercises one grouped query. ML2_ATTN_FP32=1 opts into a different accumulation policy for the process. It can change predictions. The Vulkan experiment matched 528 synthetic projection scores with software Vulkan. Neither experiment qualifies end-to-end hardware acceleration.

For later ARM tests, python3 scripts/android-bench.py --help lists the required serial and preinstalled remote paths. The harness alternates the engines and rejects early stops, output discrepancies and missing battery temperatures. The battery cutoff is at most 42 degrees C. Battery temperature is distinct from SoC temperature. Actual Android throughput, Adreno accuracy, sustained 8K inference, energy and thermal behavior remain open.
