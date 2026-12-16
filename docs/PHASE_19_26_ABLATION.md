# Phases 19-26 | Independent measurements

## Decision

Keep split decode and multi-token prefill enabled on the previously qualified x86 configuration. Test them first on the phone. The ARM decode kernels, ARM prefill kernels and L1 panel sizing now have separate switches. None is enabled by default. No physical device appeared in ADB, so the Snapdragon baseline, operating temperature, sustained throughput and hardware counters are open.

## What the comparisons mean

A release benchmark build uses one disabled optimization per fresh process. The control has every tested optimization enabled. Each model had nine rotated rounds with each case occupying every position once. A separate profiling run per case checked score hashes and pool size. The 162 timed short-prompt processes used no profiling. The WSL CPU had two requested workers including the caller, context 256, batch 32, prompt "The board voted to" and 12 generated tokens. Memory-resident execution was required. All cases matched their model's control output and prefill and decode score hashes in the profiling pass. Each timing sample also matched the control text, lengths and model digest. This is an ML2 comparison with itself. The [separate reference check](measurements/ablation/reference.json) compares the optimized llama.cpp runner with ML2 in SmolLM2 compatibility mode.

Values are medians with one feature disabled, then enabled. Wins count how often the enabled build was better in the same round. Each comparison uses the same control. A small difference in either direction with mixed wins is inconclusive. The rows are not additive. TTFT starts at request entry and excludes open. Open includes file verification and tokenizer construction. Fresh processes share the OS file cache.

| Feature | Metric | [SmolLM2 135M](measurements/ablation/smol.json) off to on | Wins | [LFM2.5 1.2B](measurements/ablation/lfm.json) off to on | Wins |
|---|---|---:|---:|---:|---:|
| Split decode | Decode tokens/s | 60.15 to 79.49 | 9/9 | 12.41 to 21.84 | 9/9 |
| Multi-token prefill | TTFT ms | 42.20 to 27.56 | 9/9 | 140.03 to 115.26 | 9/9 |
| Direct resident read | Open ms | 129.33 to 124.28 | 8/9 | 799.16 to 748.42 | 7/9 |
| Tokenizer byte table and merge buffer | Open ms | 141.61 to 124.28 | 8/9 | 752.10 to 748.42 | 5/9 |
| Cached memory sample | Request ms | 163.96 to 166.75 | 3/9 | 633.56 to 618.50 | 6/9 |
| Attention output reuse | Request ms | 165.42 to 166.75 | 3/9 | 620.82 to 618.50 | 5/9 |
| Shared Q/K/V packing | Request ms | 172.33 to 166.75 | 6/9 | 653.44 to 618.50 | 9/9 |
| Rotary table reuse | Request ms | 170.32 to 166.75 | 7/9 | 642.46 to 618.50 | 7/9 |

The strongest repeatable effects were split decode and multi-token prefill. These were already included in the previous optimized baseline. This study isolates their contributions. It does not claim a further release-to-release gain. The measurements do not establish a consistent latency benefit for the two allocation and telemetry changes. The direct-read control uses the rotating buffered verification path with the same retention budget. Both paths calculate the full SHA and page digests.

## Longer prompt and correctness

In the [2,074-token SmolLM2 trial](measurements/ablation/long.json), parallel attention raised median decode throughput from 30.79 to 31.21 tokens/s. Each configuration won one round. With only eight generated tokens and two rounds, the effect is inconclusive. Prefill took about 20 seconds before the first token. The decode-only comparison cannot explain that latency or qualify 8K performance.

The [release suite](measurements/ablation/checks.txt) passed 86 tests. The Android benchmark driver passed 10 offline tests. All 18 SmolLM2 comparisons against llama.cpp passed the reference script's parity checks. On [emulated ARM64 Linux](measurements/ablation/qemu-smol.json), SmolLM2 generated identical text and score hashes with the three options disabled, each enabled separately and all enabled together. Emulation checks correctness only. The reported cache size is not a phone measurement. Both normal and benchmark Android ARM64 builds cross-compiled successfully.

## Reproduction

The benchmark feature compiles the alternative paths into a separate executable. The normal CLI rejects ML2_DISABLE. The benchmark binary rejects unknown names. Use separate output directories to keep them apart.

~~~sh
cargo build --release --locked -p ml2 --features ablation --target-dir target/ablation
bench=target/ablation/release/ml2
python3 -B scripts/phase-bench.py "$ML2_SMOL" --ml2 "$bench" --runs 9
python3 -B scripts/phase-bench.py "$ML2_LFM" --ml2 "$bench" --runs 9
python3 -B scripts/phase-bench.py "$ML2_SMOL" --ml2 "$bench" --long --runs 2 --tokens 8
bash scripts/android-arm64.sh
bash scripts/android-arm64.sh --ablation
~~~

The Android builds use target/aarch64-linux-android/release/ml2 and target/ablation/aarch64-linux-android/release/ml2 by default. The verified copies in the shared workspace are named ml2 and ml2-ablation in target/aarch64-linux-android/release. See [binary hashes](measurements/ablation/binaries.sha256).

## Snapdragon protocol

Use the guarded harness with absolute paths to the model and executables on a single authorized device. It checks battery temperature and stops at 42 degrees Celsius or on invalid readings. It rejects output differences, changed thread budgets and early ends. A separate --profile run checks score hashes and worker counters. Use an optimized ARM llama.cpp control in the companion ml-engine CLI format.

~~~sh
python3 scripts/android-bench.py --serial "$SERIAL" --ml2 "$DEVICE_ML2" --reference "$DEVICE_REF" --model "$DEVICE_MODEL" --prompt "The board voted to" --threads 2 --tokens 12 --ablate-arm
python3 scripts/android-bench.py --serial "$SERIAL" --ml2 "$DEVICE_ABLATION" --reference "$DEVICE_REF" --model "$DEVICE_MODEL" --prompt "The board voted to" --threads 2 --tokens 12 --isolate qkv
~~~

The ARM matrix rotates all four split and multi-token combinations, three individual ARM options on top of split and multi-token, all ARM options together, and the reference. The CLI acknowledges the requested flags. The benchmark suppresses cache sizing conclusions when L1 information is missing or changes. ML2_ARM_DECODE, ML2_ARM_GEMM and ML2_ARM_CACHE accept 0 or 1, overriding ML2_ARM_TILES individually. Configured flags do not prove that an instruction ran. Compatible features, quantization formats and matrix shapes remain necessary. The [QEMU test log](measurements/ablation/qemu-tests.log) covers 26 tensor tests across three CPU profiles and four independent decode/GEMM settings, with the legacy flag enabled to exercise overrides.

For individual runtime comparisons use --isolate with resident, tokenizer, memory, scratch, qkv, rope or attention. The attention case needs more than 2,048 prompt tokens and at least two threads. Keep the same thread count, temperature range and workload across comparisons. The [release checks](measurements/ablation/checks.txt) include the feature-specific loader and tokenizer tests.

