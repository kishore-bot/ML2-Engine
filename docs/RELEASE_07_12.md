# Phases 07-12 release review

> Historical record. The Vulkan implementation was removed. See [current Snapdragon backends](../native/README.md) for the replacement and outstanding checks.

## Five-run CPU comparison

WSL x86-64, two requested CPU threads, greedy 16-token completion of "The board voted to", context 256. Order rotated across fresh processes. Both ML2 switches were explicitly enabled throughout. Numbers are median tokens per second after the first token. Each case matched output bytes, lengths and prompt token counts across every executable. See the linked raw files for executable hashes, load and request timings, process CPU time and peak RSS.

| Case | Phase 06 release | Current release | Release, spin 4096 | ThinLTO + PGO, spin 4096 | llama.cpp CPU |
|---|---:|---:|---:|---:|---:|
| [SmolLM2 135M, batch 1](measurements/q5/SMOL-release.json) | 62.10 | 71.84 | 88.38 | 80.65 | 145.03 |
| [LFM2.5 1.2B, batch 32](measurements/q5/LFM-release.json) | 19.97 | 20.71 | 22.19 | 22.02 | 30.08 |

The release and tuned builds have different costs. On SmolLM2, enabling bounded waits lowered median process wall time from 416 to 375 ms and raised process CPU time from 560 to 610 ms. On LFM the corresponding times changed from 1763 to 1686 ms and 2867 to 2905 ms. Keep spinning opt-in, especially on phones. Short host trials cannot predict sustained Android speed.

## 07-09. Compute, memory and numerical behavior

- Four adjacent Q5_0 rows share Q8 activation loads and FP16 scale conversion in the AVX2/FMA/F16C kernel. A tail uses single-row evaluation. The serial reader now uses the same row dispatch. On capable x86 hosts the normal CLI and Session::open enable multi-token processing and split decode when more than one thread is requested. Explicit kernel settings remain available. ML2_SPLIT_DECODE=0 and ML2_MULTI_TOKEN=0 disable those choices.
- ML2_REPACK_MIB limits additional CPU Q5_0 panel payload. The default is zero. The first use expands four-row panels from verified resident weights. Trimming and pressure release them. Forced streaming bypasses them. Metadata is separate from the payload ceiling. In the [initial comparison](measurements/q5/cold.json) a 128 MiB budget raised SmolLM2 decode from 79.4 to 85.0 tokens/s, increased RSS about 84 MiB and increased process wall time from 377 to 491 ms. A short request should avoid that conversion.
- The [standalone probe](../experiments/reference/batch.cpp) uses the local llama.cpp API. With extra CPU buffer types disabled, token 10 stayed 9966 at all six prompt batch sizes. With them enabled it changed to 2983 at batch 4 and above. The sibling ggml repack.cpp switches to grouped activation packing and matrix multiplication at four rows. Its log identified Q4_K feed-forward down matrices. All ML2 paths kept the same visible output. [Reference results](measurements/q5/reference.txt) include top-two margins. The finding isolates a batch-sensitive reference path. Exact agreement with optimized llama.cpp at batch 32 remains open. The reference in the speed table keeps its normal optimizations.

## 10-12. Hardware execution

- [ARM release tests](measurements/q5/arm.txt) covered 20 tensor tests on each QEMU CPU. ARM Q4_K and Q5_K dispatch to I8MM USDOT, DOTPROD SDOT or widening NEON. Tensor tests include scalar checks. The Android binary contains both USDOT and SDOT. Emulation checks correctness and does not establish silicon speed.
- ML2_PIN_WORKERS=1 opts into ranked affinity on recognized Android Snapdragon models including SM7635. The pool uses eligible CPU IDs and clock limits, reserves the highest-ranked core from explicit worker assignments and respects the governor's pool width. Unknown topology falls back to the existing policy. The caller remains OS-scheduled. ML2_PROFILE=1 reports pool width and successful affinity restrictions. The 3a Pro was absent from ADB, so actual mask selection and sustained thermals remain unverified.
- The optional retired Vulkan adapter exposes ml2_vulkan_parity::session::attach. A dedicated thread owns the device and persistent Q5 plans. The decoder checks every score against CPU on first use of a matrix and rejects nonfinite output on subsequent calls. A detected error detaches the accelerator before updating the destination. Trim also detaches it. The regular CLI stays CPU-only. This is mixed Q5 execution with one synchronous submission per eligible operation. Other layers and KV remain on CPU.
- [Software Vulkan](measurements/q5/vulkan.txt) matched CPU text and prefill/decode score hashes on two generations. Each made 1162 GPU-path calls. All 166 initial uploads were reused with 54,322,392 buffer bytes. Warm software time was 691 ms versus 113 ms CPU. No Adreno throughput claim follows.

## What still costs time

The [one-worker](measurements/q5/SMOL-1.json) and [two-worker](measurements/q5/SMOL-2.json) comparisons before the final caller wait change put ML2 at 62.1 and 73.1 tokens/s versus 92.6 and 151.0 for llama.cpp. A gap exists even without peer synchronization. The [isolated caller wait comparison](measurements/q5/spin.json) reduced voluntary context switches from 1104 to 424 at the same 4096-worker spin bound. The final two-thread trial still recorded 540 switches on SmolLM2 versus 20 for llama.cpp. Counts include the entire process. The evidence supports further work on graph-level dispatch and small-matrix execution. It does not establish that synchronization accounts for the entire difference. No unsafe fast-math setting was enabled.

## Reproduction

Use the README variables, a saved phase 06 binary as PRIOR, the fixed CPU Ml Engine runner as REFERENCE and the compiler study PGO binary. Build a new PGO executable using scripts/compiler-study.sh when changing compiler or target.

~~~sh
cargo build --locked --release
ML2_SPIN=4096 cargo test --locked --release --workspace --all-features -- --include-ignored --test-threads=1
python3 scripts/release-check.py --model "$ML2_SMOL" --batch 1 --previous "$PRIOR" --reference "$REFERENCE" --release target/release/ml2 --pgo target/compiler-study/pgo
python3 scripts/release-check.py --model "$ML2_LFM" --batch 32 --previous "$PRIOR" --reference "$REFERENCE" --release target/release/ml2 --pgo target/compiler-study/pgo
python3 scripts/q5-bench.py --model "$ML2_SMOL" --ml2 target/release/ml2 --baseline "$PRIOR" --reference "$REFERENCE"
~~~

For the reference-only batch diagnostic, set LLAMA to the vendored llama.cpp source and LIB to the matching static archive directory. These dependencies are outside the ML2 workspace.

~~~sh
g++ -O3 -std=c++20 -I"$LLAMA/include" -I"$LLAMA/ggml/include" experiments/reference/batch.cpp -L"$LIB" -lllama -lggml -lggml-cpu -lggml-base -ldl -pthread -o target/batch-reference
target/batch-reference "$ML2_SMOL"
~~~
