# Decoder optimization review against 440c9ce

Three independent reviews covered model loading and tokenization, normalization and attention, and CPU worker scheduling. A second pass checked the proposed changes against model vocabularies, arithmetic order, and the existing worker pool. A final review added regression cases for a missing byte between two mergeable tokens and for serial decode with large resident weights.

## Changes

- **Vocabulary.** Decoded pieces share a byte buffer with 32-bit offsets. Single bytes use a 256-entry table. Longer and empty keys use a randomized open-addressed index with linear probing, at most two-thirds occupancy and full byte comparisons. Duplicate spellings resolve to the last ID. Merge ranks retain the first occurrence. Skipped bytes still block adjacent merges. The tokenizer ablation compares the character mapping and merge allocations using the same storage. Use the earlier binary to compare storage.
- **RMSNorm.** Both block normalization passes read the residual and write directly into the existing destination. The ordered sum and multiplication order are unchanged. The activation copy counter measures explicit staging copies. It excludes reads and writes needed for computation.
- **Q/K/V scheduling.** Set `ML2_QKV_JOBS=1` to try one job for three projections sharing one packed activation. This requires a single decode token, split decode, multiple CPU workers, full residency, compatible activation layouts and at least 512 KiB per projection. Panel, repack and independent Q/K/V paths are excluded. Row boundaries stay the same. The original implementation allocated up to 24 task descriptors per thread. The follow-up below removes that allocation. The profile counts triples in `fused_qkv_calls` and attributes mixed-format kernel time to `mixed_qkv_kernel_ms`.

The first revision implemented these changes in safe Rust. Introducing a native language boundary would leave the duplicate storage, copies and worker notifications in place. The existing quantized kernels still handle arithmetic.

## Host evidence

Intel i7-11800H under WSL, release build, resident weights, four threads, batch limit 32, eight generated tokens. Three fresh processes per variant, rotating launch order. Values are medians. The model files use different storage paths, including a Windows mount for Qwen. Compare columns within each row. File caches were not flushed.

| Model | Parse ms, before → default | Whole load ms, before → default | Peak RSS KiB, before → default | Decode ms, before → default |
| --- | ---: | ---: | ---: | ---: |
| SmolLM2 135M | 25.73 → 19.57 | 125.73 → 118.97 | 118,472 → 112,112 | 75.55 → 76.04 |
| LFM2.5 1.2B | 35.10 → 25.84 | 666.97 → 664.59 | 735,964 → 725,188 | 215.89 → 231.09 |
| Qwen3 1.7B | 86.51 → 53.95 | 4,821.22 → 4,668.62 | 1,122,356 → 1,099,268 | 334.00 → 323.96 |

Parsing improved across these samples. Overall decode timing varied, including a slower LFM default. Three runs are insufficient to establish a sustained throughput change.

| Model | Decode worker jobs, default → combined | Q/K/V ms, default → combined | Total decode ms, default → combined |
| --- | ---: | ---: | ---: |
| LFM2.5 1.2B | 539 → 455 | 13.65 → 8.51 | 231.09 → 216.85 |
| Qwen3 1.7B | 1,183 → 791 | 64.81 → 47.05 | 323.96 → 330.55 |

Each eligible triple saved two jobs. SmolLM2 falls below the size threshold. Combined scheduling stays off by default pending sustained measurements on the target phone.

All compared variants agreed on prompt IDs, generated IDs, output bytes, prefill and decode logits hashes. Additional checks covered two-thread Unicode chat and three teacher-forced steps per model. At 512 positions with FP16 KV, SmolLM2 produced identical bytes for all 49,152 final scores on the baseline, normalization-only and full builds. Explicit activation copies fell from 70,815,744 to 1,179,648 bytes. The score SHA-256 was `7dcfffeb88c38249ccbc60ea6bff13b5ab19ac596996bc308fb45dae2974fcf4`.

## Reproduction

Build each revision with `cargo build --release --locked -p ml2 -p ml2-decoder --bins --examples`. Keep separate executables for the baseline and candidate. The comparison reads the prompt from stdin and writes JSON containing binary and model hashes, medians and individual trials. Use `--qkv` only when both builds support combined scheduling, starting with `84ee464`. For older baselines omit this flag.

```sh
printf '%s' 'The board voted to' | python3 scripts/compare-hotpaths.py "$before" "$after" "$ML2_SMOL"
for model in "$ML2_LFM" "$ML2_QWEN"; do
  printf '%s' 'The board voted to' | python3 scripts/compare-hotpaths.py "$before" "$after" "$model" --qkv
done
printf '%s' 'The board voted to' | python3 scripts/replay.py "$before" "$ML2_QWEN" \
  --candidate "$after" --batch 1 --threads 4 --tokens 3 --require-exact \
  --set ML2_QKV_JOBS=1 --set ML2_SPLIT_DECODE=1
ML2_ATTN_REUSE=1 ML2_ATTN_TILED=0 ML2_KV_BITS=16 \
  target/release/examples/long_context "$ML2_SMOL" 512 cold 1073741824 > scores.bin
```

## Follow-up against be6f343

The worker pool now computes Q/K/V stripe ownership from three cumulative counts. Batched projections borrow one stripe from each token on demand. For example, 32 tokens and 32 stripes previously required a heap table with 1,024 mutable slices (16 KiB on ARM64). The new code holds one range descriptor per token and a bounded array of slices per active worker on the stack. This removes the per-projection task tables. KV precision and the allocation of model weights are unchanged.

The [worker pool](../crates/ml2-decoder/src/profiles/pool.rs) uses a scoped raw slice for each exclusive range. Its safety depends on disjoint claims and joining all workers before release. Tests cover static and dynamic scheduling, batch claims, empty matrices, unequal tails, invalid shapes and reuse after an error. The grouped worker test passed under Miri. The optional combined path still requires `ML2_QKV_JOBS=1`.

Three rounds of the same comparison used the ascending counting prompt through 32, four CPU threads, batch 32 and eight generated tokens on WSL. All runs matched the committed executable on token IDs, output bytes and prefill/decode logits hashes. These are host medians in milliseconds. TTFT starts after opening the model.

| Model | Prompt tokens | Default TTFT before → after | Default decode before → after | Combined decode after |
| --- | ---: | ---: | ---: | ---: |
| SmolLM2 135M | 125 | 476.84 → 466.81 | 88.52 → 83.49 | Ineligible |
| LFM2.5 1.2B | 103 | 1,385.23 → 1,280.82 | 235.54 → 225.03 | 213.04 |
| Qwen3 1.7B | 125 | 2,275.71 → 2,287.00 | 357.03 → 369.90 | 371.32 |

Qwen decode was slower in these samples. Combined scheduling still cut Qwen worker jobs from 1,183 to 791. Time the complete request on the target phone before drawing a conclusion about speed.

## Four-way scheduling recheck

The [comparison script](../scripts/compare-hotpaths.py) rotates the starting configuration and checks parity across both binaries with scheduling disabled and enabled. It verifies each build saves exactly two dispatches per eligible triple. The combined candidate keeps its earlier JSON key `combined`. The baseline uses `before_combined`.

Four fresh-process rounds on Qwen3 used the same binaries and counting prompt as the earlier three-round trial. These are WSL medians in milliseconds.

| Build | Default decode | Combined decode | Default Q/K/V | Combined Q/K/V |
| --- | ---: | ---: | ---: | ---: |
| be6f343 | 374.35 | 341.87 | 69.30 | 46.23 |
| Worker pool changes | 364.78 | 344.74 | 67.47 | 46.02 |

Both builds went from 1,183 jobs to 791. The earlier default slowdown of 3.6% reversed direction. Individual default trials ranged from 367.27 to 392.68 ms on the baseline and 355.62 to 380.48 ms on the candidate. These overlapping ranges leave the scheduling benefit uncertain. Keep combined scheduling opt-in.

## Verified startup and cache reuse

The [GGUF reader](../crates/ml2-tensor/src/gguf.rs) now builds one borrowed metadata and array index per open. The tokenizer reads each requested array from its indexed slice. A header-only comparison on Qwen reduced median parsing from 53.75 to 51.30 ms in four rounds, while total load varied from 4.66 to 4.72 seconds.

For a fully admitted model larger than 1 MiB with at least three CPU threads, the [loader](../crates/ml2-decoder/src/profiles/verify.rs) overlaps reads into the final weight buffer with two ordered verification passes. Each queue holds one pending 1 MiB slice. Cancellation, a short read or a worker failure prevents publication. Every open still checks the whole checkpoint and derives the integrity hash for every 64 KiB page from the same bytes. Smaller thread budgets and streaming retain their existing paths.

Exact-prefix replay retains at most one batch of empty FP16 page buffers, rounded to whole pages, within the existing context allocation. Rewinding clears their lengths. Only the new suffix can become visible. Compressed KV still rejects rewind. The three-position window applies to LFM short convolution. Full causal attention still includes all preceding positions.

### Default build compared with the worker pool build

Three alternating rounds on the same WSL host used four threads, batch 32 and eight generated tokens. Both executables used Rust math and separate Q/K/V jobs. The baseline includes the worker pool changes above. All three models agreed on tokens, output bytes and prefill and decode logit hashes. File caches stayed warm between launches. Qwen was on a Windows mount. Each column gives median milliseconds.

| Model | Load before | Load after | Decode before | Decode after |
| --- | ---: | ---: | ---: | ---: |
| SmolLM2 135M | 127.26 | 84.16 | 86.81 | 95.65 |
| LFM2.5 1.2B | 785.32 | 518.97 | 232.65 | 234.62 |
| Qwen3 1.7B | 4,533.27 | 4,038.19 | 369.92 | 379.30 |

The load improvement also appeared in the earlier isolated loader trial. Decode was slower in all three short comparisons. A longer SmolLM2 check with ten rounds and 16 generated tokens gave 199.08 ms before and 186.32 ms after, with identical peak RSS medians of 114,690 KiB. The workload changed, and these samples do not establish a sustained decode speedup.

Reproduce the counting prompt, including its final comma and no trailing newline. Use the two binaries from the same comparison. Add `--qkv --rounds 4` for the scheduling experiment on eligible models.

```sh
python3 -c 'print("Counting in ascending order: " + ", ".join(map(str, range(1, 33))) + ",", end="")' |
  python3 scripts/compare-hotpaths.py "$before" "$after" "$ML2_QWEN"
```

## Native math experiment

The [physical SM7635 comparison](SM7635_CROSSOVER.md) separates the cost of C23 normalization and convolution from two C++ projection kernels. The earlier table below measures WSL. Use phone results for deployment decisions.

| Android helper switch | Features | Work moved across the Rust boundary |
| --- | --- | --- |
| No switch | Default | Rust CPU kernels |
| `--native-math` | `native-math` | C23 RMSNorm and LFM three-position convolution |
| `--native-q4` | `native-q4` | C++ Q4_K four-token prompt projection only |
| `--native-q6` | `native-math,native-q6` | C23 plus C++ Q6_K single-token projection |
| `--native-all` | `native-math,native-q6,native-q4` | All three features |

Run `bash scripts/android-arm64.sh --native-all` to build the CLI and the static connector library under `target/native-all/aarch64-linux-android/release`. Each native switch has a separate output directory. Cargo features are also selectable independently on the CLI or FFI. The NDK r30 build uses Clang 21 with `-std=c23` and `-std=c++26`. The latter selects [Clang's developing C++26 support](https://clang.llvm.org/cxx_status.html), with `__cplusplus=202400L` on the tested toolchain. The projection code uses no exceptions, RTTI or C++ runtime library.

### Why projections

In one four-thread Qwen3 phone profile, projection work accounted for 5,168 ms of 6,089 ms in decode. Normalization took 18.54 ms. The C23 work alone has little scope to improve this decode. The [Q6_K kernel](../crates/ml2-tensor/src/quant/arm/q6.cpp) combines low nibbles and high bits in registers, reuses packed activation sums for centering and retains the original lane reduction order. The [Q4_K kernel](../crates/ml2-tensor/src/quant/arm/q4.cpp) unpacks a group once for four prompt tokens. It uses pairwise integer reductions followed by one FP32 lane per token. Neither needs a second copy of the model.

The [Rust dispatcher](../crates/ml2-tensor/src/quant/packed.rs) owns allocations, width checks, feature detection, tail handling and finite-result checks. C++ sees only borrowed bytes and fixed-size results. Compile-time assertions cover the packed block's stride and field offsets. Only the Android and emulated Linux ARM64 builds compile these C++ files. A core without DOTPROD keeps the existing fallback. `ML2_ARM_REFERENCE=1` bypasses the C++ kernels. Check `cpp_q4_sdot` and `cpp_q6_sdot` in the per-phase profile before attributing a timing change to them.

### C23 measurements on the host

Build the optional C23 kernels with `cargo build --locked --release -p ml2 --features native-math` or `bash scripts/android-arm64.sh --native-math` for Android ARM64. The Android helper places the experimental executable under `native-math/aarch64-linux-android/release/ml2` in the target directory. The same feature is available on `ml2-ffi`. Default builds retain Rust math. The cross-emulated Linux ARM64 feature build uses Clang and llvm-ar.

The [C kernels](../crates/ml2-decoder/src/profiles/kernels.c) preserve RMSNorm's ordered double sum of float squares and the two explicit fused multiply-adds in LFM convolution. The ARM loop uses a three-way NEON load for kernel coefficients. The [Rust boundary](../crates/ml2-decoder/src/profiles/kernels.rs) validates shapes. Tests compare output and both history rows bitwise through nine steps, including partial vectors. The emitted Android convolution contains LD3 and FMLA instructions.

Separate three-round WSL comparisons used identical loader and cache changes in both builds. All generated IDs, output bytes and scored logit hashes matched. Times are medians in milliseconds. Normalization includes prefill and decode.

| Model | Rust normalization | C normalization | Rust decode | C decode |
| --- | ---: | ---: | ---: | ---: |
| SmolLM2 135M | 6.56 | 6.34 | 100.72 | 97.66 |
| LFM2.5 1.2B | 9.94 | 9.70 | 234.44 | 221.40 |
| Qwen3 1.7B | 21.07 | 21.22 | 380.20 | 377.81 |

These host comparisons exercise the portable C path. Only LFM uses the convolution kernel. The separate phone run found no consistent decode advantage from C alone.

## Next measurements

Repeat paired runs with the [ARM scheduling harness](PHASE_61.md) and [thermal controls](PHASE_63.md) before changing device defaults. Check prefill and decode separately, including small and large core placement. For long prompts, profile shared gate/up packing and attention query tile sizes on the phone.
