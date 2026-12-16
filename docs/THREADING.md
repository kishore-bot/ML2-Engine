# CPU and streaming review

The prior [LFM profile](measurements/LFM.profile) attributed 301.6 ms of decode to Q4_K and 110.1 ms to Q6_K out of 432.8 ms of projections, including worker coordination. Measured reader wait was zero with resident weights. The file loader separately computes a full checkpoint SHA-256 and a SHA-256 per page. These protect checkpoint identity and subsequent tile reads. Only the latter checks are skipped on resident accesses.

## Changes

- The [ggml x86 implementation](https://github.com/ggml-org/llama.cpp/blob/master/ggml/src/ggml-cpu/arch/x86/quants.c) uses specialized packed integer operations. ML2 now unpacks Q4_K scales and minima with vector masks and shuffles and uses vector scale handling for Q6_K. The AVX2 dispatch retains the per-lane floating point order and scalar fallback. See [Rust CPU feature detection](https://doc.rust-lang.org/std/arch/index.html).
- [ggml CPU scheduling](https://github.com/ggml-org/llama.cpp/blob/master/ggml/src/ggml-cpu/ggml-cpu.c) partitions matrix products into chunks. ML2 keeps persistent workers and an atomic next-chunk index. Single-token jobs now borrow disjoint output slices directly. The subsequent [compiler study](COMPILER_STUDY.md) removed the mutex slots. The split output head reuses a score buffer across steps and releases it at request drop.
- Verification overlaps ordered whole-file hashing with page hashing on a [scoped helper thread](https://doc.rust-lang.org/std/thread/fn.scope.html) when the CPU budget allows two workers. Two 1 MiB blocks bound temporary payload storage. One-thread configurations use serial hashing.
- The optional [Tokio bounded channel](https://docs.rs/tokio/latest/tokio/sync/mpsc/index.html) links async callers to a [dedicated worker](https://docs.rs/tokio/latest/tokio/task/fn.spawn_blocking.html). Queue admission precedes copying prompt text. A slow consumer stalls the one active sequence once its channel fills. Dropping the response wakes a blocked sender and sets cooperative cancellation. The next compute step checks its budget after delivery. The CPU benchmark excludes this adapter.

## Numerical checks

Both ML2 builds agreed on the 16-token SmolLM2 output and score hashes. The [batch 32 trial](measurements/threading/SMOL-pair.json) diverged from llama.cpp after the ninth generated token. At prompt batches 1, 2 and 3 both engines continued with "employee handbook". At 4, 8 and 32 the reference continued with "policy on". This establishes batch sensitivity for this prompt. The exact operation that changes the reference ranking is unknown. The batch 1 comparison is separate. The failed batch 32 trial stays excluded from speedup claims.

A [threshold trial](measurements/threading/threshold.json) compared waking workers at 512 versus 128 KiB of weight bytes times tokens. Median decode was 59.31 versus 59.10 tokens/s. The 512 KiB threshold stays in place. The next useful measurement is Q5_0 unpack and dot time separate from scheduler waits on SmolLM2. A host result cannot qualify ARM kernels.

## Reproduction

Use the previous release executable as PRIOR and the existing Ml Engine llama.cpp CPU runner as REFERENCE. Both ML2 binaries use split decode and multi-token kernels. Launch order rotates, with five new processes per engine and input. Throughput excludes the first generated token. The reported initialization time includes verification in ML2. Runtime settings and outputs are recorded in each JSON.

~~~sh
python3 scripts/compare.py "$ML2_LFM" --baseline "$PRIOR" --reference "$REFERENCE" --optimized-pair --tokens 16 --runs 5
python3 scripts/compare.py "$ML2_SMOL" --baseline "$PRIOR" --reference "$REFERENCE" --optimized-pair --tokens 16 --runs 5 --batch 1
~~~

## Final WSL medians

| Case | Prior ML2 tokens/s | Current ML2 tokens/s | llama.cpp tokens/s | ML2 load before and after |
|---|---:|---:|---:|---:|
| [LFM2.5 1.2B, batch 32](measurements/threading/LFM-final.json) | 16.27 | 18.57 | 26.28 | 1304 to 953 ms |
| [SmolLM2 135M, batch 1](measurements/threading/SMOL-final.json) | 56.30 | 57.05 | 133.63 | 209 to 161 ms |

Final LFM2.5 throughput improved by 14% in this run. SmolLM2 throughput was nearly flat. Raw trials include process peak RSS, wall time and SHA-256 of visible output. These short runs do not isolate each code change or establish sustained throughput.
