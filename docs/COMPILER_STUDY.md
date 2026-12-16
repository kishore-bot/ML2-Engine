# ML2 phases 01-06 on WSL

## Findings

Two workers, context 256, greedy 16-token continuation of "The board voted to". Both CPU switches were enabled on every ML2 build. Five fresh processes per variant, rotating order, warmed file cache. The compiler training prompt differed from the evaluation prompt. Medians exclude loading and the first token. The previous column uses the saved executable before this pass.

| Checkpoint | Previous | Release | ThinLTO | FatLTO | ThinLTO + PGO | Release + 256 spins | llama.cpp |
|---|---:|---:|---:|---:|---:|---:|---:|
| [SmolLM2 135M, batch 1](measurements/compiler/SMOL.json) | 57.33 | 59.67 | 57.56 | 62.89 | 72.75 | 60.08 | 141.04 |
| [LFM2.5 1.2B, batch 32](measurements/compiler/LFM.json) | 19.75 | 20.51 | 20.40 | 20.21 | 19.97 | 19.54 | 28.54 |

Every timed run matched output bytes, EOS and token counts for its case. Separate profiling runs matched ML2 prefill and decode score hashes across all variants and the previous executable. The [earlier batch-32 discrepancy](THREADING.md) in SmolLM2 remains open. Batch 1 was chosen explicitly to compare matching outputs. No reference logits were captured.

## 01. Where time goes

One separate profiled release request per model yielded these caller wall times during 15 decode steps. These diagnostics are nested in the existing operation timers. Do not sum them with projection time.

| Model | Parallel jobs | Chunks | Publish and notify | Caller work | Retire and join | Logical projection bytes |
|---|---:|---:|---:|---:|---:|---:|
| SmolLM2 | 1125 | 18000 | 14.80 ms | 112.26 ms | 17.88 ms | 1,552,919,040 |
| LFM2.5 | 1395 | 22320 | 21.43 ms | 629.20 ms | 47.76 ms | 10,919,854,080 |

Join includes unfinished work on peers. Dispatch can overlap worker activity. Caller work covers only parallel jobs. Reader wait was zero for resident weights. Logical bytes count one row per projection regardless of cache hits and repeated token panels. These numbers cannot isolate pure synchronization waste or DRAM stall time.

[Linux hardware events](measurements/compiler/counters.json) cover fresh processes including loading and inherited userspace threads. A single 16-token observation on SmolLM2 used 3.82 billion instructions and 2.21 billion cycles in release versus 3.64 billion instructions and 1.89 billion cycles with PGO. On LFM the respective figures were 16.67 and 9.70 billion versus 16.05 and 9.45 billion. The file includes one-token controls. Cache events depend on the virtualized PMU. Miss counts cannot be converted directly to elapsed memory cost.

## 02-03. Compiler choices

Keep release as the portable default. Both LTO profiles inherit release, one codegen unit and panic unwinding. The host PGO script trains ThinLTO on both GGUFs and merges raw data using llvm-profdata. PGO improved SmolLM2 materially in this sample. It did not improve LFM. Keep host profiles separate from future ARM profiles. The limited training corpus and short trials do not establish a universal winner.

## 04-06. Worker and storage changes

Workers can check a padded publication counter for a bounded period after finishing a job. The mutex still protects job lifetime and shutdown. Each worker claims unique disjoint ranges with the existing atomic counter, eliminating the per-chunk mutex array. The unsafe slice construction requires unique indices, checked bounds and completion before the borrow ends. Tests exercise partial chunks, zero-size elements, worker panic recovery and repeated execution. Hot counters have 128-byte alignment. PackedK activation rows have a 64-byte aligned start with dense 324-byte blocks and up to 60 bytes of tail padding per row. The per-row workspace allowance already budgets full FP32 width. No weight format changed. Improvements from these worker and storage changes were measured together.

In a separate four-pair alternating experiment, 4096 spin iterations raised [SmolLM2 PGO](measurements/compiler/SMOL-spin.json) from 78.77 to 83.61 tokens/s, with median process CPU time increasing from 533 to 604 ms. [LFM release](measurements/compiler/LFM-spin.json) rose from 20.33 to 21.56 tokens/s. Compare inside each experiment only. Keep spinning disabled by default until sustained device energy and heat are measured.

## Reproduction

Use Linux, Python 3.11+, the verified GGUF environment variables, a compatible llvm-profdata, a saved prior ML2 executable and the fixed CPU Ml Engine reference. OUT must be a fresh directory without spaces. The locally produced WSL binaries were copied to target/compiler-study. No generated profiles or binaries are required by the default build.

~~~sh
bash scripts/compiler-study.sh "$OUT"
python3 scripts/compiler-bench.py "$OUT" "$ML2_SMOL" --baseline "$PRIOR" --reference "$REFERENCE" --batch 1
python3 scripts/compiler-bench.py "$OUT" "$ML2_LFM" --baseline "$PRIOR" --reference "$REFERENCE" --batch 32
ML2_SPLIT_DECODE=1 ML2_MULTI_TOKEN=1 ML2_BATCH=1 python3 scripts/counters.py "$OUT/pgo" "$ML2_SMOL" complete "The board voted to" 16 2 256
~~~

The hardware counter helper requires x86-64 Linux and permission to monitor child processes. It fails if hardware events are unavailable. The training and benchmark tools are host-only. See [compiler versions](measurements/compiler/toolchain.txt).
