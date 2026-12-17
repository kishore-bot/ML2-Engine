# Decoder optimization review against 440c9ce

Three independent reviews covered model loading and tokenization, normalization and attention, and CPU worker scheduling. A second pass checked the proposed changes against model vocabularies, arithmetic order, and the existing worker pool. A final review added regression cases for a missing byte between two mergeable tokens and for serial decode with large resident weights.

## Changes

- **Vocabulary.** Decoded pieces share a byte buffer with 32-bit offsets. Single bytes use a 256-entry table. Longer and empty keys use a randomized open-addressed index with linear probing, at most two-thirds occupancy and full byte comparisons. Duplicate spellings resolve to the last ID. Merge ranks retain the first occurrence. Skipped bytes still block adjacent merges. The tokenizer ablation compares the character mapping and merge allocations using the same storage. Use the earlier binary to compare storage.
- **RMSNorm.** Both block normalization passes read the residual and write directly into the existing destination. The ordered sum and multiplication order are unchanged. The activation copy counter measures explicit staging copies. It excludes reads and writes needed for computation.
- **Q/K/V scheduling.** Set `ML2_QKV_JOBS=1` to try one job for three projections sharing one packed activation. This requires a single decode token, split decode, multiple CPU workers, full residency, compatible activation layouts and at least 512 KiB per projection. Accelerator, panel, repack and independent Q/K/V paths are excluded. Row boundaries stay the same. Each eligible call allocates a task list of at most 24 entries per thread. The profile counts triples in `fused_qkv_calls` and attributes mixed-format kernel time to `mixed_qkv_kernel_ms`.

All three changes use safe Rust. Introducing a native language boundary would leave the duplicate storage, copies and worker notifications in place. The existing quantized kernels still handle arithmetic.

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

Build each revision with `cargo build --release --locked -p ml2 -p ml2-decoder --bins --examples`. Keep separate executables for the baseline and candidate. The comparison reads the prompt from stdin and writes JSON containing binary and model hashes, medians and individual trials.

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

## Next measurements

Repeat paired runs with the [ARM scheduling harness](PHASE_61.md) and [thermal controls](PHASE_63.md) before changing device defaults. Check prefill and decode separately, including small and large core placement. For long prompts, profile shared gate/up packing and attention query tile sizes on the phone. For startup, isolate repeated GGUF metadata scans from file reads and verification. Keep verification intact.
