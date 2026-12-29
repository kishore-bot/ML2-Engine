# Dead Ends & Silicon-Verified Guardrails

Optimization ideas that looked promising on paper (or work on desktop/data-center
GPUs) but regressed or stalled on real mobile SoCs. Log every failed lever with
exact hardware, numbers, and root cause before retrying it.

## 1. Two-pass `4×8` SMMLA tile for `Q4_0` / `Q8_0` prefill (SM7675)

- **Tested on:** Xiaomi Pad 7 (`SM7675`: 1× Cortex-X4, 4× Cortex-A720, 3× Cortex-A520, Adreno 732, Android 16), `r7.gguf` (Qwen3 1.7B `Q4_0`), 4 threads, `p_full.txt` (343 tokens).
- **Result:**
  - Variant 1 (`wide_batch4_4x8`, in-register nibble unpack inside every token pair): **+2% to +5% slower** prefill (`2.37–2.47 s` warm vs `2.30–2.36 s` baseline `8×4`).
  - Variant 2 (one-time `expand` + two-pass `4×8`): **slower still** (`2.43–2.47 s` warm, `2.26 s` cold vs `1.95 s` baseline cold).
  - Variant 3 (one-time `expand` + **single-pass `8×4`**): **matched baseline prefill** (`4.305 s` vs `4.293 s` on 719 tokens, within 0.3%) while keeping full GPU decode speedup (`34.7–35.0 tok/s`).
- **Root cause:** Splitting 8 rows into two `4×8` passes doubled `groups`/`x` memory loads and halved FP16 scale reuse. In-register unpacking per token pair repeated `vshlq`/`vandq` instructions unnecessarily.
- **Rule:** Keep single-pass `8×4` with one-time `expand` for `tokens.len() >= 2`; keep `wide_batch4` only when `tokens.len() == 1`.

## 2. Redundant per-block 64-bit weight pointers in Adreno `Q4_0`/`Q8`/`Q8Top` shader

- **Found in:** `crates/ml2-compute/src/kernel/a8xx/rows.rs`.
- **Cost:** Storing `2 * blocks` pointer dwords (`160` words at `blocks = 80`) filled the 1024-word constant file early and forced Qwen3 1.7B `ffn_down` (`6144` cols = `192` blocks) into **3 slices (`80 + 80 + 32`)** with 2 extra barriers and 2 extra DRAM spill/resume round-trips per layer per token.
- **Fix:** Switched small formats to a single 64-bit base pointer inside a 16-word header, advancing `ROW`/`SCALE_ROW` in parallel with ALU execution. Raises `max_blocks` from `80 → 96`, cutting `ffn_down` to **2 slices (`96 + 96`)**.

## 3. Predictive prefetch during active CPU decode on shared DRAM

- **Source:** Cross-engine guardrail (`dialectmaterial/extensa` `docs/DEAD_ENDS.md`), amplified on mobile SoCs where CPU and GPU share one unified LPDDR5X controller.
- **Cost:** −25% to −45% decode regression when concurrent DMA/prefetch steals DRAM bandwidth from active quantized decode threads.
- **Rule:** Only prefetch or promote weights during idle DRAM windows (e.g., before decode starts or between requests), never concurrently with saturated CPU decode.

## 4. Overlapping small memory-bound glue kernels with heavy GEMMs under power caps

- **Source:** Cross-engine guardrail (`dialectmaterial/extensa` `docs/DEAD_ENDS.md`), directly relevant to passively cooled phones/tablets.
- **Cost:** Extra memory-subsystem power draw pushes the SoC boost governor into lower clock bins, slowing down the primary compute kernel more than overlap saves.
- **Rule:** Fuse producer-consumer ops or serialize small norms/quants around heavy prefill batches instead of launching concurrent secondary streams.
