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

## 5. Learning the cost of guess-ahead passes from real replies

- **Tested on:** Xiaomi Pad 7 (`SM7675`), 30 December 2026, 300-token replies, 4 threads, three runs each in turn, GPU share and threads fixed.
- **Idea:** the built-in cost table was 12% too low for Qwen3 1.7B Q4_0 and about 40% too high for long passes of Qwen3 0.6B Q8_0. A moving average of real step and pass times corrected it during the reply.
- **Result:** the same text, but slower. JSON-like text 50.6 to 48.0 tok/s (1.7B) and 109.8 to 107.2 (0.6B), repeated text 49.1 to 48.4 and 233.6 to 231.7, normal text unchanged within 1%.
- **Likely cause:** the acceptance estimates are cautious on purpose, and the low costs make up for that. Correcting only one of the two stops passes that would have paid. An earlier attempt with costs fitted to the GPU step lost 9% on repeated text.
- **Rule:** do not change the costs without fitting the acceptance estimates at the same time.

## 6. Prompt batches of 96 instead of 48

- **Tested on:** Xiaomi Pad 7, 30 December 2026, 706 to 719-token prompts, 5 threads, three runs each in turn.
- **Result:** Qwen3 1.7B Q4_0 183.9 and 184.2 tok/s, Qwen3 0.6B Q8_0 453 and 464, the same model without I8MM 359 and 351. No setting wins by more than the runs differ, and cancelling during a prompt takes twice as long.
- **Rule:** keep 48. Try again only on a chip with much slower memory.

## 7. L1d `K_PANEL` blocking & manual FP16 scale pre-load in `Q4_0`/`Q8_0` `wide_batch` (SM7675)

- **Tested on:** Xiaomi Pad 7 (`SM7675`), 30 December 2026, `r7.gguf` (Qwen3 1.7B `Q4_0`), `p_full.txt` (343 tok, 4t) and `p_long.txt` (719 tok, 5t, CPU).
- **Result:**
  - `wide_batch_into` (manual scale load/convert ahead of `SMMLA`) + `K_PANEL = 64`: tied baseline (`NEW6` `2.342 s / 4.091 s` vs `NEW5` `2.341 s / 4.088 s` R2 on 343 tok).
  - Alternating 3-round confirmation `K_PANEL = 192` (no panel) vs `32` (`p_long.txt`, 719 tok, 5t): `192` won R1 (`3.966` vs `4.263 s`) and R2 (`4.280` vs `4.791 s`), `32` won R3 (`4.668` vs `5.066 s`); mean `4.437 s` (`192`) vs `4.574 s` (`32`).
- **Root cause:** Initial non-alternating sweep favored `32` only because `192` ran last (warmest). Once alternated, Cortex-X4/A720's out-of-order engine and large private L2 already hide the 79.8 KB `Wide8 + TokenBlock` working set and scale loads, while panel splitting adds transpose/load/store overhead.
- **Rule:** keep unblocked `wide_batch` (`8×4`, single-pass) without `K_PANEL` splitting; real cold-prefill wins require skipping work (`RadixCache`) or Hexagon NPU prefill (`SplitLM`/`TileWeave`).
