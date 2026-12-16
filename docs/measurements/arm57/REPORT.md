# ML2 and llama.cpp on the Nothing Phone (3a) Pro

**16 December 2026, 13:44:25 to 14:04:25 IST.** Qwen3-1.7B Q4_K_M now runs in ML2 on the Snapdragon 7s Gen 3. It sustained about 10.5 to 11.3 tokens/s during short decoding bursts. Its main weakness was the wait before generation. The most convincing gain from the new ARM code was faster SmolLM2 prompt processing.

## What ran

The 1,200-second window included fresh process startup, model opening, prefill, generation, USB and temperature checks. The same phone ran the local optimized llama.cpp I8MM runner, ML2 with four new controls off, and the same ML2 build with them on. CPU only, four requested threads, batch cap 32, context 1,024, greedy completion. Eight fixed workloads ran nine complete times each with rotating engine order.

There were **72 complete groups and 217 completed requests**. One extra ML2 baseline finished. The watchdog ended the next command at the deadline. Neither member of this incomplete group contributes to paired results. Preflight was separate. Battery temperature started at 31 C, peaked at 36 C and ended at 35 C with USB power connected. Android thermal status was 0 at each group sample. All five staged files and the temporary directory were removed and absence verified.

## Matched comparisons

Each row has nine full-budget pairs with identical normalized output bytes and equal token counts. The table gives medians for **ML2 with all four controls on / llama.cpp**. TTFT starts after model opening. Open plus first is summed within each request. Decode excludes the first token.

| Q4_K_M model and prompt | In / out | TTFT ms | Open + first ms | Decode tokens/s | ML2 faster at decode |
|---|---:|---:|---:|---:|---:|
| Qwen3-1.7B board | 4 / 12 | 1,425 / 329 | 2,521 / 1,886 | 11.25 / 7.65 | 9/9 |
| Qwen3-1.7B counting | 189 / 32 | 6,764 / 3,572 | 7,831 / 5,062 | 10.55 / 10.71 | 3/9 |
| LFM2.5-1.2B board | 5 / 12 | 122 / 126 | 990 / 1,103 | 18.55 / 15.48 | 8/9 |
| SmolLM2-135M board | 4 / 12 | 24 / 59 | 205 / 219 | 61.39 / 18.97 | 9/9 |
| SmolLM2-135M counting | 189 / 32 | 834 / 916 | 993 / 1,113 | 49.88 / 33.12 | 5/9 |

**Qwen's short result needs care.** llama.cpp took 10.77 to 12.09 seconds after load on its first four board requests and 0.175 to 0.329 seconds on its next five. ML2 took 1.38 to 2.41 seconds. On counting, ML2 reached the first token sooner including load in only three of nine pairs. The median difference was 2.77 seconds in llama.cpp's favor. The [time series](run/WINDOWS.md) keeps every slow sample. No scheduling, page-fault or frequency trace identifies the cause. A universal speed ranking would be misleading.

## Did the four optimizations work?

All **72/72 ML2 pairs** matched on text and both prefill and decode score hashes. On SmolLM2 counting the controls reduced median TTFT from 1,592 to 834 ms and improved it in nine of nine pairs. SmolLM2 memo went from 714 to 363 ms. Decode speeds barely changed. On Qwen counting, TTFT went from 6,844 to 6,764 ms. LFM memo went from 1,700 to 1,685 ms. Keep the controls independently switchable. The experiment cannot identify which one caused these effects.

## Why Qwen needs another loading pass

All **55 completed ML2 Qwen requests** reported exactly 1,107,409,472 weight bytes read during the request, one full GGUF. All 90 completed ML2 SmolLM2 and LFM requests reported zero. The [session loader](../../../crates/ml2-decoder/src/profiles/request.rs) caps initial retention at 1 GiB. This Qwen file exceeds it by 33,667,648 bytes. The [verification pass](../../../crates/ml2-decoder/src/profiles/mod.rs) hashes the file with only a prefix retained. When sufficient RAM is available at request admission, [the reader](../../../crates/ml2-decoder/src/profiles/stream.rs) reads the full file again into memory.

That is a confirmed second application read. The OS cache can serve some or all bytes. The counter does not measure flash traffic or the time recoverable by eliminating the read. A persistent session should amortize it. The remaining prompt-length cost requires separate measurement.

## Where answers differed

ML2 and llama.cpp agreed on the visible continuation in **45/72** groups. The other 27 were all nine repeats of the same library memo on each of three models. Each configuration repeated its own answer consistently. The fraction measures agreement on these fixtures. It cannot estimate accuracy on new documents.

| Model | Observation on the 32-token continuation |
|---|---|
| Qwen3-1.7B | Both mentioned 17 May and 24 laptops. ML2 also mentioned Saturday training. Neither reached the original reason for the delay. Both described the library as already open although the source gives an approved date. |
| LFM2.5-1.2B | Both introduced unsupported shortages. The source reports delivery delays. |
| SmolLM2-135M | Both invented opening hours. |

The test used plain completion. No summary checker, citations, chat template or long document was involved. The 20-minute result does not qualify sustained 8K, summary factuality, Adreno, Hexagon, energy efficiency or general llama.cpp compatibility. The [previous run](../arm20/REPORT.md) used a different mix and a 64-token counting budget. Its match fraction is not directly comparable.

## Evidence and next steps

[Protocol and checkpoint](METHOD.md) | [Paired and full tables](run/TABLES.md) | [First and second halves](run/WINDOWS.md) | [Device and hashes](run/meta.json) | [Raw requests](run/trials.jsonl) | [Computed summary](run/summary.json) | [Prioritized plan](../../PLAN_AFTER_57.md)
