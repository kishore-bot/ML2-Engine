# ML2 vs llama.cpp on the Nothing Phone (3a) Pro

**16 December 2026, 08:05:41 to 08:25:41 local time.** The 1,200-second comparison included process startup, loading, prefill, generation, guard checks and USB overhead. It tested repeated short CPU requests, with alternating engine order. It did not measure continuous decode or 8K performance.

ML2 had the higher median decode rate on both short completions. The optimized llama.cpp runner led on the longer matched sequence and delivered its first token about 675 ms sooner after loading. On both memo completions and the LFM counting task the engines produced different text.

## Matched outputs

Values are medians over pairs with identical UTF-8 output bytes after normalizing ADB line endings, equal prompt and output lengths, the full output budget and no early stop. Decode excludes the first token. TTFT excludes model opening. The open-plus-first figure sums both times for each request before taking the median. These measures exclude ADB overhead.

| Q4_K_M model and prompt | In / out tokens | Pairs | ML2 / llama.cpp decode, tokens/s | ML2 / llama.cpp TTFT, ms | ML2 / llama.cpp open plus first, ms | Faster ML2 decode pairs |
|---|---:|---:|---:|---:|---:|---:|
| LFM2.5 1.2B, board | 5 / 12 | 27 | 17.90 / 15.78 | 124 / 119 | 971 / 1,006 | 23 / 27 |
| SmolLM2 135M, board | 4 / 12 | 28 | 61.98 / 46.89 | 41 / 56 | 211 / 217 | 20 / 28 |
| SmolLM2 135M, counting | 189 / 64 | 27 | 49.05 / 52.57 | 1,543 / 868 | 1,710 / 1,025 | 10 / 27 |

In total 327 requests completed. The 20-minute deadline interrupted the second half of pair 164. The unpaired request remains in the raw file only for inspection. Of 163 complete pairs, 82 qualified for timing comparisons. Repeats are timing samples on six fixed model/prompt combinations. They do not estimate general accuracy. The harness hashes visible text. It does not establish identical logits.

## Differences and controls

- All 27 LFM counting pairs stopped early. ML2 generated 10 tokens and llama.cpp generated 13. These account for the 54 rejected parser records. Valid thermal readings accompanied them.
- Both models produced different text on all 27 memo pairs each. Both engines generated 32 tokens. The prompt used plain completion. SmolLM2 invented opening hours in both runs. Neither engine's LFM continuation established the actual cause beyond the delivery delay. This was separate from the checked summarize command.
- Each engine reproduced its own output across all repeats of each case. No single speed ratio describes this mixture of workloads.
- In the [two-thread preflight](preflight.json), default ML2 matched the optimized DOTPROD and I8MM llama.cpp build on the original LFM prompt. ML2_ARM_REFERENCE=1 matched the older baseline that continued with "office building". The optimized build continued with "10,000 square foot". The timed run used normal ML2 arithmetic.

## Thermal observations

The phone was USB powered at the start. Battery temperature rose from 31 to 38 degrees Celsius. The device guard sampled battery temperature during each command, stopping at 42 degrees or a missing reading. Android thermal status first sampled light around 12 minutes 44 seconds. The maximum sampled status was light. The engines shared the same phone throughout, so temperature changes cannot be attributed to one engine.

| Matched request | ML2 first / last 5 min, tokens/s | llama.cpp first / last 5 min, tokens/s |
|---|---:|---:|
| LFM board | 17.67 / 18.06 | 17.81 / 15.44 |
| SmolLM2 board | 62.08 / 55.64 | 54.86 / 19.53 |
| SmolLM2 counting | 49.39 / 43.84 | 62.05 / 42.74 |

The final window was noisy, especially for the short SmolLM2 reference. Its last-five-minute 10th to 90th percentile range was 14.74 to 79.64 tokens/s. No CPU placement trace was taken. Treat the window comparison as descriptive.

## Reproduction and evidence

Windows ADB, A059P / SM7635, Android API 37. Both used the same files, four requested CPU threads, batch cap 32, 1,024-position context, greedy completion and fresh processes. ML2 used the CPU release with ML2_ARM_REFERENCE=0. The reference was the local cpu-i8mm ml-engine runner using llama.cpp with --fixed --runs 1 --top-k 1. Disassembly confirmed the DOTPROD and INT8 matrix capability functions both returned one. These indicate build support and do not establish which instruction every operator executed. ML2 retained its normal memory and thermal governor. These timings include each runtime's own scheduling decisions.

[Device, binary hashes and prompts](meta.json) | [Raw trial records](trials.jsonl) | [Paired medians and percentiles](summary.json) | [Preflight](preflight.json)

All five staged files and their temporary directory were removed from the phone after testing.
