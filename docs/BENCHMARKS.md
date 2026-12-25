# Benchmarks

The main tables come from one tablet: Xiaomi Pad 7 (2410CRP4CI), Snapdragon SM7675 (1 Cortex-X4, 4 Cortex-A720 and 3 Cortex-A520 cores), 20 December 2026. A partial comparison on a phone with Snapdragon SM7635 is in the [last section](#nothing-phone-3a-pro-partial). Only these two devices have been compared with a current llama.cpp.

## Against llama.cpp

| Model (Q4_K_M) | Prompt tokens | First token, ML2 | Prompt time, llama.cpp | Reply, ML2 | Reply, llama.cpp |
|---|---:|---:|---:|---:|---:|
| Qwen3 1.7B | 177 | 1.09 s | 1.34 s | 29.0 tok/s | 25.0 tok/s |
| Qwen3 1.7B | 881 | 6.30 s | 7.80 s | 25.8 tok/s | 21.4 tok/s |
| Qwen3 1.7B | 3,521 | 32.9 s | 41.2 s | 18.7 tok/s | 12.2 tok/s |
| Qwen3 1.7B | 7,151 | 88.8 s | 116.0 s | 12.7 tok/s | 6.9 tok/s |
| LFM2.5 1.2B | 186 | 0.74 s | 0.94 s | ended after 7 tokens | 41 tok/s |
| LFM2.5 1.2B | 922 | 4.14 s | 5.29 s | 44 tok/s | 37 tok/s |
| 4B model | 177 | 2.82 s | 3.64 s | 12.6 tok/s | 11.5 tok/s |
| 4B model | 881 | 16.1 s | 20.2 s | 11.5 tok/s | 9.4 tok/s |

Time for a whole program run that produces one word, with the model file read once before:

| Model | ML2 | llama.cpp |
|---|---:|---:|
| Qwen3 1.7B | 0.76 s | 1.66 s |
| LFM2.5 1.2B | 0.48 s | 0.95 s |
| 4B model | 2.8 s | 7.2 s |

## Method

- **llama.cpp** was commit cd2112d of 19 December 2026. It ran at the fastest settings found: KleidiAI build with FP16, dot product and I8MM, five threads fixed to the five fast cores (`-C 0xF8 --cpu-strict 1`) and micro-batch 512. Link-time optimization made no difference. Profile-guided optimization was not tried. The 4B model ran with `-lm none`, because memory mapping was slower and unsteady there. For LFM2.5 and the 4B model the reply speed is that of its faster build, with or without KleidiAI.
- **ML2** ran with five threads and guess-ahead off (`ML2_SPEC_NGRAM=0`), so both engines did the same work.
- Runs of both engines were taken in turn, each started at full clock speed. Values are medians of three, or the mean of two for the 3,521 and 7,151 token prompts.
- The first token time of ML2 includes choosing the token. The llama.cpp column is its own prompt time.

The script [`scripts/android-bench.py`](../scripts/android-bench.py) now waits before each timed run until the battery is below 35 °C and every readable CPU thermal zone is below 45 °C (`--cool-battery`, `--cool-cpu`). After 600 s (`--cool-timeout`) it runs anyway and marks the run `cooled: false`. Before and after each run it records the clock limits of every CPU frequency policy, the Android thermal status and the battery temperature. A run is flagged `throttled` when a policy's limit after the run is below its hardware maximum, so a cap that lifts before that read is missed. Flagged runs stay in the medians; check the `thermal` counts in the output. The tables on this page were not measured with this wait.

## Processor or GPU

ML2 on the processor against the OpenCL backend of llama.cpp on the Adreno 732, reading prompts with Qwen3 1.7B Q4_K_M. Means of two runs, taken in turn from full clock speed.

| Prompt tokens | ML2, processor | llama.cpp, GPU |
|---:|---:|---:|
| 177 | 174 tok/s | 142 tok/s |
| 881 | 148 tok/s | 138 tok/s |
| 3,521 | 110 tok/s | 106 tok/s |
| 7,041 | 85 tok/s | 81 tok/s |

Without cooling between runs the 3,521-token prompt ran at 107 to 109 tok/s on the processor and 106 tok/s on the GPU. In earlier tests on this tablet, GPU replies crashed the driver, and using both at once was no faster than the GPU alone. ML2 therefore uses the processor in every case here. Only replies of Q8_0 models use the GPU of this tablet, for part of the work. Versions after 0.3.0 do the same for Q4_K_M. Battery use was not measured, and other chips may differ.

## Heat

In a 40-minute run on the warm tablet all 212 ML2 requests finished. There was no thermal warning and the battery stayed at or below 37 °C. The first token of the 177-token prompt took 1.6 to 1.7 s and replies ran at 25 to 26 tok/s throughout.

## Accuracy

On 336 forced steps the best-scoring token differed from llama.cpp in 9 steps with flash attention and in 10 without. llama.cpp differs from itself in 6 to 7 steps when its weight repacking is turned off. Nearly all of these are near ties. The largest score margin was 0.69. The [scoring program](../experiments/reference/scores.cpp) links to a llama.cpp build. `ML2_ATTN_HALF=0` selects the slower FP32 attention, where the largest margin was 0.62.

Replies of one ML2 build are the same at every thread count, with and without guess-ahead.

## Nothing Phone (3a) Pro, partial

Snapdragon SM7635, Qwen3 1.7B Q4_K_M, 881-token prompt, 4 threads, device cool. This is a partial result, not a full comparison:

- Each figure is a single run. There are no medians and the repeats are missing.
- The comparison was stopped early, so the 7,151-token prompt and the other models were not run.
- The guess-ahead setting of the ML2 runs is not recorded here. The method above (guess-ahead off) is not confirmed for this device.
- llama.cpp was the KleidiAI build at 4 threads on the fast cores.

| Prompt tokens | ML2 first token | llama.cpp prompt time | ML2 reply | llama.cpp reply |
|---:|---:|---:|---:|---:|
| 177 | 1.67 s | 1.57 s | not recorded | not recorded |
| 881 | 7.6 s | 8.4 s | about 12 tok/s | about 9.5 to 10 tok/s |
| 3,521 | 38.8 s | 44.5 s | not recorded | not recorded |

On this phone ML2 is about equal on the 177-token prompt, with llama.cpp slightly faster, and faster on the 881- and 3,521-token prompts. Do not read these rows as more than that.

## Older results

Reports from before this release, including those for the Nothing Phone (3a) Pro, are kept in the [history](https://github.com/kishore-bot/ML2-Engine/tree/585ed7b/docs). They compared against an older and much slower llama.cpp build, so their ratios no longer hold.
