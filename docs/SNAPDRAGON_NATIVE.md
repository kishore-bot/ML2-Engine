# Nothing Phone (3a) Pro | native measurements

On 16 December 2026, Windows ADB identified an A059P with SM7635, Adreno 810, Android API 37 and 7,607,072 KiB reported physical memory. The device exposed ASIMD, DOTPROD and I8MM. The thermal guard samples battery temperature and aborts at 42 C, on invalid readings or at the deadline. These readings describe the battery only. [Binary digests](measurements/native/binaries.sha256) identify this build. See also the [earlier build digests](measurements/native/before-neon.sha256). Earlier Hexagon trials used the Rust binary recorded in their own log.

## Decision

Keep the CPU as the production default. Mixed Adreno projections matched the CPU on the two short prompts but cost more per generated token. The HTP W8A16 model disagreed with the reference text and was slower. Neither result establishes how other graphs, phones or drivers perform.

For long-document work, prioritize LFM2.5 CPU quality checks and attention latency. SmolLM2 met the speed target on one artificial workload but missed all three requested facts in one short summary. LFM2.5 returned all three. The phone test directory and its staged models were removed after testing.

## Long context and time to first token

Both CPU requests used SmolLM2 135M Instruct Q4_K_M, a synthetic prompt of 7,168 repetitions of a space followed by `a`, and a total context of 8,192. TTFT measures request time to the first token after opening the model.

| Trial | Threads | TTFT | Prefill attention | Tokens generated | Total request | Peak battery |
|---|---:|---:|---:|---:|---:|---:|
| [Original, natural stop](measurements/native/long-device.json) | 2 | 604.74 s | 526.65 s | 7 | 606.32 s | 37 C |
| [NEON, forced length](measurements/native/stress-device.json) | 4 | 183.84 s | 136.37 s | 1,024 | 260.53 s | 38 C |

The first trial stopped at EOS, so it failed the 1,024-token requirement. [WSL](measurements/native/host-long.json) also stopped early, after six tokens. The second phone trial used a separate ablation binary with stop IDs masked. The 1,023 tokens after the first took 76.69 seconds at **13.34 tokens/s**. The measured rate clears 4 tokens/s on this single forced request. The binary, worker count and stopping rules changed together. This comparison cannot isolate the NEON contribution or establish natural summary quality or sustained 30-minute performance. See the [benchmark protocol](QDC.md).

[512-token trials](measurements/native/attention-512.json) held worker count at two for the first pair. With the ARM NEON reduction, prefill attention fell from 2.773 to 1.331 seconds and TTFT from 8.272 to 6.800 seconds. Both phase score hashes and generated text were unchanged. Four workers reached 4.441 seconds TTFT with the same hashes. Tiled FP32 reached 3.842 seconds but changed the answer. Each configuration ran once.

## Summary smoke test

[One synthetic library memo](measurements/native/summary-smoke.json) asked for the new opening date, the cause of the delay and the laptop count. Both models used the chat template on four CPU workers. SmolLM2 only said it had summarized the notes. LFM2.5 correctly reported 17 May, shelf delivery delays and 24 laptops. Its first token took 1.56 seconds and the answer took 3.12 seconds excluding load. This checks one short memo. The long-document quality gate remains open.

## Phone versus llama.cpp

Three rotated trials on the same phone used the public prompt "The board voted to", two threads, 12 generated tokens, batch cap 32, context 256 and greedy completion. ML2 used split decode and multi-token prefill. The llama.cpp reference used the companion engine's fixed CPU command. The older reference CLI lacks an internal text digest. The comparison hashes the captured output of both processes after normalizing Windows ADB line endings. Only matching output and token lengths are eligible. Times exclude ADB transfer. Request TTFT excludes model opening.

| [SmolLM2 135M medians](measurements/native/compare-neon-smol.json) | Open ms | TTFT ms | Decode tokens/s | Request ms |
|---|---:|---:|---:|---:|
| ML2 CPU | 148.77 | 51.45 | 54.04 | 254.98 |
| llama.cpp CPU | 131.00 | 61.18 | 84.14 | 191.67 |

ML2 had a 9.73 ms request TTFT advantage and a 17.77 ms higher median model-open time. The [earlier comparison](measurements/native/compare-smol.json) also favored llama.cpp for decode. Adding separate medians cannot establish an end-to-end first-token win. llama.cpp finished the full request sooner.

The earlier [LFM2.5 1.2B comparison](measurements/native/lfm-phone-comparison.json) failed the text gate. Both outputs started with "approve the purchase of a new". ML2 continued with "10,000 square foot" while the companion runner continued with "office building in the city center". Both consumed five prompt tokens and generated twelve tokens. Treat the recorded times as diagnostics only. The latest CPU run reproduced the earlier ML2 text digest. Locating the first divergent logits on ARM remains open.

## Adreno

The phone reported OpenCL 3.0, driver 0800.77 and FP32 capability mask 0x16. It advertises round-to-nearest but lacks the FMA and correctly rounded divide flags required by the experimental resident feed-forward chain. The mixed projection route still verifies each matrix against the host. The driver failed the original Q6_K vectorized program with status -6 and build log "Pass". Compiling with optimizations disabled allowed tiny fixtures but stalled on a full-model request. Rewriting the Q6_K loop as scalar integer groups preserved its reduction order, allowed normal driver compilation and removed that workaround. The final executable contains no optimizer-disable retry.

One profiled comparison per model used the same prompt and two threads, context 256, 12 generated tokens and 128 MiB accelerator buffer budget. Counts below exclude prefill. All pairs matched text, both phase score hashes and the model digest. Profiling and cold uploads are included, so these numbers are observations for this route only.

| Checkpoint | CPU tokens/s | Mixed Adreno tokens/s | GPU decode calls |
|---|---:|---:|---:|
| [SmolLM2](measurements/native/neon-smol.json) | 53.77 | 3.80 | 1,320 |
| [LFM2.5](measurements/native/neon-lfm.json) | 15.87 | 4.32 | 132 |

The [earlier SmolLM2](measurements/native/device-smol.json) and [LFM2.5](measurements/native/device-lfm.json) results matched the respective final text and phase hashes. The number of dispatches and blocking transfers is a reason to profile larger partitions. It does not identify the dominant cost. This phone has no qualified cross-layer GPU-resident route.

## Hexagon

The [HTP measurements](measurements/native/htp.json) cover actual model inference on the phone. All three prompts generated eight tokens each with an incremental 8,192-position SmolLM2 W8A16 graph. CPU and HTP agreed on the first generated word in each case. None of the complete responses matched. Post-first-token generation ran at 0.79 to 0.97 tokens/s, compared with 28.23 to 38.82 on ML2 CPU using batch 1. HTP first prediction took 4.85 to 21.36 seconds before accounting for 0.78 to 1.01 seconds of setup. Each prompt position was evaluated separately. HTP output is buffered until the graph releases successfully.

The first admission attempt used a CPU batch cap of 32 during light thermal throttling and was rejected. The direct comparisons used a cap of one on both paths. The Rust bridge now checks the graph's actual one-token batch requirement while retaining thread, thermal stop and memory guards. The graph and GGUF differ in weight representation. The mismatch alone cannot distinguish conversion, calibration, state representation or kernel error. Deployment requires independent logit and state comparison with the exact source graph.

## Selection and ARM tests

The [three-route test](measurements/native/auto-device.json) rejected HTP after a token mismatch. CPU took 180.46 ms for the median probe compared with 2.139 s on mixed Adreno. CPU won. The whole invocation, including ADB and calibration, took 22.81 s. Repeating calibration per request would defeat the latency goal.

[On-device tensor and OpenCL tests](measurements/native/device-tests.json) passed 29 tensor cases and one Adreno projection test. [Nine attention tests](measurements/native/attention-tests.txt) passed, including the ARM reduction comparison. The host-only microbenchmark was skipped.

[CPU variants](measurements/native/phone-variants.json) used a repeated meeting sentence, two threads and up to eight output tokens. On both models, enabling paired ARM tiles or the optional Q4_K lookup (`ML2_TMAC=1`) preserved both phase hashes and text for this prompt. These switches alone do not establish kernel coverage or speedup. Tiled FP32 and both compressed KV modes changed score hashes. The 2-bit cache also changed LFM2.5 text. Keep FP16 as the default. [AWQ scaling](AWQ.md) remains an offline layer experiment.

## Host checks

The [18 SmolLM2 comparisons](measurements/native/reference.json) on WSL matched the fixed llama.cpp runner in x86 compatibility mode. Three rotated 16-token cases per engine with two threads yielded median ML2 versus llama.cpp rates of [81.59 versus 142.52 tokens/s on SmolLM2](measurements/native/smol.json) and [21.00 versus 31.16 on LFM2.5](measurements/native/lfm.json). These x86 rates cannot predict Android speeds.

The [final release workspace run](measurements/native/checks.txt) passed 90 Rust tests and six additional real-model runtime tests. All 29 tensor tests passed under each of three ARM emulation profiles. Formatting and strict Clippy passed. [Host checks](measurements/native/smoke.json) also covered both real GGUF checkpoints on the lookup path, mismatched HTP probe rejection and digest rejection. The synthetic HTP peer in that check is separate from the physical results.
