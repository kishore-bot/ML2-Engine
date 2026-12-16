# Snapdragon execution and replay, phases 43-52

This pass covers the independent ML2 engine. The [prior physical comparison](measurements/arm20/REPORT.md) is the baseline. The current checks used WSL x86-64, emulated ARM instructions and Android cross-compilation. No new phone performance result is implied.

## Why longer completions can differ

A small change to a logit can change the highest-ranked token. After that, the engines condition on different text. A final text hash cannot tell which operation first changed the ranking. The replay tool keeps one token history and inspects each prediction before consuming the next reference token.

With the library memo, 32 steps, two threads, batch 32 and context 256, the reference was the local llama.cpp AVX2 CPU build with weight repacking. The diagnostic sidecar takes the exact ML2 prompt IDs and teacher IDs. Step numbers in this table start at one. JSON indexes start at zero.

| Checkpoint | Default ML2 vs llama.cpp, different choices | With x86 repacking |
|---|---|---|
| SmolLM2 135M Q4_K_M | [Step 11](measurements/phase52/memo-SMOL-default.json) | [0 of 32](measurements/phase52/memo-SMOL-repack.json) |
| LFM2.5 1.2B Q4_K_M | [Steps 11 and 20](measurements/phase52/memo-LFM-default.json) | [0 of 32](measurements/phase52/memo-LFM-repack.json) |

On SmolLM2 at step 11 the default top-two gap was 0.01341. The reference chose token 60 instead of 15654. The first sampled activation affected by the compatibility mode was the first layer's feed-forward output on the last prompt row. The mode changes grouped activation packing and reductions. It deliberately permits different results at different batch boundaries. On the same default CPU path, batch 1 and batch 32 gave identical vocabulary hashes for all 32 steps on both checkpoints.

The [free-running comparison](measurements/phase52/free-memos.json) tests two memos per checkpoint with fresh processes. The legacy wrapper lacks its own visible-text digest, so the driver hashes stdout and checks prompt length, output length and stopping behavior. The four x86 compatibility completions matched the reference. The four default completions differed. These are small numerical regressions, with no general claim about quality, ARM or speed. The ARM arithmetic needs independent investigation using the same history. Keep the native default until it is measured.

## What changed

| Phase | Implementation and limits |
|---|---|
| 43 | `Session::replay` accepts teacher IDs or records greedy predictions. `ML2_REPLAY=1`, `ML2_FORCE_IDS` and `ML2_TRACE_LAYERS=1` expose score margins, hashes and layer diagnostics. The scalar FP64 dot checks the winning output row with dequantized weights. Other layers still use normal precision. `ML2_GGML_REPACK=1` now accepts the verified LFM2.5 1.2B Q4_K_M as well as SmolLM2 on x86 AVX2/FMA. |
| 44 | `ML2_ARM_Q5X4=1` shares a Q5_0 unpack across four tokens. `ML2_ARM_Q6X4=1` requests a Q6_K two-row, four-token I8MM path. Use `ML2_MULTI_TOKEN=1`. Feature checks, scalar tails and reference mode remain. Profile the Q6 stack and transpose cost on the phone before changing defaults. |
| 45 | `ML2_CLAIM_BATCH=1,2,4` selects one width for independent math chunks. Default 1. Generic callbacks remain individually schedulable. The persistent worker pool keeps the user's thread cap. |
| 46 | `ML2_ATTN_REUSE=1` and `ML2_QUERY_TILE=1,2,4,8` select a maximum query tile for exact causal attention. Default tile 4. `ML2_BATCH` allows up to 128. The effective value is limited by prompt, governor and admission. |
| 47 | `ML2_MEMORY_POLICY=capacity` keeps the requested model. `auto` prefers a resident model in caller order. `performance` tries smaller files first, a size heuristic. Alternatives must be explicitly listed in `ML2_MODEL_ALTERNATIVES` using the OS path separator. Existing digest checks apply. With `ML2_STREAM=1`, `ML2_RESIDENT_MIB` retains verified whole projection matrices within a 0..4096 MiB ceiling, default 0. Trim and pressure release them. |
| 48 | [Android matrix](measurements/phase52/matrix.tsv) covers thin and fat LTO with portable or opt-in DOTPROD/I8MM targets. Static instruction counts indicate emitted code only. The [PGO training build](measurements/phase52/instrument.sha256) needs matching phone profiles before optimization. |
| 49 | `ML2_ADRENO_ASYNC=1` uses an owned OpenCL flight with dependent events. A successful read must complete before the host can consume the buffer. `ML2_ADRENO_PROFILE=1` records upload, kernel and read queue and execution time. Hardware overlap, drift and full transformer residency remain open. |
| 50 | The [Hexagon runner](../native/hexagon/README.md) adds opt-in `decode128`, sharing a KV allocation across AR128 prefill and AR1 tail and decode. Incompatible encodings are rejected. The failed graph remains excluded from auto routing. The original ONNX, representative calibration input and compatible contexts are still required for a real accuracy decision. |
| 51 | Explicit `ML2_TUNE=1` measures four CPU settings with matching score hashes, separate median first-token and remaining times, and a 3% improvement threshold. The session retains at most eight shapes keyed by prompt length bucket, admitted batch and thread budget. It ranks tested combinations by projected request cost. Changing model settings or trimming invalidates measurements. Automatic accelerator probes include setup costs. No unverified accelerator approval is persisted. |
| 52 | [ARM qualification](../scripts/qualify-arm.py) compares independently chosen CPU settings at 32, 128, 189, 512, 2048 and 7168 prompt tokens. A separate [summary evaluator](../scripts/qualify-summaries.py) requires at least 50 distinct documents for qualification. Both need external inputs. |

## Reproduce the comparison

The reference sidecar is a separate development tool. ML2 does not link to it. Set LLAMA_PREFIX to a matching install containing llama.h and the CPU archives. Use the first memo in scripts/optimization-smoke.py as the input file.

~~~sh
g++ -std=c++23 -O2 -isystem "$LLAMA_PREFIX/include" scripts/llama-replay.cpp \
    -L"$LLAMA_PREFIX/lib" -Wl,--start-group -lllama -lggml -lggml-cpu -lggml-base \
    -Wl,--end-group -ldl -lpthread -o /tmp/llama-replay
python3 -B scripts/replay.py "$ML2" "$ML2_LFM" --tokens 32 --context 256 \
    --batch 32 --llama /tmp/llama-replay --set ML2_GGML_REPACK=1 < memo.txt
python3 -B scripts/memo-parity.py "$ML2" "$REFERENCE" "$ML2_SMOL" "$ML2_LFM"
~~~

Omit the repacking override for the default path. Use `--require-exact` to fail if the two ML2 configurations have different activation or vocabulary hashes. The optional llama.cpp result compares top choices and scores on the forced token. Reports contain token IDs and can reveal prompt or generated content. Use public test material.

## Verification and next decision

The [release checks](measurements/phase52/checks.txt), [native smoke](measurements/phase52/native-smoke.json), [short summary and KV checks](measurements/phase52/quality.json) and [binary hashes](measurements/phase52/binaries.sha256) record the host evidence. Both SmolLM2 summaries used edited generations. Both LFM summaries used generated text. At the longer tested KV length 2-bit storage changed score hashes on each model while preserving the eight observed tokens. Use the exact cache for parity checks.

The final WSL release run passed 115 standard Rust tests and eight explicit real-model tests. The [offline replay checks](measurements/phase52/replay-tests.txt) add four cases to the 49 Python checks in the release report. Host and Android Clippy passed with warnings denied. The QEMU tensor suite passed 32 tests in each of seven CPU and flag configurations. The [18 short SmolLM2 comparisons](measurements/phase52/short-parity.json) also matched the legacy reference wrapper with x86 repacking enabled.

The [WSL 8K capacity run](measurements/phase52/host-stress.log) completed on SmolLM2 with 7,168 synthetic prompt tokens, 1,024 forced output tokens, four threads, batch 128 and eight-query tiles. The decoder estimated 196,511,632 workspace bytes. Attention occupied 83.63 of 111.30 seconds before the first token and 58.30 of 73.11 seconds afterward. This identifies a long-context profiling priority. Concurrent builds, synthetic input and stop-token masking rule out using this as a sustained phone or natural generation benchmark.

A [warm streamed SmolLM2 request](measurements/phase52/residency.json) for five tokens after "The board voted to" requested 517,644,576 weight bytes without partial residency and 434,216,736 with 16 MiB. Retained memory rose from 140,544 to 16,858,880 bytes. Output was byte-identical. This is an application byte count, independent of OS storage caching.

On the 3a Pro start with a short sweep. Use a reference wrapper that emits visible_sha256. Compare Q5 and Q6 separately. The physical runner requires the SM7635 and stops at 42 degrees Celsius or lost battery telemetry. The stress mode masks stop tokens and only checks capacity. Sustain mode requires 7,168 input and 1,024 natural output tokens per request, at least four post-first tokens/s each and 1,800 cumulative decode seconds. Repeated raw completion does not qualify document summaries.

For held-out English summaries use JSONL with id, document, required and forbidden fields. Each required item can be a phrase or an array of alternatives. Use `--smoke` for small runs. The report distinguishes generated, edited and extracted text and screens numbers and forbidden phrases. A human must still check factual meaning. No held-out corpus was available here.
