# Snapdragon optimization, phases 33-42

This revision implements the [optimization study](SNAPDRAGON_OPTIMIZATION.md). Build and test evidence is split between physical, emulated and host execution. The phone disconnected after the baseline. All later validation in this report used WSL or QEMU.

## Physical baseline

Five rotated trials per setting on the SM7635 phone used two threads, 12 completion tokens and the same SmolLM2 Q4_K_M checkpoint. The [raw matrix](measurements/opt/baseline-matrix-smol.json) passed the harness text gate. Median timings exclude loading. These are switches on the previous release.

| Split decode | Multi-token prefill | First token, ms | Decode tokens/s |
|---|---|---:|---:|
| Off | Off | 55.56 | 38.75 |
| Off | On | 54.18 | 38.82 |
| On | Off | 54.22 | 52.07 |
| On | On | 52.23 | 53.51 |
| Companion llama.cpp | Fixed CPU | 63.88 | 50.07 |

Both switches together gave 38.1% higher median decode throughput than both off on this short case. The control had previously reached 84.14 tokens/s and its build lacks DOTPROD and I8MM acceleration. No general advantage over optimized llama.cpp is established. The new binary requires a fresh device comparison under matched conditions.

## Implementation and remaining gates

| Phase | Implemented | Still to validate |
|---|---|---|
| 33 | ARM64 SM7635 with DOTPROD selects multi-token prefill and splits decode for multiple workers. CLI flags and explicit Rust kernels override it. | Measure more contexts, workloads and the app process. |
| 34 | ARM prefill shares unpacked KV across causal queries, retaining the original rounding order. Use ML2_ATTN_REUSE=0 for control. | Compare 512 and 7,168 token latency and energy on device. |
| 35 | L1 discovery tries reported size and checked cache geometry. Unknown L1 uses a 16 KiB working-set budget. Profile reports hardware, portable or override. ML2_ARM_PANEL_KIB accepts 4-512 with cache sizing enabled. | Select a panel size from physical sweeps. The fallback is an estimate. |
| 36 | Existing dynamic work claiming and governor now support an OS-placement control (ML2_OS_PLACEMENT=1) alongside fast cluster and per-worker affinity. | Measure migrations and sustained behavior. No learned affinity ranking. |
| 37 | [ARM profile-guided build and trainer](ANDROID_PGO.md) with matching profile checks. | Device training and held-out speedup are pending. |
| 38 | Reusable framed CPU requests, one-time optional tuning, firmware-specific CPU selection and bounded automatic calibration. | Measure warm sessions in the app. No persistent cross-device accelerator rankings. |
| 39 | Thermal headroom forecast can reduce work ahead of severe throttling. ML2_HINT_MS opts into Android performance hints. | Check API access in the app, thermal response and power cost on the phone. |
| 40 | Adreno projection batches and paired Q5_0 gate/up launches. Existing CPU verification remains enabled. | Actual dispatch counts, accuracy and speed on Adreno 810. Cross-layer residency remains open. |
| 41 | Failed graph excluded from automatic selection. Added teacher-forced HTP comparison, score and KV diagnostics, and [long-prefix calibration checks](../native/hexagon/README.md). | Rebuild using matching source ONNX and representative calibration tokens. Verify on hardware. Separate prompt graph and token graph execution remain open. |
| 42 | Added CPU-only sustain control and user-supplied 7,168-token inputs to the [guarded harness](QDC.md). | Run 30 cumulative decode minutes with 1,024 natural output tokens per request and at least 4 tokens/s in every request. Measure document quality separately. |

## Quality regressions

The [WSL fixture report](measurements/opt/quality.json) covers two short English memos per model and two completion lengths. Run `python3 -B scripts/optimization-smoke.py "$ML2" "$ML2_SMOL" "$ML2_LFM"` to reproduce.

- **SmolLM2** uses a document-specific prompt in `summarize` mode. Both fixtures preserved the checked facts with edited model output. LFM2.5 returned supported single-sentence generations. Existing `chat` behavior is unchanged. The CLI indicates generated, edited_generation or source_extract on stderr. The lexical checks look for numbers and vocabulary overlap. They can miss unsupported facts and the source extract may exceed the generation budget. These two fixtures cannot validate general summary quality.
- **2-bit KV** retains a 256-position FP16 suffix and quantizes only complete expired pages. The short regression now matches FP16 scores and text on both models. The longer tests produced identical tokens but different scores after compression. No guarantee of lossless 2-bit results.
- **LFM2.5** reproduced the divergent seventh token in ARM emulation. Matching K-quant block arithmetic and using 16 attention reduction lanes together reproduced the [recorded phone reference](measurements/opt/arm-lfm.json) on the original 12-token example. Use ML2_ARM_REFERENCE=1 only on fixed CPU. Both modes also matched an [x86 control on a second prompt](measurements/opt/arm-lfm-second.json). Keep this build-specific option off for production pending broader parity tests. ML2_TRACE_IDS=1 logs input and generated IDs, so use only public prompts.
- **Hexagon** remains unqualified. The prior W8A16 graph used 17 calibration samples at positions 0-31. Its specific digest is excluded from automatic routing even during recalibration. Explicit HTP remains a diagnostic route. Neither rejecting that artifact nor validating graph inputs repairs its predictions.

## Request paths

- For automatic selection, the verified model pair on A059P build C5.0-261106-1007 with vendor incremental 2611061007 uses the prior CPU decision. Auto also skips redundant probes for inputs over 64 tokens or output limits under two. ML2_CALIBRATE=1 requests online comparison. Explicit backend requests remain available.
- For a persistent CPU session, pass `@frames` as the text argument to complete, chat or summarize. Each request is a little-endian 32-bit byte length and that many UTF-8 bytes, up to 1 MiB. Responses are length-prefixed raw bytes. EOF closes the session. An invalid request ends the process. ML2_TUNE=1 tunes at most once on the initial short prompt. Use Rust Session directly for streaming and cancellation. [Three framed requests](measurements/opt/session.json) matched three independent invocations with one model load.
- ML2_HINT_MS accepts 1-1000 ms as a decode target. It is disabled by default. Missing NDK symbols, unavailable sessions and reporting errors fall back to Android scheduling. Hints include the caller and currently active helper thread IDs. Thermal status and memory admission remain authoritative.
- ML2_ADRENO_BATCH=1 requests batched prefill and ML2_ADRENO_PAIR=1 enables paired Q5_0 projections when supported. Compare against CPU text and both score hashes. Confirm accepted calls and no detachment. No claim of reduced phone latency until a real replay.

See [release checks](measurements/opt/checks.txt), [binary digests](measurements/opt/binaries.sha256) and [prior native results](SNAPDRAGON_NATIVE.md).