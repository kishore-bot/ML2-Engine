# ML2 plan after the 20-minute Snapdragon comparison

The project builds an ARM64 inference engine for Android devices, starting with the 3a Pro. Target 7,168 input positions, 1,024 generated tokens and at least four post-first tokens/s under the thermal limit. See the [physical report](measurements/arm57/REPORT.md) and [implementation inventory](ROADMAP.md).

## Current position

ML2 has independent Rust CPU inference for verified checkpoints, quantized ARM kernels, paged KV, model and workspace admission, streaming, cancellation and reusable sessions. The same phone ran all three tested Q4_K_M models. The new switches preserved the tested ML2 scores. Compare models using matched numerical and performance trials.

Keep the earlier ML Engine and its llama.cpp runner available for compatibility and comparison. Its features do not automatically transfer into ML2. Preserve the public APIs and working paths. The current direction is native ARM CPU, optional Adreno OpenCL and optional Hexagon QNN. The earlier Vulkan experiments remain historical. The following phase numbers are proposed, and none is marked complete.

## First engineering pass

| Priority | Proposed work | Evidence required before enabling |
|---|---|---|
| P0 / 58 | Remove the second Qwen read. Admit known size candidates using free physical RAM, model size, workspace, KV, accelerator allocations and reserve. Keep an explicit safe upper bound. Retain verified bytes during hashing when admitted. Preserve digest verification, stream fallback, cancellation and pressure handling. | The verified Qwen file has zero request reload bytes with sufficient RAM. A forced low-memory run streams or rejects safely. Model identity, IDs and score hashes remain unchanged. Show lower open-plus-first time and record peak RSS. |
| P0 / 59 | Separate startup from prefill. Compare independent process launches with reused ML2 sessions and a reused llama.cpp context. Record verification, retention, tokenizer, context setup, QKV, FFN, attention and head times. Trace CPU placement, migrations, frequency and page faults where Android allows. | Rotate order and report median, p95, spread, counts and rejected cases. Reproduce the 4, 86 and 189-token Qwen prompts. Explain the reference latency swings before using them to tune routing. |
| P0 / 60 | Find the first memo divergence with fixed prompt IDs and teacher tokens on ARM. Compare tokenizer, BOS, template, position, sampling, top candidates and score margins. Isolate the first differing tensor or cache update using one thread, four threads, batch one and batch 32. | A regression fixture per model identifies the first numerical difference. Explain close-token ties separately from implementation errors. Repeat both independent generation and forced-history comparisons. |
| P1 / 61 | Profile Qwen Q4_K and Q6_K projections and compare switch-by-switch. Include attention pairing, Q5_0 pairing where applicable, final-layer pruning and layout. Measure panel budgets, affinity, worker joins, cache reuse, compiler PGO and contention. | Promote only model and shape combinations that repeatedly help with unchanged scores, acceptable memory and no thermal regression. Retain a simple fallback. SmolLM2 prefill is the strongest current candidate. |

## Engine qualification

1. **63. Prove sustained performance.** Sweep 512, 2,048 and 7,168 tokens. Test 8K capacity separately from natural generation. Compare a tuned fixed CPU configuration with adaptive scheduling on the same phone, prompts, initial temperature and charge state. Require 1,024 natural output tokens per qualifying run, at least four tokens/s in every run and 30 cumulative decode minutes per policy. Abort at 42 C battery temperature, missing telemetry or severe thermal status. Log peak memory, battery, Android thermal status, storage reads, TTFT, decode and energy where measurable. Do not count forced output as natural output.
2. **64. Validate the bindings.** Compare model settings, warm sessions, output bytes, cancellation, backpressure, trim and retry across the Rust session, C ABI, CLI and JNI.

## Longer-term hardware and model work

| Proposed phase | Remaining work | Release decision |
|---|---|---|
| 65. RAM, storage and KV | Measure memory headroom, page pressure, eviction, asynchronous prefetch, page reuse and time spent waiting on storage. Evaluate KV4, KV2 and any residual refinement against FP16 at long context. Explore prefix reuse and speculation with strict state identity and invalidation. | Keep FP16 as the control. Enable compression only after checking token agreement, score error, memory and speed. |
| 66. Adreno | Recheck driver precision capabilities. Localize drift against CPU, verify real dispatch, then extend resident execution from the feed-forward chain to attention, KV and consecutive blocks. Count transfers and synchronization. | Keep the driver precision gate. Require accuracy and end-to-end wins including setup and CPU handoffs. The earlier [mixed GPU run](SNAPDRAGON_NATIVE.md) was slower. |
| 67. Hexagon | Obtain the matching source model and representative calibration set. Compare the original graph with converted W8A16 logits, masks, positions and KV. Validate AR128 prefill tails, AR1 handoff and full generation. | The previous phone graph produced divergent text. Keep mismatching graphs out of automatic routing until independently qualified. |
| 68. Routing and compatibility | Cache verified profiles by model digest, device, driver, runtime, precision and shape. Choose a qualified engine per request, then partitions only where transfer, RAM and heat costs justify them. Preserve CPU fallback, retest after updates and compare adaptation to a tuned baseline. | Measure end-to-end inference speed including calibration. Publish a supported checkpoint matrix. Separate new decoder architectures, tokenizers, MoE, AWQ and low-bit kernels from full llama.cpp compatibility claims. |

Start with 58 and collect 59 measurements in the same pass. The second read was observed in every completed ML2 Qwen request. Fixing it alone cannot guarantee parity on longer prompts. Keep benchmark inputs separate from tuning data.
