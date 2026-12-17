# Phase 67 — Hexagon research

## Consistency across captures

The auditor checks tensor sizes and the effective FP32 blocked value of the external AR1 mask across prompt lengths, replay and greedy runs. AR128 uses an internal mask. Each AR128 run is compared to the matching AR1 reference.

The auditor indexes AR1 prompt histories in a prefix tree. Repeated histories must agree on both predicted IDs and scores, logits, cache deltas, committed KV fingerprints and KV error measurements. The report counts these comparisons in `shared_prompt_steps_checked`. A zero count means there were no repeated histories. These checks can find inconsistent evidence without certifying an internal mask or enabling HTP.

**Decision on 2026-12-17** — Exclude all HTP graphs from automatic routing. The [earlier SmolLM2 W8A16 trial](../native/hexagon/README.md#physical-smollm2-trial-on-snapdragon-7s-gen-3) matched zero of three full CPU answers and measured 0.79–0.97 post-first tokens/s. No matched source, calibration and device capture for the new graph pair was available in this offline run. Those earlier measurements cannot qualify a new graph.

The [standalone QNN runner](../native/hexagon/ml2-htp.cpp) remains independent of the Rust compute crate. Only explicit HTP requests use the graph runner. CPU sessions and automatic selection load no QNN libraries or contexts.

## Check the AR128 to AR1 handoff

| Prompt tokens | AR128 calls | AR1 prompt calls | First prediction comes from |
|---|---:|---:|---|
| 127 | 0 | 127 | Last AR1 call |
| 128 | 1 | 0 | Row 127 of the bulk result |
| 129 | 1 | 1 | One AR1 tail call after the chunk |

After the first prediction, each additional prediction consumes one AR1 call. The runner validates finite logits and deltas and stages the converted cache entries before committing them. Both paths reject clipping. The bulk path expands the compact cache in reverse order, clears unused entries and exposes only committed positions to AR1.

Use `compare128` for teacher forcing and `ML2_HTP_TRACE=1` with `decode128` for greedy traces. The [evidence guide](HTP_BUNDLE.md) gives the complete commands and manifest. Trace records include raw token IDs. Restrict them to public diagnostic inputs.

## What passed offline

* The [host fixtures](../native/hexagon/test-decode.cpp) passed in optimized Clang and ASan/UBSan builds with QAIRT 2.40 headers. They exercise both cache layouts, multiple chunks, exact and partial boundaries, teacher forcing after divergence, and clipping rejection.
* The HTP executable cross-compiled for Android ARM64 API 30 with NDK r30 and QAIRT 2.40.0.251030.
* The [auditor](../scripts/htp_qualify.py) checks artifact digests, source and tokenizer lineage, calibration inputs, CPU predictions, execution order, external masks, logit and KV fingerprints, clipping and timing. Its tests use synthetic evidence. An internal AR128 causal mask still requires inspection of the source graph.

Setup, transition, synchronous graph calls and overall elapsed time are recorded separately. A transition and the calls are already part of elapsed generation time. Report full time through release for an end-to-end comparison. Tensor sizes describe logical input and output sizes. Measuring physical data movement and throughput requires a device run. No speedup or physical result is claimed here.
