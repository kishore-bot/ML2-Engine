# CPU parity and execution phases 13-18

> Historical record. The Vulkan implementation was removed. See [current Snapdragon backends](../native/README.md) for the replacement and outstanding checks.

## 09 revisited

The reported SmolLM2 discrepancy reproduced with the optimized llama.cpp CPU reference. Changing worker count alone could not fix it. The reference chooses a different floating-point accumulation order by matrix shape. Intermediate score comparison identified three changes.

- Q4_K uses the reference 8x8 reduction for complete groups of four prompt tokens. A partial group uses the vector path.
- Q6_K switches to tiled arithmetic at eight actual input rows. Every row in that call follows it, including the tail.
- Rotary embeddings use fused multiply-add rounding in the compatibility path.

Use ML2_GGML_REPACK=1 or Session::set_ggml_repack(true) with the verified SmolLM2 model on x86-64 AVX2/FMA. This selects Rust arithmetic matching the tested reference build. The default retains batch-stable behavior. Batch boundaries can change the reference's own text.

[All 18 comparisons](measurements/graph/parity.json) matched output SHA-256, generated length, prompt token count and end status. Three prompts, batch limits 1, 2, 3, 4, 8 and 32, greedy generation with a 16-token limit. This verifies visible output on those inputs. It does not certify every logit, longer contexts, other builds or ARM.

## What changed

| Phase | Implementation | Qualification |
|---|---|---|
| 13 | Graph-scoped worker waiting in the persistent pool. ML2_GRAPH_SPIN accepts 0 through 4096 spin hints. Workers park after the bounded wait. | Off by default. CPU cost rises in the SmolLM2 run. |
| 14 | Resident CPU gate and up projections share an activation pack and work dispatch during split decode. The last block computes only the needed final FFN row after updating every mixer position. | CPU output and fallback tests on WSL. |
| 15 | x86 Q4_K and Q6_K kernels for reference arithmetic, alongside existing ARM dispatch. | Release tests and Android ARM64 builds. Snapdragon timing remains open. |
| 16 | Session::calibrate evaluates split decode and multi-token combinations under the current thread cap. One baseline warmup, three rotated samples per combination, 3% selection margin. Reject changed score hashes, lengths or thread budgets. | ML2_TUNE=1 is opt-in. CLI calibration uses up to eight output tokens and needs at least two. Run once before serving repeated requests and before attaching an accelerator. |
| 17 | Vulkan Q5_0 weights persist across requests. The gate intermediate stays on device through the fused up and activation step. | Partial. Down projections and other unsupported operations return to CPU. Full transformer blocks do not stay on GPU. |
| 18 | Submit eligible single-token Q to Vulkan while computing K and V on CPU. Validate first results and disable a failing route, with CPU recomputation. | Experimental Q5_0 route. No automatic device speed claim. |

[Software Vulkan](measurements/graph/vulkan.txt) matched CPU prefill and decode hashes on both runs. Each had 211 fused and 210 cooperative dispatches. The second run retained 50,558,760 bytes and the upload count remained 120. Lavapipe was slower than CPU. Physical Adreno correctness, overlap and sustained speed remain unmeasured.

## Release measurements

WSL x86-64, two threads, context 256, prompt "The board voted to", 16 generated tokens. Median decode tokens/s after the first token. The first two rows rotate four fresh processes per configuration. The last rotates six and uses compatibility mode to match optimized llama.cpp at batch 32. Both ML2 CPU switches were on. Each row passed output checks.

| Checkpoint and batch | Previous release | Current | Current with graph spin 4096 | llama.cpp |
|---|---:|---:|---:|---:|
| [SmolLM2 135M, 1](measurements/graph/SMOL.json) | 76.54 | 83.22 | 88.59 | 149.22 |
| [LFM2.5 1.2B, 32](measurements/graph/LFM.json) | 19.36 | 19.99 | 19.94 | 27.21 |
| [SmolLM2 135M, 32](measurements/graph/SMOL32.json) | unavailable | 78.35 | 84.04 | 156.77 |

At SmolLM2 batch 32 the median request time to first token was 27.17 ms, 24.41 ms with spin and 17.77 ms for llama.cpp. Process CPU time rose from 530 to 598 ms with spin. On LFM voluntary switches dropped from 2812 to 778 while decode stayed near 20 tokens/s. Worker wakeups explain only part of the gap. LFM median process wall time also increased from 1867 ms to 1966 ms without spin. Profile model loading separately from quantized row throughput before choosing the next optimization. These short host trials cannot establish sustained phone speed or distinguish cache misses from arithmetic costs.

## Reproduce

Use the Linux release binary, the earlier saved ML2 release and the fixed CPU run command in the companion Ml Engine build. Set REF and PREVIOUS to the respective executable paths.

~~~sh
cargo build --release --locked
cargo test --release --workspace --locked --all-features -- --include-ignored --test-threads=1
python3 -B scripts/parity.py "$ML2_SMOL" --reference "$REF"
python3 -B scripts/graph-bench.py "$ML2_SMOL" --batch 1 --baseline "$PREVIOUS" --reference "$REF"
python3 -B scripts/graph-bench.py "$ML2_LFM" --batch 32 --baseline "$PREVIOUS" --reference "$REF"
python3 -B scripts/graph-bench.py "$ML2_SMOL" --batch 32 --ggml-repack --runs 6 --reference "$REF"
~~~
