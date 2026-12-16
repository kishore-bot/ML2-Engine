# What an LLM computes on a Snapdragon phone

Research note for ML2 Engine and the proposed SnapCompute design. Android ARM64, Nothing Phone (3a) Pro, Snapdragon 7s Gen 3. This is a study of the model mathematics and critical path. It draws on existing phone runs, published configurations and a static reading of the current engine.

**Decision.** At 512 tokens, start with the Q5_0 matrix kernel. At 7,168 tokens, start with the inner attention loop. Treat first-token time, single-token decode and time to a checked summary as three different objectives. Keep the CPU as the reference for the measured phone. [Explore model size and prompt length in the offline calculator](model-cost.html).

## 1. From a file to a word

A trained language model is a function with learned parameters. Training selects the parameters. Inference evaluates the function on a particular sequence. The architecture determines how the learned tensors connect. The tokenizer maps text to IDs, and the template supplies the conversation structure. A [GGUF file](https://github.com/ggml-org/ggml/blob/master/docs/gguf.md) can hold tensor data and metadata. The engine interprets these, decides memory layouts and runs kernels.

Consider a tiny projection with input [2, -1, 3] and two weight rows [1, 2, 0] and [-1, 1, 2]. The results are 2 - 2 + 0 = 0 and -2 - 1 + 6 = 3. That is six products. If the results were the final scores for two tokens, greedy decoding would select the second token. In a real decoder, most projections create hidden features. Only the vocabulary head produces token scores.

```mermaid
flowchart LR
    T[Text and template] --> I[Token IDs] --> E[Embedding rows]
    E --> L[Repeated model blocks]
    L --> H[Final normalization and vocabulary projection]
    H --> S[Greedy selection or sampling]
    S --> O[Text pieces]
    S -->|Next token ID| E
    L -->|Append| K[Per-layer KV or convolution state]
    K -->|Reuse history| L
```

**Example block.** In a pre-normalized Llama-style model let X contain one feature row per token. Matrix orientations below assume row-major activations. Biases are omitted for the example.

1. Normalize each row using RMSNorm. Compute one inverse square root of mean square plus epsilon, then multiply elements by that value and learned gains.
2. Project the normalized rows to queries Q, keys K and values V. Apply rotary position transforms to Q and K. Append K and V to the sequence state.
3. For a query vector q and visible keys k_j, compute scores s_j = dot(q,k_j) / sqrt(d). Use a causal mask. The answer is a weighted sum of v_j with softmax weights. Apply the output projection and add the residual to obtain U.
4. Normalize U to Z. Compute gate G = Z W_gate and B = Z W_up. A SwiGLU block returns U + (SiLU(G) elementwise-multiplied by B) W_down. SiLU(g) = g / (1 + exp(-g)).
5. After the last block, normalize the last required hidden row and project to one logit per vocabulary entry. Greedy selection can take argmax of finite logits directly because softmax preserves their ordering. Stochastic sampling has different requirements.

This builds on [the original Transformer](https://arxiv.org/abs/1706.03762) and [grouped-query attention](https://arxiv.org/abs/2305.13245). The [SmolLM2 configuration](https://huggingface.co/HuggingFaceTB/SmolLM2-135M-Instruct/raw/main/config.json) and [ML2 implementation](../../crates/ml2-decoder/src/profiles/mod.rs) specify the actual variant. [LFM2.5](https://huggingface.co/LiquidAI/LFM2.5-1.2B-Instruct/raw/main/config.json) mixes six attention blocks with ten short-convolution blocks. Its convolution state also belongs to the request.

**Prefill** processes many known input tokens in parallel subject to causality. Its final scores produce the first generated token. **Decode** then consumes each selected token to predict the next. A 1,024-token completion has 1,023 post-first steps. Running four hypothetical future tokens together would change the problem unless a mechanism such as [speculative verification](https://arxiv.org/abs/2211.17192) supplies candidates and validates them.

## 2. Count the real work

Use a multiply and add as two operation equivalents. These counts describe the linear algebra. Quantized unpacking, exponentials, conversion, normalization, cache effects and scheduling have additional costs.

For SmolLM2 135M the width D is 576, feed-forward width F is 1,536, head dimension d is 64, query heads H are 9, KV heads J are 3 and attention layers L are 30. Three query heads can reuse one KV head. K and V each have width 192.

| Work in one block | Weight elements | Consequence |
|---|---:|---|
| Query and output projections, 2 D squared | 663,552 | Use shared prompt tiles |
| Key and value projections, 2 D J d | 221,184 | Preserve grouped layout |
| Gate, up and down, 3 D F | 2,654,208 | 75% of these block weights |
| Total per block | 3,538,944 | 106,168,320 across 30 blocks |

The tied 49,152 by 576 embedding matrix adds 28,311,552 elements. Input lookup reads a row. The output head usually scores the full vocabulary. Tying saves storage but does not remove that final computation.

For a projection with M input rows, K features and N outputs, count about 2 M K N operations. When M = 1, a CPU core usually reads many weights for very little reuse. When M is large, keep a tile of weights hot across several independent rows. This is the difference between matrix-vector and matrix-matrix optimization.

For full causal attention with T input tokens, exactly T(T+1)/2 position pairs are visible per query head. Counting score and value dot products gives approximately 4 L H d T(T+1)/2 operation equivalents in prefill. A single decode step at visible length T costs approximately 4 L H d T. A cache removes repeated K/V projection of old tokens. Each new query still examines their contents. See the [Transformers cache explanation](https://huggingface.co/docs/transformers/en/cache_explanation).

| SmolLM2 135M, calculated | 512 prompt tokens | 7,168 prompt tokens |
|---|---:|---:|
| Causal pairs per query head | 131,328 | 25,693,696 |
| Scores across all heads and blocks | 35,458,560 | 6,937,297,920 |
| Attention operation equivalents | 9.08 billion | 1.776 trillion |
| All block projections before last-row shortcuts | 108.72 billion | 1.522 trillion |
| FP16 KV payload at the end of prefill | 11.25 MiB | 157.5 MiB |

A 14-fold increase in tokens increases the causal pair count about 196-fold. Short-prompt improvements cannot be extrapolated to the document workload. ML2 already skips unneeded final feed-forward rows. The projection formula deliberately omits this shortcut and the separate vocabulary head.

## 3. What the phone actually measured

**Historical physical data.** The [512-token runs](../measurements/native/attention-512.json) and [7,168-token stress record](../measurements/native/stress-device.json) used SmolLM2 135M Q4_K_M. The four-thread measurements below predate the latest ARM changes. Timings exclude model open and use different requests. Each row is a single observation. Kernel time is nested in projection time.

| Phase | Wall time | Projection | Q5_0 within projection | Attention |
|---|---:|---:|---:|---:|
| 512 input, to first token | 4.441 s | 3.488 s | 2.970 s | 0.810 s |
| 7,168 input, to first token | 183.842 s | 45.218 s | 38.056 s | 136.372 s |
| 1,023 subsequent forced steps | 76.685 s | 14.916 s | 10.066 s | 60.558 s |

The 512-token Q5_0 share of first-token time is 66.9%. At 7,168 tokens, attention is 74.2% before the first token and 79.0% of subsequent generation time. The long trial masked stop tokens and used a synthetic repeated input. It achieved 13.34 post-first tokens/s once. This does not establish natural 8K summarization, thermal endurance or current build performance.

**Counterfactuals.** Holding everything else fixed, halving a measured component saves half its time. A 2x Q5_0 improvement would move 512-token TTFT from 4.44 to 2.96 seconds. At 7,168 tokens the same hypothetical improvement gives 164.81 seconds. A 2x attention improvement instead gives 115.66 seconds. Even free attention would leave 47.47 seconds in the latter profile. These are sensitivity calculations, not forecasts.

In the separate [20-minute comparison](../measurements/arm20/REPORT.md), matching 189-token SmolLM2 trials took a median 1,543 ms to first token in ML2 and 868 ms in optimized llama.cpp. The 675 ms gap is measured. Attribution requires a matched component profile at 189 tokens. Only 82 of 163 complete pairs qualified. The individual engines repeated their own outputs, so the aggregate fraction is not a model accuracy rate.

## 4. Change the math in the right place

### Matrix kernels

The [actual GGUF tensor directory](../measurements/arm-models/headers.json) contains 166 Q5_0, 16 Q4_K, 14 Q6_K, 15 Q8_0 and 61 F32 tensors for SmolLM2 135M Q4_K_M. A file label does not describe every operation. Count bytes and time per shape before choosing a kernel.

For a symmetric group, approximate w_i by s_w q_i and x_i by s_x a_i. Then the dot product is approximately s_w s_x times the integer sum of q_i a_i. Restore scales per group. For asymmetric weights with an offset, include the offset times the activation sum. Moving scales across unrelated groups or dropping the correction changes predictions.

A Q5_0 group holds 32 weights in 22 bytes including scale and high bits. Decode the bit planes directly into vector registers. Reuse that unpack across four prompt rows. Accumulate integer dot products and preserve the established floating-point reduction order. Avoid writing a full FP32 copy. Compare a packed panel with the native layout including its first-use cost. A 22-byte block expanded persistently to 32 bytes already costs 45% more before storing scale data.

The phone [feature record](../measurements/arm20/meta.json) lists ASIMD, ASIMDDP, I8MM and BF16. Gate each implementation at runtime. SDOT accumulates signed byte products in groups of four. SMMLA performs a small signed 2 by 8 times 8 by 2 matrix product. With one independent input row, extra packing or unused lanes may outweigh SMMLA throughput. Compare SDOT for decode and I8MM for full prefill tiles. Keep exact tails. Avoid assuming SME, SVE or SVE2.

Inspect ML2 [ARM dot kernels](../../crates/ml2-tensor/src/quant/arm.rs), [tile kernels](../../crates/ml2-tensor/src/quant/arm/tile.rs) and [projection telemetry](../../crates/ml2-decoder/src/profiles/phases.rs). Compare [Arm KleidiAI](https://github.com/ARM-software/kleidiai), [ggml ARM kernels](https://github.com/ggml-org/llama.cpp/blob/master/ggml/src/ggml-cpu/arch/arm/quants.c) and [ggml repacking](https://github.com/ggml-org/llama.cpp/blob/master/ggml/src/ggml-cpu/repack.cpp). These are moving source references. Pin revisions before a comparative build. Use [Rust feature detection](https://doc.rust-lang.org/std/arch/macro.is_aarch64_feature_detected.html) and inspect emitted instructions before reaching for assembly.

### Attention, division and exponentials

[ML2 attention](../../crates/ml2-decoder/src/profiles/attention.rs) already processes visible positions incrementally, shares KV across query heads, supports query tiles and uses one reciprocal per output row. At d = 64 the score multiplier is 1/8, exactly representable in binary. Changing every division to approximate reciprocal is a low-priority experiment.

For one head, maintain a running maximum m, normalizer l and vector numerator u. Initialize to negative infinity, 0 and zero. When score s is no larger than m, compute b = exp(s - m), then add b to l and b times v to u. For a new maximum compute a = exp(m - s), replace l with a l + 1 and u with a u + v, then set m to s. Return u / l. This is exact in real arithmetic. Different floating-point orders can differ in a long sequence. See [online normalization](https://arxiv.org/abs/1805.02867) and [FlashAttention](https://arxiv.org/abs/2205.14135).

There are billions of score updates in a long prompt, but only L H T = 1,935,360 row normalizations. The score loop has branch, exponentiation, FP16 conversion, dot product and vector update costs. Existing phase timers do not separate these costs. Sample cycles inside each path before replacing exp. A change to FP32 accumulation or approximate exp is a distinct numerical mode until the logits are compared.

**Next experiments in order**

1. Compare 1, 2, 4 and 8 query rows sharing the same KV traversal. For every four queries, three heads per KV group can reuse a key and value across up to twelve score updates. Tiling cuts repeated loads and unpacking. It does not divide the number of scores by twelve. Larger tiles may spill accumulators.
2. In [exact_chunk](../../crates/ml2-decoder/src/profiles/attention.rs) a tail of 5, 6 or 7 rows after selecting an eight-row tile currently uses per-row traversal. Test splitting that tail into 4, 2 and 1 with the correct causal offset. This helps irregular tails only.
3. Benchmark four independent NEON update chains with the [existing blocked kernel](../../crates/ml2-decoder/src/profiles/attention/arm.rs). Preserve the FP16 rounding contract in the reference-compatible path. Compare time in unpack, score reduction, exponentials and value update separately.
4. For last-logit-only prefill in the final attention layer, test retaining all K/V updates while computing only the one required query and output. Keep positions and complete state. Disable for all-position scoring, speculative verification or different stateful mixers. This saves at most a small fraction of a many-layer network.
5. For repeated questions on the same document, reuse an exact token prefix and its complete state. Key it by model digest, chat template, token IDs, position settings, state layout, numeric mode and user/session boundary. Hybrid models also require convolution state. Cap retained RAM and drop on pressure. [RadixAttention](https://arxiv.org/abs/2312.07104) is a useful design reference. A first-time document gets no prefix-cache benefit.

### Memory and model choice

The dense FP16 attention cache payload is 2 times L times T times J times d times 2 bytes. Count only attention layers. Exclude weights, allocator overhead, scratch, convolution history and driver copies. These are calculated payloads, not process RAM measurements.

| Model | Attention layers | Q / KV heads | Head width | FP16 KV at 8,192 |
|---|---:|---:|---:|---:|
| SmolLM2 135M | 30 | 9 / 3 | 64 | 180 MiB |
| SmolLM2 360M | 32 | 15 / 5 | 64 | 320 MiB |
| SmolLM2 1.7B | 24 | 32 / 32 | 64 | 1,536 MiB |
| LFM2.5 1.2B | 6 | 32 / 8 | 64 | 96 MiB |
| Qwen3 4B | 36 | 32 / 8 | 128 | 1,152 MiB |

Sources include the [local GGUF headers](../measurements/arm-models/headers.json), [Liquid model configuration](https://huggingface.co/LiquidAI/LFM2.5-1.2B-Instruct/raw/main/config.json), [Liquid attention implementation](https://github.com/huggingface/transformers/blob/main/src/transformers/models/lfm2/modeling_lfm2.py) and [Qwen configuration](https://huggingface.co/Qwen/Qwen3-4B/raw/main/config.json).

LFM2.5 has fewer attention layers than SmolLM2 135M. Its KV payload is smaller even though it has more learned weights. Test LFM2.5 for English document quality and SmolLM2 as a fast control. More projection work can still make LFM slower. Measure both with the same source facts and report actual token counts for each tokenizer.

For long SmolLM2 prompts the FP16 KV payload at 7,168 positions is 157.5 MiB. The old phone log reports 105,909,078,528 projection weight bytes over 1,023 decode steps, about 98.73 MiB per step by the engine counter. This is a logical work count. Some data is served from caches and some may be fetched repeatedly. Neither figure is a measured DRAM bus count.

Use the [Roofline model](https://people.eecs.berkeley.edu/~kubitron/courses/cs252-S09/handouts/papers/RooflineVyNoYellow.pdf) per kernel. Sustained operations per second cannot exceed the smaller of compute rate and measured bandwidth times operations per byte. For a rough step bound take the larger of arithmetic time and traffic time, then account for non-overlapped packing, dispatch and waits. Do not double-count nested times. A nominal 3 GB of weight traffic per token at 4 tokens/s already asks for 12 GB/s before KV traffic. Peak LPDDR figures do not establish sustained bandwidth. If the working set cannot stay resident, compare a smaller approved checkpoint before streaming weights from storage for every token.

[ML2 KV compression](../../crates/ml2-decoder/src/profiles/kv.rs) keeps a warm suffix and uses separate scale groups. The ideal bit-count calculation omits scales and retained FP16 rows. In the [ARM replay](../measurements/arm-phone/kv-replay.json), ordinary KV4 had mean absolute forced-token logit error 0.148 versus FP16. Refinement increased it to 0.188, despite reducing [local reconstruction error](../measurements/arm-phone/attention.txt). Four top choices matched. Keep FP16 as the quality baseline. Evaluate long-range recall, exact numbers and target-token probabilities before changing defaults. [KIVI](https://arxiv.org/abs/2402.02750) and [AWQ](https://arxiv.org/abs/2306.00978) address different tensors, KV and model weights respectively.

## 5. Where the work should run

```mermaid
flowchart TD
    R[Rust session and measured cost policy] --> C[ARM CPU and NEON]
    R --> G[OpenCL queue and Adreno]
    R --> N[QNN HTP compiled graphs]
    C --> M[Shared LPDDR and memory fabric]
    G --> M
    N --> M
    C --> F[Validate result and synchronize ownership]
    G --> F
    N --> F
    F --> R
```

This is a logical programming model for [Snapdragon 7s Gen 3](https://www.qualcomm.com/smartphones/products/7-series/snapdragon-7s-gen-3-mobile-platform). Physical cache sizes, interconnect arbitration and proprietary firmware details are not inferred from this diagram.

| Placement | Evidence and decision |
|---|---|
| ARM CPU | Own tokenization, reference math, fallback and KV by default. Partition by independent output rows or head groups. Use a persistent pool. Compare 2, 3 and 4 workers separately for prefill and decode. |
| Adreno | Test a whole eligible feed-forward chain in prefill. The old mixed SmolLM2 route fell from 53.77 CPU to 3.80 mixed tokens/s in one profiled pair with 1,320 decode calls. The [recorded driver](../SNAPDRAGON_NATIVE.md) exposed FP32 flags 0x16. The [strict resident chain](../../native/adreno/src/opencl.rs) requires 0xa0, so this driver configuration fails that gate. Check capabilities again after a driver change. A CPU oracle cannot prove GPU execution. |
| Hexagon | The previous incremental W8A16 graph matched none of three complete answers. Restore source graph and calibration parity before speed comparisons. Test the paired AR128 prefill and AR1 decode graphs with identical KV encodings. Arbitrary GGUF blocks do not define an HTP executable. |
| Hybrid | Include compilation amortized over actual reuse, layout conversion, queue time, copies, fences, compute and synchronization. Compare total critical path with a tuned fixed CPU route. Parallel work can contend for the same memory bandwidth. |

Use a Rust compute interface with ARM kernels, the [Qualcomm OpenCL path](https://www.qualcomm.com/developer/blog/2024/11/introducing-new-opn-cl-gpu-backend-llama-cpp-for-qualcomm-adreno-gpu) and [QNN HTP](https://docs.qualcomm.com/bundle/publicresource/topics/80-63442-10/htp_backend.html). A custom kernel can still rely on a vendor driver. [Mesa Freedreno](https://docs.mesa3d.org/drivers/freedreno.html) documents an alternate stack. It does not establish a supported raw command ABI for a stock Android app. [Rust's bare-metal Hexagon target](https://doc.rust-lang.org/rustc/platform-support/hexagon-unknown-none-elf.html) provides a compilation target. Loading DSP modules and access to tensor hardware still depend on device and SDK support.

[AHardwareBuffer](https://developer.android.com/ndk/reference/group/a-hardware-buffer) and [QNN shared buffer registration](https://docs.qualcomm.com/nav/home/htp_shared_buffer_tutorial.html?product=924033590759186372) are candidates for reducing copies. Verify compatible formats, import success, ownership transitions, fences, cache maintenance and actual transferred bytes. Shared LPDDR by itself proves none of these.

## 6. Experiment order

| Priority | Single change | Primary metric | Required check |
|---|---|---|---|
| P0 | Reprofile the current CPU build with fixed settings at 189, 512, 2,048 and 7,168 tokens | Open time, TTFT, decode, component times | Same GGUF, IDs, EOS policy, temperature range and build flags |
| P0 | Toggle Q5 four-token reuse alone at 512 | Q5 time and end-to-end TTFT | Same logits or investigate the first divergence |
| P0 | Sweep query tiles 1/2/4/8, then toggle blocked updates at 7,168 | Attention time, first token, cache misses where available | Causality, tails, FP16 and fixed history |
| P1 | Compare model choice, KV16 and KV4 separately | Peak RAM, decode and factual quality | English held-out summaries, dates, numbers, negatives and late evidence |
| P1 | Test GPU capability and sufficient resident region size before scheduling | Verified dispatch counts and transfer-inclusive latency | Reject CPU fallback mislabeled as GPU |
| P2 | Requalify HTP in the source precision, then test conversion | First differing layer or KV step, setup, TTFT and decode | Validate AR128 tails, state continuity and graph identity |

Rotate matched runs and report medians, spread and rejected cases. Keep cold and warm sessions separate. The user-visible latency for a checked summary includes the entire generation and validation because [the CLI](../../apps/cli/src/main.rs) buffers candidate text. Report raw generated, edited and source-extracted answers separately. Record [Android thermal state](https://developer.android.com/games/optimize/adpf/thermal) alongside battery temperature. Respect the existing 42 C battery cutoff and the separate 30-minute natural decode gate. The [ARM verification guide](../ARM_PHONE.md) distinguishes emulation from physical trials.

This study makes no new device, energy or performance claims. The wider proposals for a multi-generation chipset database, native driver stack and general graph compiler remain separate research and implementation work.
