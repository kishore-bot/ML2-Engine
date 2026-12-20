# Tiled attention and compressed KV

Tiled attention is the default on ARM64 and opt-in elsewhere. `ML2_ATTN_TILED=0` or `ML2_ARM_REFERENCE=1` restores the original grouped attention. Compressed KV is experimental and off by default. The runtime reads these switches once per process. Start a fresh process for each comparison.

| Setting | Attention | KV history |
|---|---|---|
| No switches, ARM64 | Tiled online FP32 | FP16 |
| No switches, other CPUs, or ML2_ATTN_TILED=0 | Grouped online recurrence | FP16 |
| ML2_ATTN_TILED=1 | Tiled online FP32 | FP16 |
| ML2_KV_BITS=4 | Tiled online FP32 | Asymmetric 4-bit plus FP16 residual |
| ML2_KV_BITS=2 | FP16 recurrence while warm, then tiled FP32 | Asymmetric 2-bit plus 256-position FP16 residual |

ML2_KV_BITS=16 selects uncompressed storage. Compressed storage requires tiled attention, which takes precedence over ML2_ATTN_FP32. Invalid bit widths fail admission. Each mode uses the existing worker pool, including group partitioning for split decode.

On SM7635 (Qwen3 1.7B Q4_K_M, 881-token prompt) the tiled NEON kernel took attention from 5.2 s to 1.7 s and the first token from 14.3 s to 10.9 s. Scores were identical with one decode thread and batch 8. Against the grouped path, the top token changed in 11 of 336 forced steps, all with a margin under 0.4. The tiled path and the streaming FP32 path, which differ in the order of additions and in the exponential function, changed 15 of 336. Small arithmetic differences are amplified this much by the quantized model. Against llama.cpp 0.1.161 (llama-cpp-sys-2) on the same phone, forced to its default tokens, the tiled path changed 12 of 336 top tokens (largest margin 0.94) and the grouped path 6 (0.37). Inside llama.cpp, turning weight repacking off changed 7 (0.45) and turning flash attention off changed 14 (0.81). The tiled path therefore exceeds the repack-only spread and is comparable to the spread between the two attention paths of llama.cpp. It is not closer to either one than the grouped path. To repeat the comparison use `crates/ml2-runtime/tests/scores.rs` with `experiments/reference/scores.cpp`, which share one file format.

## Computation and memory

The [FlashAttention paper](https://arxiv.org/abs/2205.14135) motivated reuse across query rows. The CPU implementation handles up to 24 queries and 16 key/value positions at a time. Each KV head shares one decoded page across its associated query heads. For each query and head, a larger maximum rescales the accumulated numerator and denominator before adding that page's weighted values. Final division occurs once. The score buffer holds 16 floats. Scratch includes two 16-by-128 float tiles and running normalization state on the worker stack. Both the original and tiled algorithms avoid a quadratic attention matrix. FP32 accumulation and the new order of operations can change predictions.

Over a long text most of the time goes into reading the history from memory. One task therefore covers one KV head for up to 24 prompt tokens, which read and decode each page once. 48 tokens were slower, because their queries no longer fit the first cache level. On ARM64 up to four heads are scored together against all 16 keys of a page. Each score adds its channels in order, so it does not depend on the heads or tokens computed next to it.

Uncompressed pages keep the data of each head together when the tiled path reads them: 16 keys by channel, then 16 values by position. Both are read straight through. Saved prompt prefixes keep the plain order, so their files did not change.

On ARM64 processors with FP16 arithmetic the tiled path multiplies these pages as they are stored, without widening them to FP32. Query heads are rounded to FP16 once per task. Scores are summed in FP16 over 16 channels at a time and then added to an FP32 sum. The weights of a page are divided by their sum, so that they fit FP16, and the page is added to the FP32 result in one step. A head whose scores exceed FP16 is scored again in FP32. `ML2_ATTN_HALF=0` turns this off. It does not apply to compressed pages. On SM7675 (Qwen3 1.7B Q4_K_M, five threads) the first token of a 3,521-token prompt went from 36.7 to 32.8 s and of an 881-token prompt from 6.65 to 6.36 s (medians of three runs taken in turn, each from full clock speed). Prompts of 177 tokens did not change. With a 7,151-token prompt it went from 104.5 to 88.5 s (two runs each, from full clock speed and the same battery temperature), with the same text. In a 40-minute run on a warm phone all 212 ML2 requests finished without a thermal warning. The first token of the 177-token prompt took 1.6 to 1.7 s and replies ran at 25 to 26 tokens per second throughout. Sharing a page between 32 queries instead of 24 made no difference, and 48 and 64 were 8 to 10 percent slower. Two more accurate variants did not keep the gain. Widening the stored values in registers gives the bits of the FP32 path but took 45.9 s on 3,521 tokens. FP16 products added in FP32 (`fmlal`) took 99.9 s on 7,151 tokens when used for scores and values, and 103.9 s when used for scores only, where the bits also stay the same. On 336 forced steps the top token differed from llama.cpp in 9 steps with flash attention (largest margin 0.37) and 10 without (0.69), against 8 (0.27) and 9 (0.62) for the FP32 path.

Comparison with a current llama.cpp (commit cd2112d, 19 December 2026) on the same phone and model, guess-ahead off, runs taken in turn from full clock speed. llama.cpp ran at the fastest of the settings tried: KleidiAI build with FP16, dot product and I8MM, five threads fixed to the five fast cores, micro-batch 512. Values are medians of three runs, or the mean of two for the last two rows.

| Prompt tokens | First token, ML2 | Prompt time, llama.cpp | Reply, ML2 | Reply, llama.cpp |
|---|---|---|---|---|
| 177 | 1.09 s | 1.34 s | 29.0 tokens/s | 25.0 tokens/s |
| 881 | 6.30 s | 7.80 s | 25.8 tokens/s | 21.4 tokens/s |
| 3,521 | 32.9 s | 41.2 s | 18.7 tokens/s | 12.2 tokens/s |
| 7,151 | 88.8 s | 116.0 s | 12.7 tokens/s | 6.9 tokens/s |

The same comparison on two other models. For the 4B model llama.cpp ran with `-lm none`, because memory mapping made it slower and unsteady on this phone. Reply speeds are those of its faster build, with or without KleidiAI.

| Model | Prompt tokens | First token, ML2 | Prompt time, llama.cpp | Reply, ML2 | Reply, llama.cpp |
|---|---|---|---|---|---|
| LFM2.5 1.2B Q4_K_M | 186 | 0.74 s | 0.94 s | ended after 7 tokens | 41 tokens/s |
| LFM2.5 1.2B Q4_K_M | 922 | 4.14 s | 5.29 s | 44 tokens/s | 37 tokens/s |
| 4B Q4_K_M | 177 | 2.82 s | 3.64 s | 12.6 tokens/s | 11.5 tokens/s |
| 4B Q4_K_M | 881 | 16.1 s | 20.2 s | 11.5 tokens/s | 9.4 tokens/s |

A whole program run for one word, with the model file read once before, took 0.76 s for 1.7B, 0.48 s for LFM and 2.8 s for 4B (medians of three). The fastest llama.cpp setting took 1.66, 0.95 and 7.2 s. Profile-guided optimization of llama.cpp was not tried, and no other phone has been compared with this build.

On SM7675 (Qwen3 1.7B Q4_K_M, 7151-token prompt, 512-token reply, five threads, warm phone, two alternating runs each) the first token went from 216-222 s to 131-135 s and the reply from 65-67 s to 56-58 s with the same text. The llama.cpp build of that time (llama-cpp-sys-2 0.1.161) took 206 s and 108 s with four threads and batch 512. It is much slower than a current build, see above. Prompts under 200 tokens did not change. On 336 forced steps the top token differed from llama.cpp in 8 steps with flash attention and 9 without, against 12 and 14 before this change and 7 and 6 for llama.cpp with its own repacking turned off. Text can differ from earlier builds where two tokens score almost the same.

The [KIVI paper](https://arxiv.org/abs/2402.02750) motivated separate quantization axes. ML2 fits one FP32 minimum and step per key channel over 16 positions, and one pair per 32 value channels at four bits or 16 value channels at two bits within one position. It rounds to the nearest code with ties to even, packs two or four codes per byte and preserves constant groups. Only full pages behind the residual are compressed. Four-bit mode retains 32 to 47 FP16 positions. Two-bit mode retains 256 to 271. Without extra attention overrides the 2-bit path keeps exact FP16 arithmetic through 271 visible positions.

A batch may append several positions before its first query runs. ML2 keeps enough FP16 pages to evaluate every earlier prefix and recycles old pages only beyond that overlap. Query tiles split at compression boundaries. The same prefix sees the same KV representation regardless of the number of later rows already appended. Admission accounts for page directories, packed codes, FP32 parameters and the overlap using the admitted batch size. Very short requests may use more space. For one 128-channel layer with 8,192 positions and batch 32 on a 64-bit host, the calculated cache heap budgets are 4,206,592 bytes for FP16, 1,905,568 for 4-bit and 1,715,456 for 2-bit. These exclude allocator overhead, the inline layer state, stack scratch and the rest of the model.

## Release checks on WSL x86-64

The decoder tests cover finite-score rejection, agreement with streaming FP32 within tolerance, grouped-query head partitions, compression error bounds and constant groups, FP16 page recycling, failed appends, and equivalence of batched and incremental compression boundaries. A synthetic 8,192-position test checks a final query with extreme scores under all three storage formats. It does not measure sustained generation.

For a real GGUF smoke check, use the verified SmolLM2-135M-Instruct-Q4_K_M and LFM2.5-1.2B-Instruct-Q4_K_M checkpoints. Run the following in a clean environment with the release CLI path assigned to ML2. The prompt is in English. The limit is eight tokens with two workers and a 512-position context cap.

~~~sh
prompt=$(python3 -c 'print("The board voted to approve the new policy. "*22+"The board voted to")')
for model in "$ML2_SMOL" "$ML2_LFM"; do
  ML2_PROFILE=1 "$ML2" "$model" complete "$prompt" 8 2 512
  ML2_PROFILE=1 ML2_ATTN_TILED=1 "$ML2" "$model" complete "$prompt" 8 2 512
  for bits in 4 2; do
    ML2_PROFILE=1 ML2_KV_BITS=$bits "$ML2" "$model" complete "$prompt" 8 2 512
  done
done
~~~

One run per setting yielded these results. Workspace is the request estimate in bytes. Output identifiers are the first 16 hexadecimal characters of SHA-256 over stdout. The raw log below lists prompt count, generated count, workspace, prefill score hash and decode score hash in that order.

~~~text
ML2_SMOL 16 ['202', '8', '8978416', '16733052942195313664', '6015724693542414976'] 7e73b451a4102900
ML2_SMOL tiled ['202', '8', '8978416', '9558642180464207748', '1171099874196911041'] 7e73b451a4102900
ML2_SMOL 4 ['202', '8', '7450576', '11517022366053591048', '6602913019233206301'] 7e73b451a4102900
ML2_SMOL 2 ['202', '8', '6943696', '4346190601439881532', '17947941701125340885'] 7e73b451a4102900
ML2_LFM 16 ['203', '5', '10830976', '10761752056697267806', '5754561976516284256'] 6216d806f82c6a68
ML2_LFM tiled ['203', '5', '10830976', '10932847510493516502', '1100448092401047431'] 6216d806f82c6a68
ML2_LFM 4 ['203', '5', '10010848', '12762957689221182844', '569387196353721067'] 6216d806f82c6a68
ML2_LFM 2 ['203', '8', '9740512', '12433654113638698647', '9856417153074419088'] 12b74bef1c732715
~~~

Before phase 34, all opt-in modes changed the score hashes. See [updated tests](PHASES_33_42.md) for the longer FP16 suffix and new value groups. Tiled FP16 and 4-bit KV preserved the output bytes for both prompts. The 2-bit setting changed LFM2.5 output and increased its generated count from five to eight. Keep 2-bit disabled for accuracy-sensitive work. These checks do not establish quality, general equivalence, lower latency, Snapdragon speed or sustained thermal performance.
