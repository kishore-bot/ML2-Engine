# Tiled attention and compressed KV

Both are experimental CPU paths. Defaults retain the original grouped attention and FP16 KV storage. The runtime reads these switches once per process. Start a fresh process for each comparison.

| Setting | Attention | KV history |
|---|---|---|
| No switches | Existing grouped online recurrence | FP16 |
| ML2_ATTN_TILED=1 | Tiled online FP32 | FP16 |
| ML2_KV_BITS=4 | Tiled online FP32 | Asymmetric 4-bit plus FP16 residual |
| ML2_KV_BITS=2 | FP16 recurrence while warm, then tiled FP32 | Asymmetric 2-bit plus 256-position FP16 residual |

ML2_KV_BITS=16 selects uncompressed storage. Compressed storage requires tiled attention, which takes precedence over ML2_ATTN_FP32. Invalid bit widths fail admission. Each mode uses the existing worker pool, including group partitioning for split decode.

## Computation and memory

The [FlashAttention paper](https://arxiv.org/abs/2205.14135) motivated reuse across query rows. The CPU implementation handles up to four queries and 16 key/value positions at a time. Each KV head shares one decoded page across its associated query heads. For each query and head, a larger maximum rescales the accumulated numerator and denominator before adding that page's weighted values. Final division occurs once. The score buffer holds 16 floats. Scratch includes two 16-by-128 float tiles and running normalization state on the worker stack. Both the original and tiled algorithms avoid a quadratic attention matrix. FP32 accumulation and the new order of operations can change predictions.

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
