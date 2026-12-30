# Architecture

ML2 answers one request at a time: a completion, a single-turn chat, or a turn in a multi-turn conversation. A conversation keeps its transcript on the session, and each turn resumes from the saved prompt batches (see [C interface](C_API.md)). It aims at predictable CPU execution and bounded working memory.

~~~text
apps/cli, ml2-ffi
  -> ml2-runtime   session lifetime, cancellation, sampling, guess-ahead, timing
       -> ml2-policy    fresh readings, admission limits, hysteresis
       -> ml2-hardware  processor detection and Android heat status
       -> ml2-decoder   checkpoint, tokenizer, layers, weight storage and history
            -> ml2-tensor    GGUF, number formats and CPU kernels
            -> ml2-compute   part of the rows of Q4_0, Q8_0 and Q4_K_M replies on an Adreno GPU

Experiments, separate from normal runs
  ml2-compute             SmolLM2 graph on the Adreno GPU (feature smol)
  native/hexagon/ml2-htp  precompiled QNN graphs on the Hexagon processor
~~~

Memory ownership follows lifetime. The decoder owns the reader, the resident weights and a small cache of decoded tensors. Each request borrows the decoder exclusively and owns its history pages.

## CPU kernels

Rust NEON intrinsics and feature-guarded assembly run in the process itself. The detector checks the features the process can use, so a processor name alone never enables an instruction.

| Weights | Path on ARM64 |
|---|---|
| Q4_K, Q6_K, Q8_0, Q4_0 | With I8MM or dot product, matrices rearranged in place, eight rows interleaved, for prompts and single tokens. Otherwise widening NEON by row. |
| Q5_K | I8MM, dot product or widening NEON by row. |
| Q5_0 | Dot product when available, otherwise widening NEON. |
| Other formats | Portable Rust, or a vector path where one exists. |

Portable scalar paths remain for every format.

## Lifecycle

1. Config validates sizes before file access. Control checks memory and Android status. Model opening reads the file in parallel and builds an index of page digests. A file whose size is on the list of known checkpoints is also hashed as a whole. Any other file is identified by the digest of its page digests. When a resident file is at most 4 GiB, the tokenizer can be built on its own thread from an early prefix read and is kept only if the bytes match the verified file. Larger resident files build the tokenizer from the verified allocation after a single file pass. When the weights and the system's cached copy of the file would not fit in memory together, the reader lets the system drop the part that does not fit, because a phone otherwise swaps out weights that were just read. A separate vocabulary shares its tokenizer through Arc.
2. The runtime formats chat control IDs separately from user content. It reserves the requested output before admitting the prompt and sizes workspace for reachable positions. The worker count can shrink and recover within the configured limit.
3. A request owns per-layer attention pages or convolution state. The decoder processes contiguous prompt batches and then single-token updates. Direct greedy prediction scans scores in order without a second vocabulary copy. Parallel head evaluation reuses one row within each request. The sampler keeps the lowest ID on ties, accepts negative infinity masks and rejects NaN, positive infinity and empty distributions.
4. The sink receives bytes that can split UTF-8 code points. Returning false or setting the cancellation flag stops work at a cooperative boundary. Already emitted bytes cannot be recalled. Dropping the request releases its sequence state on error or success. Session::trim releases cached weights between requests.
5. Metrics distinguish model opening, request latency and first emitted token. Estimated workspace and retained model bytes exclude some process overhead and do not measure peak RSS. Weight bytes are logical reader counts and may include a full retention reload.

## Memory and scheduling

The reader overlaps file I/O with compute through two reusable tiles and bounded channels. Streaming verifies 64 KiB pages, including partial boundaries. Each digest costs 32 bytes per page. Resident reads avoid rehashing. Small decoded tensors use offsets as hash keys and evict the oldest use under a byte limit. A doubly linked list of offsets gives expected constant-time promotion and eviction per victim. KV uses 16 positions per page with FP16 keys and values. On ARM64 a page keeps the data of each head together, keys by channel and then values by position, so attention reads it straight through. Saved prompt files keep one plain row per position. A partial last page wastes at most 15 positions per attention layer.

Control caches one decision per second. A severe Android thermal status or RAM below the reserve stops work. Moderate heat counts as light until the thermal forecast reaches 0.97, where one thread in four is dropped. Automatic selection uses at most five threads: on SM7675 a sixth made both the prompt and decoding slower. Projections are split into up to 24 parts, so a slow core holds up only a small share of the work. The forecast then halves the decode threads (0.98) and the prompt threads (0.99); 1.0 is severe. Recovery requires fresh readings. CPU kernels rely on detected instruction support. No device-specific speed claim follows from CPU feature detection.

## Failure boundaries

Errors propagate through Result. Session maps decoder diagnostics to Error::Model, separates invalid configuration, policy stops, cancellation and invalid scores. Callers must reopen a changed checkpoint. Store weights in immutable versioned files. API examples and regression tests live under crates/ml2-runtime/tests.

## Hot path

Plan::compile resolves layer and mixer offsets once per verified checkpoint. BatchWorkspace recycles the final hidden row after projection, reuses the same buffers across layers and releases surplus rows when decoding narrows to one token. Queries, convolution projections and feed-forward gates share scratch. Each attention step shares rotary coefficients among heads. Residual updates consume projection results directly.

Session::open_with_kernels exposes split decode, multi-token processing and forced streaming. On a 64-bit build, opening can retain checkpoints up to the 8 GiB loader limit during verification when free RAM covers the allocation, reserve and headroom. For a size outside the known list, the decoder checks the actual workspace after parsing. Partial residency also uses the loader limit as its default ceiling and is bounded by free memory on each request. Admission rechecks memory against the actual request workspace and may evict or reload weights. On a CPU with I8MM or dot product, opening also rearranges the Q4_K, Q6_K, Q8_0 and Q4_0 projection matrices where they lie in that buffer: eight rows interleaved, in exactly the bytes they had (quant/q4_repack.rs, quant/q6_repack.rs, quant/repack32.rs for Q8_0 and Q4_0). Prompts of any length and generated tokens then read that form, and no second copy exists. CPUs with dot product alone read the same layout with kernels of their own (quant/arm/sdot.rs), and the scores have the same bits. With I8MM, for Q4_K and Q6_K, when a call brings at least three groups of four tokens, each thread first splits a few blocks of eight rows into registers the matrix instructions take directly (up to about 13 KB, quant/arm/shared.rs), so the split runs once and not once per group. The scores have the same bits. Q4_0 weights are widened to the Q8_0 form eight rows at a time, once per prompt batch, and then use the Q8_0 kernels. The output matrix keeps the layout of the file, because the embedding lookup and the first pass below need single rows. So does a matrix whose row count is not a multiple of eight. Q8_0 and Q4_0 matrices in the layout of the file are read four rows at a time instead (quant/arm/q8.rs). If memory pressure drops the buffer, the next request reads the file and rearranges it again. ML2_ARM_REPACK=0 keeps the layout of the file everywhere. ML2_ARM_REPACK=1 builds separate copies under ML2_REPACK_MIB instead. Streaming skips both retention steps.

RequestContext::greedy_token consumes the hidden row and keeps the lowest index on a tie. From the second prediction of a request it reads a first-pass copy of a Q6_K or Q8_0 output matrix: the top four bits of each weight, 70% of the bytes for Q6_K and 53% for Q8_0. A row is then scored from the original matrix only if its estimate, plus the most the dropped bits and all rounding can add, reaches the exact score of the best estimate. That limit is proven (Cauchy-Schwarz over the dropped bits, see quant/screen.rs), so the winner and its score are those of a full pass. Where the GPU computes rows of a reply, it also computes [part of these estimates](ADRENO_RUNTIME.md#rows-of-a-reply-beside-the-cpu). If more than 1,024 rows pass, the 16 columns that weigh most are scored exactly and the limit covers only the others. Full logits, captured scores, profiling hashes and several rows at once read every row. The copy is built only while that much memory stays free, goes first under memory pressure, and ML2_HEAD_SCREEN=0 turns it off. Full logits remain available through the logits method. Session::enable_profiling splits phase counters after the first output head. A new request resets all counters. Head time is included in projection time. Kernel buckets exclude packing and reader wait and include worker coordination. The ordered score hash resets at each split.

Greedy requests draft tokens from earlier text and verify them in one multi-token pass (speculate.rs). A draft is kept only when the model picks the same token, so the reply does not change. The longest earlier match of the latest tokens supplies the drafts, unless matches of that length go on with different tokens. Predictions are first compared with ordinary steps at no cost, and passes start only when the recorded accuracy promises a gain, in whole tiles of four rows. The policy reads no clock, so a prompt always takes the same steps. ML2_SPEC_NGRAM limits the drafts per pass and 0 turns them off, which comparisons of plain decode speed need. ML2_SPEC_STATS=1 prints the passes and their times. A pass over convolution layers keeps the row that each position adds, so a recorded prompt still runs in full batches, rejected tokens are undone exactly and the state at every saved page stays available. Contexts with compressed KV do not draft.

Session::prepare_prefix and ml2_prepare_prefix_v1 keep the state of a shared prompt start, such as a system prompt, in a file. A later process reads it instead of evaluating those tokens. Only whole prompt batches count, 48 tokens by default, and a prompt shorter than one batch plus one token keeps nothing. The file is tied to the model digest, the crate version, the CPU settings, the batch size and the exact tokens, and has checksums over header and body. Any difference means evaluating again. It holds about 115 KB per token for Qwen3 1.7B, contains the tokens of the text in readable form and is created for its owner only.

## Background

- [FlashAttention](https://arxiv.org/abs/2205.14135) and [online normalizer calculation](https://arxiv.org/abs/1805.02867) inform the tiled attention.
- [PagedAttention](https://arxiv.org/abs/2309.06180) motivates allocating the history in pages.
- [KIVI](https://arxiv.org/abs/2402.02750) motivates the experimental compressed history.
