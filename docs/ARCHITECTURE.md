# Architecture

ML2 answers one request at a time: a completion, a single-turn chat, or a turn in a multi-turn conversation. A conversation keeps its transcript on the session, and each turn resumes from the saved prompt batches (see [C interface](C_API.md)). It aims at predictable CPU execution and bounded working memory.

~~~text
apps/cli, ml2-ffi
  -> ml2-runtime   session lifetime, cancellation, sampling, guess-ahead, timing
       -> ml2-policy    fresh readings, admission limits, hysteresis
       -> ml2-hardware  processor detection and Android heat status
       -> ml2-decoder   checkpoint, tokenizer, layers, weight storage and history
            -> ml2-tensor    GGUF, number formats and CPU kernels

Experiments, separate from normal runs
  ml2-compute             direct KGSL access to the Adreno GPU
  native/hexagon/ml2-htp  precompiled QNN graphs on the Hexagon processor
~~~

Memory ownership follows lifetime. The decoder owns the reader, the resident weights and a small cache of decoded tensors. Each request borrows the decoder exclusively and owns its history pages.

## CPU kernels

Rust NEON intrinsics and feature-guarded assembly run in the process itself. The detector checks the features the process can use, so a processor name alone never enables an instruction.

| Weights | Path on ARM64 |
|---|---|
| Q4_K, Q6_K, Q8_0 | With I8MM, matrices rearranged in place, eight rows interleaved, for prompts and single tokens. Otherwise dot product or widening NEON by row. |
| Q5_K | I8MM, dot product or widening NEON by row. |
| Q4_0, Q5_0 | Dot product when available, otherwise widening NEON. |
| Other formats | Portable Rust, or a vector path where one exists. |

Portable scalar paths remain for every format.

## Lifecycle

1. Config validates sizes before file access. Control checks memory and Android status. Model opening reads the file in parallel and builds an index of page digests. A file whose size is on the list of known checkpoints is also hashed as a whole. Any other file is identified by the digest of its page digests. The tokenizer is built on its own thread from the first part of the file while the rest is read, and is kept only if those bytes match the verified file. When the weights and the system's cached copy of the file would not fit in memory together, the reader lets the system drop the part that does not fit, because a phone otherwise swaps out weights that were just read. A separate vocabulary shares its tokenizer through Arc.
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

Session::open_with_kernels exposes split decode, multi-token processing and forced streaming. When free RAM covers the reserve and headroom, opening keeps up to a 1 GiB checkpoint during verification. This ceiling applies to eager retention only. Admission rechecks memory against the actual request workspace and may evict or reload weights. On a CPU with I8MM, opening also rearranges the Q4_K, Q6_K and Q8_0 projection matrices where they lie in that buffer: eight rows interleaved, in exactly the bytes they had (quant/q4_repack.rs, quant/q6_repack.rs, quant/q8_repack.rs). Prompts of any length and generated tokens then read that form, and no second copy exists. The output matrix keeps the layout of the file, because the embedding lookup and the first pass below need single rows. So does a matrix whose row count is not a multiple of eight. Q8_0 matrices in the layout of the file are read four rows at a time instead (quant/arm/q8.rs). If memory pressure drops the buffer, the next request reads the file and rearranges it again. ML2_ARM_REPACK=0 keeps the layout of the file everywhere. ML2_ARM_REPACK=1 builds separate copies under ML2_REPACK_MIB instead. Streaming skips both retention steps.

RequestContext::greedy_token consumes the hidden row. From the second prediction of a request it reads a first-pass copy of a Q6_K output matrix: the top two bits of each weight, 40% of the bytes. Only rows whose upper bound reaches the exact score of the best estimate are then scored from the original matrix, so the winner and its score stay the same. The bound is statistical (eight deviations of the dropped bits plus twice the growth along the row), see quant/screen.rs. Full logits, captured scores, profiling hashes and several rows at once read every row. The copy needs about 40% of the output matrix in memory, is built only while that much stays free, goes first under memory pressure, and ML2_HEAD_SCREEN=0 turns it off. Full logits remain available through the alternative logits method. Session::enable_profiling splits phase counters after the first output head. A new request resets all counters. Head time is included in projection time. Kernel buckets exclude packing and reader wait and include worker coordination. The ordered score hash resets at each split.

Greedy requests draft tokens from earlier text and verify them in one multi-token pass (speculate.rs). A draft is kept only when the model picks the same token, so the reply does not change. The longest earlier match of the latest tokens supplies the drafts. Predictions are first compared with ordinary steps at no cost, and passes start only when the recorded accuracy promises a gain, in whole tiles of four rows. The policy reads no clock, so a prompt always takes the same steps. ML2_SPEC_NGRAM limits the drafts per pass and 0 turns them off, which comparisons of plain decode speed need. ML2_SPEC_STATS=1 prints the passes and their times. Checkpoints with convolution state and compressed KV do not draft.

Session::prepare_prefix and ml2_prepare_prefix_v1 keep the state of a shared prompt start, such as a system prompt, in a file. A later process reads it instead of evaluating those tokens. Only whole prompt batches count, 48 tokens by default, and a prompt shorter than one batch plus one token keeps nothing. The file is tied to the model digest, the crate version, the CPU settings, the batch size and the exact tokens, and has checksums over header and body. Any difference means evaluating again. It holds about 115 KB per token for Qwen3 1.7B, contains the tokens of the text in readable form and is created for its owner only.

## Background

- [FlashAttention](https://arxiv.org/abs/2205.14135) and [online normalizer calculation](https://arxiv.org/abs/1805.02867) inform the tiled attention.
- [PagedAttention](https://arxiv.org/abs/2309.06180) motivates allocating the history in pages.
- [KIVI](https://arxiv.org/abs/2402.02750) motivates the experimental compressed history.
