# Low-level design

## Native dispatch

The [Snapdragon design](../native/README.md) covers driver loading, scratch ownership, CPU fallback and graph format boundaries. The existing Q5Backend trait admits Q5_0 and K-quant projections. It permits at most one outstanding launch. The optional Adreno crate implements this interface. The HTP executable selects a named graph and binds typed tensors independently.

## Lifecycle

1. Config validates sizes before file access. Control checks memory and Android status. Model opening verifies the full file digest and builds an index of page digests. A separate vocabulary shares its tokenizer through Arc.
2. The runtime formats chat control IDs separately from user content. It reserves the requested output before admitting the prompt and sizes workspace for reachable positions. The worker count can shrink and recover within the configured limit.
3. A request owns per-layer attention pages or convolution state. The decoder processes contiguous prompt batches and then single-token updates. Direct greedy prediction scans scores in order without a second vocabulary copy. Parallel head evaluation reuses one row within each request. The sampler keeps the lowest ID on ties, accepts negative infinity masks and rejects NaN, positive infinity and empty distributions.
4. The sink receives bytes that can split UTF-8 code points. Returning false or setting the cancellation flag stops work at a cooperative boundary. Already emitted bytes cannot be recalled. Dropping the request releases its sequence state on error or success. Session::trim releases cached weights between requests.
5. Metrics distinguish model opening, request latency and first emitted token. Estimated workspace and retained model bytes exclude some process overhead and do not measure peak RSS. Weight bytes are logical reader counts and may include a full retention reload.

## Memory and scheduling

The reader overlaps file I/O with compute through two reusable tiles and bounded channels. Streaming verifies 64 KiB pages, including partial boundaries. Each digest costs 32 bytes per page. Resident reads avoid rehashing. Small decoded tensors use offsets as hash keys and evict the oldest use under a byte limit. A doubly linked list of offsets gives expected constant-time promotion and eviction per victim. KV uses 16 positions per page with FP16 keys and values. A partial last page wastes at most 15 positions per attention layer.

Control caches one decision per second. A severe Android thermal status or RAM below the reserve stops work. Recovery requires fresh readings. CPU kernels rely on detected instruction support. No device-specific speed claim follows from CPU feature detection.

## Failure boundaries

Errors propagate through Result. Session maps decoder diagnostics to Error::Model, separates invalid configuration, policy stops, cancellation and invalid scores. Callers must reopen a changed checkpoint. Store weights in immutable versioned files. API examples and regression tests live under crates/ml2-runtime/tests.

## CPU hot path

Plan::compile resolves layer and mixer offsets once per verified checkpoint. BatchWorkspace recycles the final hidden row after projection, reuses the same buffers across layers and releases surplus rows when decoding narrows to one token. Queries, convolution projections and feed-forward gates share scratch. Each attention step shares rotary coefficients among heads. Residual updates consume projection results directly.

Session::open_with_kernels exposes split decode, multi-token processing and forced streaming. When free RAM covers the reserve and headroom, opening keeps up to a 1 GiB checkpoint during verification. This ceiling applies to eager retention only. Admission rechecks memory against the actual request workspace and may evict or reload weights. Streaming skips both retention steps.

RequestContext::greedy_token consumes the hidden row. Full logits remain available through the alternative logits method. Session::enable_profiling splits phase counters after the first output head. A new request resets all counters. Head time is included in projection time. Kernel buckets exclude packing and reader wait and include worker coordination. The ordered score hash resets at each split.
