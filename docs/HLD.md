# High-level design

ML2 answers one completion or single-turn chat request at a time. The design optimizes for predictable CPU execution and bounded working memory. The original Ml Engine remains the compatibility and experimentation project.

~~~text
apps/cli
  -> ml2-adreno    optional session backend through Qualcomm OpenCL
  -> ml2-runtime   session lifetime, cancellation, sampling, timing
       -> ml2-policy    fresh readings, admission limits, hysteresis
       -> ml2-hardware  CPU selection and Android thermal status
       -> ml2-decoder   checkpoint, tokenizer, layer execution, storage and KV
            -> ml2-policy    system memory probe
            -> ml2-tensor    GGUF, quantization and CPU kernels
                 -> ml2-hardware   topology and CPU capabilities

native/hexagon/ml2-htp
  -> QNN System and QNN HTP    separate compiled graph runner
~~~

Memory ownership follows lifetime. The decoder owns the reader, optional resident weights and small decoded tensor cache. Each request borrows the decoder exclusively and owns its KV pages. Metrics leave the request by value. Model-specific layouts stay inside the decoder. An optional Adreno backend owns buffers for the lifetime of one verified model. Hexagon runs in a separate executable with its own graph format. See [native execution](../native/README.md).

## Research decisions

- [MIT Han Lab AWQ](https://github.com/mit-han-lab/llm-awq) and the [paper](https://arxiv.org/abs/2306.00978) motivate measuring compressed execution on edge devices. ML2 uses the imported GGUF kernels. It performs no AWQ calibration or conversion.
- [PagedAttention](https://arxiv.org/abs/2309.06180) motivates allocating KV incrementally. ML2 uses single-request pages without multi-tenant scheduling or shared prefixes.
- [Online normalizer calculation](https://arxiv.org/abs/1805.02867) informs the grouped attention implementation. The experimental FP32 accumulator can change logits and remains opt-in.
- [llama2.c](https://github.com/karpathy/llama2.c) provided a reference for a small inference entry point. The implementation here derives from the original project Rust sources. No external source was imported from these research links.

## Scope

Only known checkpoint hashes with supported instruction templates enter Session. Requantized files or changed metadata can produce different hashes. The public runtime caps context at 8,192 or the model limit, whichever is smaller. This is a configuration bound, not a long-context qualification result.
