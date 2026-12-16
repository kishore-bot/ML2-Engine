# ARM model coverage

All inference logs here are from AArch64 Linux processes under QEMU in WSL. Timing and memory figures reflect emulation. These runs check loading, dispatch and generation only.

The two 135M probes used the ARM64 release binary identified in probe-build.sha256 and full published Q4_0 and IQ4_XS GGUF files. Each ran on cortex-a53, cortex-a76 and max. Both produced token IDs 6144 and 260. For each model the output bytes and the two score hashes remained identical across the three CPU settings. The two different quantizations have different scores.

~~~sh
ML2_PROFILE=1 ML2_TRACE_IDS=1 qemu-aarch64 -cpu cortex-a53 "$ML2" "$GGUF" complete 'The board voted to' 2 4 128
~~~

The Qwen3-4B Q4_K_M probe ran on max using an earlier ARM64 build in this pass, before the final IQ4 dispatch changes. Its 13 prompt IDs include the empty thinking turn from the embedded chat template with thinking disabled. It emitted one token, Hello. This checks basic execution and leaves response quality and sustained performance open.

~~~sh
ML2_TRACE_IDS=1 qemu-aarch64 -cpu max "$ML2" "$QWEN" chat Hi 1 4 128
~~~

The header inventory uses file prefixes for the published [135M](https://huggingface.co/bartowski/SmolLM2-135M-Instruct-GGUF/tree/main), [360M](https://huggingface.co/bartowski/SmolLM2-360M-Instruct-GGUF/tree/main) and [1.7B](https://huggingface.co/bartowski/SmolLM2-1.7B-Instruct-GGUF/tree/main) checkpoints. Each prefix includes the full tensor directory. The tied head, per-layer matrix dimensions, supported storage types, chat template and vocabulary were checked. The token list digest hashes raw token spellings separated by a NUL. The loader always verifies the full file digest against [the pinned table](../../../crates/ml2-decoder/src/profiles/smollm2.rs). Header inspection alone does not validate the remaining weight bytes or establish output quality.

The nonlinear codebook and block layouts follow [GGML definitions](https://github.com/ggml-org/llama.cpp/blob/master/ggml/src/ggml-common.h) and the [GGML reference dequantizers](https://github.com/ggml-org/llama.cpp/blob/master/ggml/src/ggml-quants.c). Native ML2 uses a shared 32-element activation pack for Q4_1 and IQ4_NL, and a 256-element pack for IQ4_XS. Reference-engine score parity remains unverified.
