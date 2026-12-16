# Native ARM64 CPU execution

ML2 runs GGUF matrix products directly in the Android process. Rust NEON intrinsics and feature-guarded assembly emit ARM instructions. The CPU needs no vendor SDK. The detector checks features exposed to the process, so a Snapdragon name alone cannot enable an instruction.

| Weights | Native path on little-endian ARM64 |
| --- | --- |
| Q4_0, Q5_0, Q8_0 | SDOT when available. Otherwise use NEON widening multiplies for each group of four signed products. |
| Q5_0, optional resident panels | Four expanded weight rows share the Q8 activation loads and scale conversion. Use SDOT or NEON while preserving eight scalar accumulation lanes per row. |
| Q4_K and Q5_K | Single-row affine kernels select I8MM USDOT, SDOT or widening NEON. Q4_K also has optional paired-row kernels. |
| Q6_K | A whole-row kernel reuses sums of 16 activations for the signed zero point. Decode and multi-token paths share the same eight-lane reduction. SDOT and widening NEON have independent feature guards. |

The portable scalar paths remain available. Compatibility-mode reductions that change accumulation order retain their own dispatch. Paired-row ARM kernels remain opt-in. [SM7635 settings](../docs/PHASES_33_42.md) now select cache sizing, split decode with multiple workers and multi-token prefill on supported CPUs. See the [measurement protocol](../docs/PHASE_19_26_ABLATION.md) for controls. Its historical results predate these CPU changes.

## Memory and qualification

With the default zero repacking budget, Q5_0 uses the original packed GGUF layout. Setting ML2_REPACK_MIB to a positive number permits the decoder to cache selected resident Q5_0 matrices within the configured budget and available memory. Four rows of 32 weights require 144 bytes per repacked panel including scales, versus 88 bytes in the source. The original buffer stays resident. Repacking can increase bandwidth pressure and is unsuitable for some workloads. This option has no effect on Q4_K or Q6_K.

For a device comparison, record the model digest, output hash, thread count, request time, panel_calls and repack time with ML2_PROFILE=1. Confirm panel_calls increases for a Q5_0 matrix before attributing changes to repacking. Measure timing separately with profiling disabled. Compare cold and repeated requests because expansion happens lazily.
