# ML2 on Snapdragon

The default GGUF engine uses the [native CPU path](cpu.md). The [KGSL diagnostic](../docs/PHASE_66.md) runs separately from the decoder. A separate [Hexagon runner](hexagon/README.md) accepts a precompiled graph. The [Snapdragon phone trials](../docs/SNAPDRAGON_NATIVE.md) support keeping CPU as default. Sustained qualification remains open. Measurements from the former Vulkan experiment are historical only.

| Input | Execution | If unavailable |
|---|---|---|
| GGUF with ML2_BACKEND=cpu or unset | Native Rust kernels with runtime ARM feature checks | Portable kernels for supported formats |
| GGUF with ML2_BACKEND=adreno | No qualified model dispatch | Fails before opening weights |
| GGUF plus compatible SmolLM2 incremental graph with ML2_BACKEND=htp | Native QNN token loop with KV updates | Explicit failure |
| QNN HTP context and typed tensor files | ml2-htp runs one named graph on the Hexagon backend | Explicit error, no substitution |

See [native routing and qualification](../docs/NATIVE_EXECUTION.md) for ML2_BACKEND=auto, graph bindings, the CPU experiments and limitations.

## Adreno

Build the standalone marker diagnostic with `bash scripts/verify-arm-phone.sh`. The script packages the Android binaries and runs emulated CPU checks. It never submits a command on a phone. See [Phase 66](../docs/PHASE_66.md) for the explicit shell and connector calls, the supported chip ID and evidence requirements.

The Rust CPU path owns parsing, verification, tokenization, activation packing, projections, attention, KV, sampling and scheduling. The legacy OpenCL implementation has been removed. The prior [phone results](../docs/SNAPDRAGON_NATIVE.md) remain historical measurements.

## Qualification still required

1. Verify command completion in the target process, then verify a shader and guarded readback on the installed GPU revision.
2. Before routing model work to the GPU, compare outputs and logits with CPU and measure initialization, memory, transfers, synchronization and sustained decode.
3. For HTP, verify raw tensors against the converted graph's reference. Measure quality separately from graph latency. The [Hexagon runner](hexagon/README.md) expects externally compiled contexts.
