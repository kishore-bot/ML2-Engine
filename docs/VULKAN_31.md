# Phase 31 | LFM Vulkan projections and ARM math review

> Historical record. The Vulkan implementation was removed. See [current Snapdragon backends](../native/README.md) for the replacement and outstanding checks.

This is an opt-in subset of phase 31, brought forward to test LFM on Vulkan.
Phases 27?30 remain open. The unmodified CPU entry point is still the default.

## Math and threading

The original Q4_0 shader cannot interpret Q4_K grouped scales and minimum
terms or Q6_K signed scales. The experiment used a separate K shader
and a local Vulkan runtime.
The reusable runtime came from the sibling Ml Engine project. No vendor
llama.cpp shaders were copied.

The CPU packs activations directly into mapped storage without allocating
a temporary PackedK array. The two divisions per nonzero block of 256
activation values preserve the rounding of the CPU reference. Folding
the reciprocal into the first division can change a score. The GPU hot
loop uses bit extraction, integer products and ordered fused accumulation.

The Android ARM64 [before](measurements/vulkan31/arm-instructions.txt)
and [after](measurements/vulkan31/arm-final.txt) disassembly counts show
no divide instructions inside the inspected ARM Q4_K and Q6_K tile functions.
The Q4_K GEMM function contained six array helper call sites, and decode
contained two. Explicit vector loads and inline nibble extraction removed
those helper calls. Remaining branch-and-link sites in both Q4 functions
target bounds-check panics. Counts describe static code. They do not predict
speed. The CPU pool and the single Vulkan owner can work concurrently.
A cooperative call records a scheduling opportunity, not measured overlap.

## Evidence

- [83 release workspace tests](measurements/vulkan31/workspace.txt), [25 tensor tests on each of three ARM QEMU profiles](measurements/vulkan31/arm-tests.txt) and [11 runtime and Vulkan tests](measurements/vulkan31/session.txt) passed. Tests include odd rows, unaligned Q6_K blocks, repeated submissions and deliberate numerical errors in gate and down projections.
- [Software Vulkan LFM run](measurements/vulkan31/lfm-isolated.txt) with four CPU threads and eight generated tokens matched CPU text and both score hashes for cold and warm GPU requests. Each used 57 Q4_K and 29 Q6_K calls, including 43 cooperative calls. Both recorded zero failures and 130,855,872 bytes in the Vulkan pool. The upload count stayed at 12. Driver and host allocations are additional.
- The single isolated CPU request took 366 ms, the cold software Vulkan request 696 ms and the warm one 465 ms. Lavapipe runs on CPU. This is a correctness result. ADB had no phone available and no Adreno timing was obtained.
- [Android build hashes](measurements/vulkan31/artifacts.sha256).

Before promoting this route, compare cold and warm latency, battery temperature,
peak PSS and sustained throughput on the same Adreno device. Larger prefill
batches, GPU-resident block chains and automatic device selection remain open.
