# Adreno projection

The OpenCL C 1.2 entry point `project` evaluates one token against a contiguous GGUF matrix. Launch exactly one 64-item group per output row. Each group handles eight blocks at a time. A partial tile discards inactive blocks before reading any bytes. The group uses 608 bytes of explicit local storage. No optional extensions or subgroup width assumptions are needed.

Bind the arguments in order as weight bytes, packed activation bytes, FP32 output, logical column count, row count and GGML type ID. The last three arguments are unsigned 32-bit scalars. Check the shape and buffer lengths using checked host arithmetic before submitting a job. A kernel cannot infer the byte capacity of its inputs.

| Type | ID | Columns per block | Weight bytes per block | Activation packer | Activation bytes per block |
|---|---:|---:|---:|---|---:|
| Q5_0 | 6 | 32 | 22 | `q8::pack` | 34 |
| Q4_K | 12 | 256 | 144 | `PackedK::pack_gpu` | 260 |
| Q6_K | 14 | 256 | 210 | `PackedK::pack_gpu` | 260 |

Each row holds a positive integer number of whole blocks. Only the matrix repeats across rows. The activation buffer is shared. Use default IEEE arithmetic without relaxed math, signed-zero removal, MAD substitution or reassociation. No half arithmetic is used. The kernel reads binary16 scales through `vload_half` and performs explicit FP32 fused multiply-add operations.

## Correctness checks

Compare every output bit with the single-token Rust `Packed32::dot` or `PackedK::dot` for the same input. Q4_K has separate scale and minimum accumulators. Q6_K keeps integer centering terms in the original eight lanes until the final floating-point reduction. The decoder must reject nonfinite scores and any disagreement before accepting a new matrix.

These raw buffer fixtures can exercise the kernel directly. Every byte in the table is hexadecimal. The multiplier repeats the preceding byte. Use a Q5_0 activation block of `00 3c` followed by 32 bytes of `01`. For K blocks use `00 00 80 3f` followed by 256 bytes of `01`. All activation scales equal one. These are already packed buffers.

| Kind | One weight block in order | Expected score |
|---|---|---:|
| Q5_0 | `00 3c ff ff 00 00 21*16` | -208 |
| Q4_K | `00 3c 00 38 41*4 82*4 21*4 43*128` | 5760 |
| Q6_K | `21*128 e4*64 fe*16 00 3c` | 3328 |

Repeat the activation and weight block nine times for a tail after a full tile. Expect nine times the listed score. Append a second weight row with only the weight scales negated, including the minimum scale for Q4_K. The second output must be the opposite of the first. Also exercise nonuniform data, signed activation extrema, subnormal half scales and cancellation across multiple blocks against the Rust packed oracle. The simple fixtures use exact integers and cannot establish rounding parity alone.

The ignored Rust device test `device_matches_packed_reference_across_reuse_and_tails` exercises the actual driver with three output rows, one, eight and nine blocks, and two activation vectors per matrix. It also checks insufficient budget, overlapping submissions and unchanged buffer accounting on reuse. The [Adreno 810 test](../../docs/measurements/native/device-tests.json) passed on the Nothing Phone (3a) Pro. This covers individual projections only.

## Resident feed-forward chain

Set `ML2_BACKEND=adreno ML2_ADRENO_FFN=1 ML2_PROFILE=1` to request the experimental path on a device with correctly rounded FP32 division and FMA. Set `ML2_ADRENO_BATCH=1` for prefill batches of up to 128 tokens. One block requires matching Q5_0 or Q4_K gate and up matrices and either Q4_K or Q6_K down weights. The hidden width must be divisible by 256.

The decoder uploads packed input once per batch. The GPU computes gate and up using one [OpenCL work-group grid](https://registry.khronos.org/OpenCL/specs/unified/refpages/man/html/clEnqueueNDRangeKernel.html) per matrix, with a separate plane for each token. The activation dispatch combines SwiGLU and Q8_K packing, using one group for each 256-value block across all planes. It overwrites the original input buffer after both projections finish. The down projection reuses gate storage. Only the final down results return to the CPU. The CPU still owns the residual update, normalization, KV state and attention.

The memory budget checks all three weights, device input and outputs and host activation staging before admitting a chain. Unadmitted chains use the earlier projection path. A separate bitwise CPU comparison for each matrix triple and token count checks every output plane on first use. All calls reject nonfinite results. Out-of-range exponent arguments generate a NaN scale that triggers CPU recovery. Source startup, compiler options and hardware math still require device verification.

## ARM64 arithmetic checks

Run `bash native/adreno/host/check-arm64.sh` in WSL with `ANDROID_NDK` set to a Linux Android NDK and `QEMU_AARCH64` set to the emulator executable. The script lowers only the two OpenCL kernel entrypoint calling conventions to the native ARM ABI and links an Android CPU harness. QEMU exercises the work-group arithmetic for all three formats, partial tiles, two input planes, paired projections, signed peak ties, nonfinite recovery and three planes of packed activations followed by down projection. The decoder tests separately reject a bad second plane after successful single-token execution. Device qualification still requires real OpenCL dispatch, power and timing measurements.
