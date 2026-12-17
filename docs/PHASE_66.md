# Phase 66 — Custom Adreno compute runtime

**Status on 2026-12-16** — The [Rust compute crate](../crates/ml2-compute) runs integer kernels in a CPU simulator and emits A8xx machine code for offline validation. The connector has separate read-only and write diagnostics. No phone was attached during verification. Adreno inference remains disabled and model inference stays on its existing CPU path. This crate has no external dependencies.

## Check device access from the connector

Call `Ml2Model.probeAdreno()` on a worker in the process that will run inference. No model needs to be open. A shell process can have different permissions under [Android's application sandbox](https://source.android.com/docs/security/app-sandbox).

The [probe](../crates/ml2-compute/src/device.rs) opens `/dev/kgsl-3d0` read-only on Android ARM64. If it is a character device, the [KGSL binding](../crates/ml2-compute/src/device/kgsl.rs) requests device info and compatibility versions, then closes the descriptor. It reads the optional display label separately from `/sys/class/kgsl/kgsl-3d0/gpu_model`. No contexts, mappings or compute commands are requested.

Nothing's [C5.0 release](https://github.com/NothingOSS/android_kernel_msm-6.1_nothing_sm7635/blob/3d3cb5eb8ede79a603b818284451ad9c123e6d4a/README.md) covers build `261023-2146`. The [earlier phone inspection](SNAPDRAGON_OPTIMIZATION.md) recorded a later build `261106-1007` and the label `Adreno810v1`. The published [Volcano device tree](https://github.com/NothingOSS/android_kernel_msm-6.1_nothing_sm7635/blob/3d3cb5eb8ede79a603b818284451ad9c123e6d4a/vendor/qcom/proprietary/graphics-devicetree/gpu/volcano-gpu.dtsi) and [driver list](https://github.com/NothingOSS/android_kernel_msm-6.1_nothing_sm7635/blob/3d3cb5eb8ede79a603b818284451ad9c123e6d4a/vendor/qcom/opensource/graphics-kernel/adreno-gpulist.h) reference Gen8 3.0. Treat this as a candidate until the installed chip, driver and instruction set are established.

The [Adreno property handler](https://github.com/NothingOSS/android_kernel_msm-6.1_nothing_sm7635/blob/3d3cb5eb8ede79a603b818284451ad9c123e6d4a/vendor/qcom/opensource/graphics-kernel/adreno.c) returns the raw chip ID. Preserve it in hexadecimal. The [KGSL header](https://github.com/NothingOSS/android_kernel_msm-6.1_nothing_sm7635/blob/3d3cb5eb8ede79a603b818284451ad9c123e6d4a/vendor/qcom/opensource/graphics-kernel/include/uapi/linux/msm_kgsl.h) freezes the driver compatibility number at 3.14. The [version handler](https://github.com/NothingOSS/android_kernel_msm-6.1_nothing_sm7635/blob/3d3cb5eb8ede79a603b818284451ad9c123e6d4a/vendor/qcom/opensource/graphics-kernel/kgsl.c) also reports a device version. Neither number qualifies a feature or identifies the installed firmware.

| Kotlin result | What it establishes |
|---|---|
| `UNSUPPORTED_PLATFORM` | This build ran outside Android ARM64. |
| `MISSING`, `DENIED`, `OPEN_FAILED` | The process could not open or verify the node. Record the optional OS error. |
| `UNVERIFIED` | The node opened. Check `identity.infoError` and `identity.versionError` individually. A successful lookup supplies `deviceId` and `chipId` or the `compatibility` tuple. No result establishes command submission. |

In C, initialize `ml2_gpu_probe probe = { .size = sizeof(probe), .version = ML2_ABI_VERSION };` and call `ml2_gpu_probe_v1(&probe)`. On `ML2_OK`, read `probe.access` and use `label_length` for the optional label. For `ML2_GPU_UNVERIFIED` check `info_error` and `version_error`. Zero indicates success, positive values are OS errors and −1 indicates an invalid response. Other access states skip both queries.

## Explicit command submission diagnostic

The [Rust diagnostic](../crates/ml2-compute/src/device/submission.rs) and [Android binding](../crates/ml2-compute/src/device/submission/android.rs) implement one fixed command. Neither accepts a command stream or GPU address from the caller. The normal model path and read-only probe never invoke it. The legacy OpenCL backend, feature flag, device tests and build commands have been removed.

1. Open the character device for reading and writing. Check both properties on that descriptor. Restrict this experiment to raw chip ID `0x44010000` from the low 32 bits of [Mesa's Adreno 810 entry](https://chromium.googlesource.com/external/gitlab.freedesktop.org/mesa/mesa/%2B/f1ec46beaa6739fb15de953e6f4dc679b4e8c07f/src/freedreno/common/freedreno_devices.py) and the pinned KGSL driver compatibility pair 3.14. This is a candidate ID. The phone may report a different revision. A display label alone cannot enable the test.
2. Allocate a writable result page and a GPU-read-only command page with [GPUMEM_ALLOC_ID](https://github.com/NothingOSS/android_kernel_msm-6.1_nothing_sm7635/blob/3d3cb5eb8ede79a603b818284451ad9c123e6d4a/vendor/qcom/opensource/graphics-kernel/kgsl.c). Use the actual CPU page size and each returned mapping footprint. Reject unexpected cache modes, sizes and addresses.
3. Create a context with per-context timestamps. Submit a 16-byte [PM4 type 7 packet](https://github.com/NothingOSS/android_kernel_msm-6.1_nothing_sm7635/blob/3d3cb5eb8ede79a603b818284451ad9c123e6d4a/vendor/qcom/opensource/graphics-kernel/adreno_pm4types.h) using KGSL GPU_COMMAND. The [Gen8 memory write](https://github.com/NothingOSS/android_kernel_msm-6.1_nothing_sm7635/blob/3d3cb5eb8ede79a603b818284451ad9c123e6d4a/vendor/qcom/opensource/graphics-kernel/adreno_gen8_ringbuffer.c) targets the second word of the result page. Wait for the returned timestamp with a 2,000 ms timeout. No command is retried on failure.
4. Require the expected word and all three guard words. Detach the context before releasing mappings and allocations. Driver cleanup may take longer than the wait. Failed cleanup prevents success. If both completion and context teardown are uncertain, leave allocation teardown to the driver.

Use `Ml2Model.checkAdrenoSubmission()` from a worker in the intended application process. The C equivalent is `ml2_gpu_check_submission_v1` with a size- and version-initialized `ml2_gpu_submission`. Check both the ABI return value and the stage. Only stage 0 reports verified marker completion. Other stages indicate unsupported platform, open, identity, allocation, mapping, context creation, submission, wait, readback or cleanup failure.

For an independent shell check, build with `bash scripts/verify-arm-phone.sh`. The script leaves `target/arm-phone/kgsl_marker` on the host. Once deployed, run `./kgsl_marker --submit-marker` under ordinary shell permissions. Record the status, raw identity, Android build and kernel version. A successful result verifies one command-processor write in that process. It does not verify shader dispatch, model execution, speed or application permissions.

Host and emulated ARM tests use a fake driver to check packet parity, 64-bit addressing, guard corruption, timeout handling and resource release. The standalone host command reports unsupported platform. The Android ARM64 build and C layout assertions passed. No physical result is available.

### Check the ARM64 interface layout

The [C23 assertions](../native/abi/check_kgsl.c) verify the request number, property IDs, structure sizes and offsets against Nothing's pinned header. This optional compile check uses NDK r30 and has no effect on the regular offline build.

~~~sh
mkdir -p target/phase64-arm
header=target/phase64-arm/sm7635-msm_kgsl.h
curl -fsS 'https://raw.githubusercontent.com/NothingOSS/android_kernel_msm-6.1_nothing_sm7635/3d3cb5eb8ede79a603b818284451ad9c123e6d4a/vendor/qcom/opensource/graphics-kernel/include/uapi/linux/msm_kgsl.h' -o "$header"
echo "0509a1a38c99d4b0dde881069eea0475b77f07ab250cbe0a02cfc8a7984ed00b  $header" | sha256sum -c -
cc="$ANDROID_NDK/toolchains/llvm/prebuilt/linux-x86_64/bin/aarch64-linux-android30-clang"
"$cc" -std=c23 -fsyntax-only -Wall -Werror -I target/phase64-arm native/abi/check_kgsl.c
~~~

## Offline Adreno machine code

The [Rust encoder](../crates/ml2-compute/src/kernel/a8xx.rs) emits a candidate A8xx shader through `Kernel::emit_a8xx()`. It shares validation and register allocation with the CPU compiler. Its supported form is a bounds guard, two input loads into distinct registers, one or more wrapping i32 additions or subtractions, and a single output store. Multiplication and division are rejected. The separate `compile(Target::Adreno)` execution request still returns `UnsupportedTarget`.

[Mesa's device table](https://chromium.googlesource.com/external/gitlab.freedesktop.org/mesa/mesa/%2B/f1ec46beaa6739fb15de953e6f4dc679b4e8c07f/src/freedreno/common/freedreno_devices.py) classifies Adreno 810 as A8xx. ML2 uses the public descriptions for [branches](https://chromium.googlesource.com/external/gitlab.freedesktop.org/mesa/mesa/%2B/f1ec46beaa6739fb15de953e6f4dc679b4e8c07f/src/freedreno/isa/ir3-cat0.xml), [arithmetic](https://chromium.googlesource.com/external/gitlab.freedesktop.org/mesa/mesa/%2B/f1ec46beaa6739fb15de953e6f4dc679b4e8c07f/src/freedreno/isa/ir3-cat2.xml) and [global memory](https://chromium.googlesource.com/external/gitlab.freedesktop.org/mesa/mesa/%2B/f1ec46beaa6739fb15de953e6f4dc679b4e8c07f/src/freedreno/isa/ir3-cat6.xml) as offline references. The [compiler settings](https://chromium.googlesource.com/external/gitlab.freedesktop.org/mesa/mesa/%2B/f1ec46beaa6739fb15de953e6f4dc679b4e8c07f/src/freedreno/ir3/ir3_compiler.c) and [operand delay rules](https://chromium.googlesource.com/external/gitlab.freedesktop.org/mesa/mesa/%2B/f1ec46beaa6739fb15de953e6f4dc679b4e8c07f/src/freedreno/ir3/ir3_delay.c) informed the delay slots. Actual scheduling, reconvergence, cache behavior and register setup remain unverified on silicon. The Rust crate has no Mesa dependency.

| Proposed dispatch state | Convention |
|---|---|
| Workgroup | 64 lanes along X. The local X ID is in `r0.x` and the group X ID is in `r1.x`. |
| Constants | `c0.xy`, `c0.zw` and `c1.xy` hold the left, right and output base addresses as low/high pairs. `c1.z` holds the element count. |
| Memory | The layout checks nonzero aligned bases, byte ranges, output overlap and lengths from 1 through 2²⁹. The index is checked before scaling by four, so the largest in-range byte offset fits a signed 32-bit register. |
| Binary | Vector addition emits 17 little-endian 64-bit instructions including END and 15 alignment NOPs, totaling 256 bytes. The image contains no command stream or device mappings. |

### Reproduce the binary

The exporter creates a new file and refuses to replace an existing one. From the repository root in Linux or WSL, run the following with a fresh output directory.

~~~sh
out=$(mktemp -d)
cargo run --locked --release -p ml2-compute --example vector_add -- emit-a8xx "$out/vector_add.bin"
sha256sum "$out/vector_add.bin"
~~~

The x86-64 and emulated AArch64 exports both produced `5743cced7bbe823928ec5639c30318c555921368da4f0dd8be0acaa70d96779d`. The [Rust tests](../crates/ml2-compute/tests/a8xx.rs) decode bytes with a scalar model and verify the addresses and results of vector addition and a two-operation subtraction kernel. They include partial groups, a carry across a 32-bit address boundary and the last group at the length limit.

### Independently check the encoding

The optional [Python checker](../scripts/check-adreno-isa.py) uses Python 3.10+ and five XML files from the [pinned ISA directory](https://chromium.googlesource.com/external/gitlab.freedesktop.org/mesa/mesa/%2B/f1ec46beaa6739fb15de953e6f4dc679b4e8c07f/src/freedreno/isa/). Supply a local copy of that directory as `isa`. This workspace cached it in `target/phase66-check/isa`. The checker verifies each XML digest before parsing and checks every instruction field against the expected vector-add sequence. It rejected all 2,048 single-bit changes and four length changes.

~~~sh
isa=target/phase66-check/isa
python3 -B scripts/check-adreno-isa.py "$isa" "$out/vector_add.bin" --mutations
~~~

## CPU reference implementation

* The [compiler](../crates/ml2-compute/src/kernel.rs) accepts a guarded one-dimensional index, two linear i32 inputs, wrapping addition, subtraction and multiplication, and a final store. It validates single assignment and reuses eight registers based on last use. Invalid references, unsupported layouts, division, register exhaustion and executable Adreno requests produce errors. A separate source interpreter evaluates each operation using widened integers and truncates to i32. It bypasses register allocation and instruction selection.
* The [simulator](../crates/ml2-compute/src/simulator.rs) checks buffer ownership, bounds and output aliasing. Its byte budget covers buffer payloads and staged outputs. Launches use groups of 1–256 lanes. A single queue orders up to 64 commands across streams. Waiting runs work on the caller. Polling only observes the event.
* Queued commands retain buffers and block host transfers until release. Cancellation is checked at workgroup boundaries and before publishing results. Failed dependencies prevent execution. Dropping the simulator cancels pending work.

## Reproduce the checks

~~~sh
cargo test --locked --release -p ml2-compute
cargo run --locked --release -p ml2-compute --example vector_add -- cpu-simulator
cargo run --locked --release -p ml2-compute --example vector_add -- adreno
~~~

The last command deliberately exits with failure while the device target is unsupported. It must report `fallback=false`, `executed=false` and `device_dispatches=0`.

| Check | Observed result |
|---|---|
| Linux x86-64 and emulated AArch64 Linux (QEMU) | All 18 compute tests passed on each, including 1,440 comparisons between source and compiled instructions. The example ran lengths 1, 63, 64, 65, 128 and 1025 three times each with 64 lanes per group. Every result matched the interpreter and scalar wrapping addition, both guards survived and live buffer bytes returned to zero. |
| Strict Adreno request on host and QEMU | Unsupported platform and target, zero dispatches. |
| Android ARM64 API 30, NDK r30 | Verified the pinned KGSL layout and cross-built the example, C client and JNI library. No device execution or performance measurement. |

## Remaining device work

Record the phone build, kernel version and connector result under ordinary permissions. Obtain matching interface documentation and establish the exact GPU revision before attempting to use the experimental image. Confirm the dispatch state and synchronization rules for that revision. Run the fixed marker diagnostic in the connector process to verify context creation, memory allocation and mapping, submission, completion and cleanup on that device. If access or documentation is unavailable, record the limitation and keep the GPU disabled.

Require confirmed device execution with fallback disabled on the same vector lengths and guard checks before adding inference kernels. The [phase checklist](../PHASES.md#phase-66--custom-adreno-compute-runtime) tracks the remaining work.
