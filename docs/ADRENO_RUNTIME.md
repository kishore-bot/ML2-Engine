# Custom Adreno compute runtime

**Device status on 2026-12-17** — An ordinary Android shell on the Nothing Phone (3a) Pro, A059P, returned chip ID `0x44010000` and KGSL versions `[3,14,3,1]`. The guarded marker passed with timestamp 1 and CPU fallback disabled. The Android application process still needs a separate test. The [SmolLM2 GPU experiment](ADRENO_SMOL.md) ran all 30 layers on the phone. Automatic routing remains on CPU.

**Second chip on 2026-12-25** — The Adreno 732 of a Xiaomi Pad 7 runs the same shaders. It reports chip ID `0x43030B00` and KGSL `[3,14,3,1]`, and Mesa lists it as a second generation A7xx part. All ten shader checks passed, also in 20 further rounds while the screen was animating. The SmolLM2 graph gave the same 12 tokens as on the Adreno 810, with a largest relative L2 error of 0.0000033 against the CPU. The instructions used here are encoded the same way on A7xx and A8xx. The engine reads the chip ID and picks the state around a dispatch by generation. The commands for the Adreno 810 are unchanged, and it has not been run again since. Replies from Q8_0 models now share their work with this GPU, see [below](#rows-of-a-reply-beside-the-cpu).

## Check device access from the connector

Call `Ml2Model.probeAdreno()` on a worker in the process that will run inference. No model needs to be open. A shell process can have different permissions under [Android's application sandbox](https://source.android.com/docs/security/app-sandbox).

The [probe](../crates/ml2-compute/src/device.rs) opens `/dev/kgsl-3d0` read-only on Android ARM64. If it is a character device, the [KGSL binding](../crates/ml2-compute/src/device/kgsl.rs) requests device info and compatibility versions, then closes the descriptor. It reads the optional display label separately from `/sys/class/kgsl/kgsl-3d0/gpu_model`. No contexts, mappings or compute commands are requested.

Nothing's [C5.0 release](https://github.com/NothingOSS/android_kernel_msm-6.1_nothing_sm7635/blob/3d3cb5eb8ede79a603b818284451ad9c123e6d4a/README.md) covers build `261023-2146`. The [earlier phone inspection](https://github.com/kishore-bot/ML2-Engine/blob/585ed7b/docs/SNAPDRAGON_OPTIMIZATION.md) recorded a later build `261106-1007` and the label `Adreno810v1`. The published [Volcano device tree](https://github.com/NothingOSS/android_kernel_msm-6.1_nothing_sm7635/blob/3d3cb5eb8ede79a603b818284451ad9c123e6d4a/vendor/qcom/proprietary/graphics-devicetree/gpu/volcano-gpu.dtsi) and [driver list](https://github.com/NothingOSS/android_kernel_msm-6.1_nothing_sm7635/blob/3d3cb5eb8ede79a603b818284451ad9c123e6d4a/vendor/qcom/opensource/graphics-kernel/adreno-gpulist.h) reference Gen8 3.0. The device run used build `C5.0-261106-1007` and kernel `6.1.172-android14-11-g4538f521463f-ab16467005`. The public sources describe a different build.

The [Adreno property handler](https://github.com/NothingOSS/android_kernel_msm-6.1_nothing_sm7635/blob/3d3cb5eb8ede79a603b818284451ad9c123e6d4a/vendor/qcom/opensource/graphics-kernel/adreno.c) returns the raw chip ID. Preserve it in hexadecimal. The [KGSL header](https://github.com/NothingOSS/android_kernel_msm-6.1_nothing_sm7635/blob/3d3cb5eb8ede79a603b818284451ad9c123e6d4a/vendor/qcom/opensource/graphics-kernel/include/uapi/linux/msm_kgsl.h) freezes the driver compatibility number at 3.14. The [version handler](https://github.com/NothingOSS/android_kernel_msm-6.1_nothing_sm7635/blob/3d3cb5eb8ede79a603b818284451ad9c123e6d4a/vendor/qcom/opensource/graphics-kernel/kgsl.c) also reports a device version. Neither number qualifies a feature or identifies the installed firmware.

| Kotlin result | What it establishes |
|---|---|
| `UNSUPPORTED_PLATFORM` | This build ran outside Android ARM64. |
| `MISSING`, `DENIED`, `OPEN_FAILED` | The process could not open or verify the node. Record the optional OS error. |
| `UNVERIFIED` | The node opened. Check `identity.infoError` and `identity.versionError` individually. A successful lookup supplies `deviceId` and `chipId` or the `compatibility` tuple. No result establishes command submission. |

In C, initialize `ml2_gpu_probe probe = { .size = sizeof(probe), .version = ML2_ABI_VERSION };` and call `ml2_gpu_probe_v1(&probe)`. On `ML2_OK`, read `probe.access` and use `label_length` for the optional label. For `ML2_GPU_UNVERIFIED` check `info_error` and `version_error`. Zero indicates success, positive values are OS errors and −1 indicates an invalid response. Other access states skip both queries.

## Explicit command submission diagnostic

The [Rust diagnostic](../crates/ml2-compute/src/device/submission.rs) and [Android binding](../crates/ml2-compute/src/device/submission/android.rs) implement a fixed marker and a separate set of closed shader diagnostics. Neither accepts a command stream or GPU address from the caller. The normal model path and read-only probe never invoke it. The legacy OpenCL backend, feature flag, device tests and build commands have been removed.

1. Open the character device for reading and writing. Check both properties on that descriptor. Accept the raw chip IDs of [this list](#which-chips). Every other chip is refused, including related ones. The one of the Adreno 810 comes from the low 32 bits of [Mesa's entry](https://chromium.googlesource.com/external/gitlab.freedesktop.org/mesa/mesa/%2B/f1ec46beaa6739fb15de953e6f4dc679b4e8c07f/src/freedreno/common/freedreno_devices.py) and the pinned KGSL driver compatibility pair 3.14. The two tested devices reported `0x43030B00` and `0x44010000`. A display label alone cannot enable the test.
2. Allocate a writable result page and a GPU-read-only command page with [GPUMEM_ALLOC_ID](https://github.com/NothingOSS/android_kernel_msm-6.1_nothing_sm7635/blob/3d3cb5eb8ede79a603b818284451ad9c123e6d4a/vendor/qcom/opensource/graphics-kernel/kgsl.c). Use the actual CPU page size and each returned mapping footprint. Reject unexpected cache modes, sizes, repeated IDs and aliases before the second mapping. A repeated allocation ID is released once.
3. Create a context and check the returned preamble, no-GMEM and per-context timestamp flags before submission. Submit a 16-byte [PM4 type 7 packet](https://github.com/NothingOSS/android_kernel_msm-6.1_nothing_sm7635/blob/3d3cb5eb8ede79a603b818284451ad9c123e6d4a/vendor/qcom/opensource/graphics-kernel/adreno_pm4types.h) using KGSL GPU_COMMAND. The [Gen8 memory write](https://github.com/NothingOSS/android_kernel_msm-6.1_nothing_sm7635/blob/3d3cb5eb8ede79a603b818284451ad9c123e6d4a/vendor/qcom/opensource/graphics-kernel/adreno_gen8_ringbuffer.c) targets the second word of the result page. Wait for the returned timestamp with a 2,000 ms timeout. No command is retried on failure.
4. Require the expected word and all three guard words. Detach the context before releasing mappings and allocations. Driver cleanup may take longer than the wait. Failed cleanup prevents success. If both completion and context teardown are uncertain, leave allocation teardown to the driver.

Use `Ml2Model.checkAdrenoSubmission()` from a worker in the intended application process. The C equivalent is `ml2_gpu_check_submission_v1` with a size- and version-initialized `ml2_gpu_submission`. Check both the ABI return value and the stage. Only stage 0 reports verified marker completion. Other stages indicate unsupported platform, open, identity, allocation, mapping, context creation, submission, wait, readback or cleanup failure.

For an independent shell check, build with `bash scripts/verify-arm-phone.sh`. The script leaves `target/arm-phone/kgsl_marker` on the host. Once deployed, run `./kgsl_marker --submit-marker` under ordinary shell permissions. Record the status, raw identity, Android build and kernel version. A successful result verifies one command-processor write in that process. It does not verify shader dispatch, model execution, speed or application permissions.

Host and emulated ARM tests use a fake driver to check packet parity, 64-bit addressing, guard corruption, timeout handling and resource release. The standalone host command reports unsupported platform. The Android ARM64 build and C layout assertions passed. The phone returned `marker_verified=true`, `shader_dispatches=0`, `model_dispatches=0`, `fallback=false`.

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

## Closed shader diagnostic

The [final phone transcript](https://github.com/kishore-bot/ML2-Engine/blob/585ed7b/docs/measurements/sm7635-1217/kgsl.txt) records two complete passes of ten fixed shader checks. All output and guard checks passed, including 127 elements across two workgroups. Each operation created a new KGSL context, so timestamp 1 is local to each check. These diagnostic runs are separate from the subsequent full-model test.

The first hardware test failed at readback. An instrumented build found 3 correct results, 61 untouched outputs and no changes outside the output. The encoder and simulator had both put the group ID in per-lane register `r1.x`. We changed the device configuration and instruction input to shared slot 192, following the [workgroup ID lowering](https://chromium.googlesource.com/external/gitlab.freedesktop.org/mesa/mesa/%2B/f1ec46beaa6739fb15de953e6f4dc679b4e8c07f/src/freedreno/ir3/ir3_compiler_nir.c) and [register layout](https://chromium.googlesource.com/external/gitlab.freedesktop.org/mesa/mesa/%2B/f1ec46beaa6739fb15de953e6f4dc679b4e8c07f/src/freedreno/ir3/ir3.h). The simulator now poisons the old location, and the packet and XML checks independently require slot 192.

The [example](../crates/ml2-compute/examples/kgsl_shader.rs) accepts a single kernel name. Its [command builder](../crates/ml2-compute/src/device/submission/shader.rs) puts generated instructions and commands in disjoint regions of a GPU-read-only page. One private data page holds deterministic inputs, outputs and guard words. The caller cannot pass addresses, binaries, dimensions or command packets. Each launch uses one or two 64-lane workgroups and the marker's timestamp deadline, and needs an Adreno 732 or 810. Every expected output must be written. Changes to input or guard words fail the check.

The implementation uses public [register definitions](https://chromium.googlesource.com/external/gitlab.freedesktop.org/mesa/mesa/%2B/f1ec46beaa6739fb15de953e6f4dc679b4e8c07f/src/freedreno/registers/adreno/a6xx.xml), [PM4 fields](https://chromium.googlesource.com/external/gitlab.freedesktop.org/mesa/mesa/%2B/f1ec46beaa6739fb15de953e6f4dc679b4e8c07f/src/freedreno/registers/adreno/adreno_pm4.xml), [compute dispatch examples](https://chromium.googlesource.com/external/gitlab.freedesktop.org/mesa/mesa/%2B/f1ec46beaa6739fb15de953e6f4dc679b4e8c07f/src/freedreno/computerator/a6xx.cc) and [special-function encodings](https://chromium.googlesource.com/external/gitlab.freedesktop.org/mesa/mesa/%2B/f1ec46beaa6739fb15de953e6f4dc679b4e8c07f/src/freedreno/isa/ir3-cat4.xml). These sources are references only. The runtime links no graphics library.

Build with `bash scripts/verify-arm-phone.sh`. Use `./kgsl_shader vector` on the supported device after the marker succeeds. Check each stage separately and stop at the first error. The sequence is `vector`, `vector-tail`, `vector-groups`, `residual`, `tail`, `gate`, `matvec`, `rms`, `softmax`, `attention`. The vector cases use the integer interpreter as the oracle, including overflow and a 63-element tail. The four-column FP32 attention check issues scaled key/query multiplication, stable softmax and a transposed value projection. The three dispatches share one private data page and return all intermediate results for inspection. RMSNorm, softmax and attention allow absolute error up to 1e-5. The other checks require exact bits.

## What differs on A7xx

| State | A7xx | A8xx |
|---|---|---|
| Before each launch | `CACHE_INVALIDATE7`, and zero in `0xAB02` (shared constants), `0xA9BE` (hysteresis) and `0xA9C5`, which another process may have changed | Not written |
| Instructions loaded ahead | At most 127 units of 128 bytes, because Mesa saw hangs with 128 | Same limit |
| Register footprint `6 << 7` | `r0` to `r5`, scalar slots 0 to 23. The encoder uses slots up to 21 | One more low bit exists for this field |
| Wait between an ALU result and its use by the next ALU instruction, and by a load, store or branch | 2 and 5 cycles | 3 and 6 cycles |

### Handoff between CPU and GPU

A throwaway probe on the Adreno 732 timed one 64-lane launch from the CPU's release to its result being visible to the CPU. The CPU changed the input every time and found no stale result in about 8,000 launches.

| Method | Median |
|---|---:|
| One KGSL submission per launch | 60 to 86 µs |
| The same after 1 ms without GPU work | about 380 µs |
| All launches submitted once, each waiting for a flag in shared memory (`CP_WAIT_REG_MEM`) | 3 to 9 µs |

The waiting GPU stays awake. What that costs in power has not been measured.

## Rows of a reply beside the CPU

A reply is limited by how fast the CPU reads the weights, and the GPU has its own path to memory. The GPU therefore computes the last rows, a [measured share](#which-chips) that starts at 60% on the Adreno 732, of each Q4_0, Q8_0, Q4_K or Q6_K matrix of 2 MB or more while the CPU computes the rest. This applies to passes of one token. Prompts and guess-ahead passes stay on the CPU. `ML2_BACKEND=cpu` turns it off.

* **Weights.** KGSL maps the engine's own copy, so there is no second one. The file format is the interleaved layout of the CPU kernels.
* **Same bits.** The CPU adds each block with one fused multiply-add. This GPU has none, so the kernels ([Q8_0](../crates/ml2-compute/src/kernel/a8xx/rows.rs), [Q4_K and Q6_K](../crates/ml2-compute/src/kernel/a8xx/rows/k.rs)) compute the exact errors of the product and the sum and round once. A [test](../crates/ml2-compute/src/device/submission/rows/tests.rs) runs all of them, with the commands of a token, in a small simulator and compares every bit with the CPU kernels. The first whole token it computes is compared with the CPU row by row. A difference stops the GPU until the model is loaded again.
* **Commands.** The first token teaches the order of the jobs. After that each token is [one submission](../crates/ml2-compute/src/device/submission/rows.rs), and every job waits for the CPU to write its activation.
* **Choosing the word.** After the first few words the GPU also estimates the last 85% of the vocabulary rows in the first pass over a Q8_0 or Q6_K output matrix. It reads the copy of the top four bits that the CPU uses, so there is no second one. The first pass it computes has to match the CPU bit by bit. The CPU still scores the rows that are left from the original weights, so the word is that of a full pass. This is a session and a submission of its own, after the layers. In a test build that compared every pass, about 1,300 passes matched while a second reply used the GPU and the screen was scrolling.
* **Two programs.** Only one session at a time uses the GPU, because a job waits there for its CPU, and two sessions would wait for each other. A session locks the KGSL device file (`flock`) for each token without waiting. If another one has it, the CPU computes that token. The lock works between apps, costs 4 µs and ends with the process. With two programs on the Pad 7 (5 threads each) a token took 20 ms (Q4_K_M) and 47 to 49 ms (Q8_0), against 74 and 72 ms without the lock. Programs with ML2 0.3.0 do not take the lock.
* **Priority.** The context has the lowest KGSL priority. With the normal one, small jobs of another process waited up to 34 ms behind a token, and once 2 s when the reply process was stopped in the middle of one. With the lowest, the longest wait was 5 ms and the reply was as fast.
* **Interruptions.** Another app can take the GPU between two launches. Without a wait before every launch, some whole matrices then came out wrong, about 20 of 6,000 jobs with an interruption every millisecond. With the wait none of 7,500 did. Test changes here with a second GPU user running, because an idle tablet hides this.
* **Errors.** After a timeout or a refused submission the CPU computes the rows, and the next token gets a new context. After more than three failures the CPU keeps all rows.

### Which chips

| Adreno | Chip ID | Snapdragon | Rows of a reply |
|---|---|---|---|
| 732, 735 | `0x43030B00` | 7+ Gen 3, 8s Gen 3 | On. Measured on the 732 of a Xiaomi Pad 7. Some 735 have the same ID in Mesa and were not run |
| 735 | `0x43030E01` | 8s Gen 3 | On with extra checks, untested |
| 710 | `0x07010000` | 7s Gen 2 | On with extra checks, untested |
| 720 | `0x43020000` | 7 Gen 3 | On with extra checks, untested |
| 722 | `0x43020100` | 7 Gen 4 | On with extra checks, untested |
| 730 | `0x07030001` | 8 Gen 1, 8+ Gen 1 | On with extra checks, untested |
| 740 | `0x43050A01`, `0x43050B00` (Quest 3) | 8 Gen 2 | On with extra checks, untested |
| 750, 753 | `0x43051401`, `0x43051701` | 8 Gen 3 (750) | On with extra checks, untested |
| 812 | `0x44010200` | | On with extra checks, untested |
| 825 | `0x44030000` | 8s Gen 4 | On with extra checks, untested |
| 829 | `0x44030A20` | 8 Gen 5 | On with extra checks, untested |
| 830, 831 | `0x44050000`, `0x44050001`, `0x44050100` | 8 Elite (830) | On with extra checks, untested |
| 840 | `0x44050A31`, `0x44050A21` | 8 Elite Gen 5 | On with extra checks, untested |
| 810 | `0x44010000` | 7s Gen 3, 7s Gen 4 | On with extra checks. Tested on the Nothing Phone (3a) Pro: same text, but slower, so ML2 turns the GPU off after the first trial |

The IDs and the state around a dispatch come from Mesa and the public KGSL driver. The programs differ between A7xx and A8xx only in their waits, and the simulator test checks those for both.

* **First jobs.** Before the first real job, an untested chip adds 64 numbers and has to get them right. A file `ml2-gpu-…-off` in the folder of the saved shares exists until the first jobs of the layers, and later those of the output matrix, have given the bits of the CPU. If the app or the device does not survive them, the next start finds the file and leaves the GPU off, for every model and until ML2 gets a new version. The same happens after a wrong result. Delete the file to try again. Where no file can be written, only the other checks apply.
* **Extra checks.** On an untested chip the CPU also computes eight rows of each matrix, others in every job, and compares them. The first difference, timeout or refused submission ends the use of the GPU until the model is loaded again. A wrong value in a row that was not looked at can go unseen.
* **Share.** ML2 measures how much the GPU helps instead of using a value per chip. After 16 generated tokens a trial takes turns: two tokens with 35% of the rows on the GPU, two without, up to five times, and the second token of each pair counts. While that is not clearly slower, 60% and then 80% get the same trial. The fastest share stays, and it has to save 3%. The first pass over the output matrix chooses between 45% and 85% in the same way. The Adreno 732 starts at 60% and 85% and tries the shares next to them after 256 tokens. A share replaces another one only if it is 3% faster, because timings on a phone differ by about that much. On the Xiaomi Pad 7, 60% and 70% were equally fast with Q8_0. `ML2_ADAPT=0` keeps the first guess and tries nothing.
* **Later starts** begin with the fastest share of the first one. It is saved for seven days in a small file `ml2-gpu-…` for each kind and size of model, in the cache folder of the app (Android 13 or newer) or the folder named by `ML2_ROUTE_CACHE`. If the file cannot be written, every start measures again. The file only sets the speed. The checks above run in any case.
* **When it gets slower.** If tokens take a quarter longer than usual on average, a new trial starts. One also starts after every 1,000 tokens. If the GPU loses, the CPU takes over, and the share gets another chance after 64 tokens, then 128 and so on up to 1,000. The saved value stays. Only the timing of tokens that are generated anyway is used, so the check itself costs nothing. A trial runs a few tokens at the slower setting.
* **Threads** have a trial of their own, never at the same time. Replies are limited by memory, so one or two threads less are often as fast. After 64 tokens ML2 tries that, and does without them unless that is more than 1% slower. It takes them back if a later check finds more than 2%. Two threads always stay, and prompts use all of them. On the Xiaomi Pad 7 it chose 4 instead of 5 threads for four models, and requests took 14 to 15% less processor time at the same speed. Battery use was not measured. `ML2_DECODE_THREADS` or `ML2_ADAPT=0` turns this off.
* **A wrong guess about a chip** could stall its GPU for a moment, and the screen with it. `ML2_BACKEND=cpu` avoids that.
* **Adreno 810.** On the Nothing Phone (3a) Pro (SM7635, 36 to 38 °C room, 4 threads, LFM2 1.2B Q4_K_M) a token takes 50 to 51 ms on the CPU alone, 54 to 55 with 20% of the rows on the GPU, 58 to 60 with 35% and 67 with 70%. Memory is the limit: a plain read loop on the CPU reaches 15.8 GB/s at most, the CPU kernels already read 15.2, and the GPU alone gets 7 to 9. Both together get 10.5 to 14, less than the CPU alone. The trial costs about 0.15 s, and its result is saved. The text was the same in every run, also with two programs on the GPU at once.
* **Left out.** The 702 and 704 are A6xx designs. The 725 needs a special dispatch at the start that ML2 does not have. No confirmed ID was found for the 845 and 850. A6xx and older chips have other registers and other instructions for memory, and most lack the 8-bit dot product, so they need programs of their own.

The NPU of the Adreno 732's chip was tried and not used. An earlier version of this page said that it reads memory at only 10 to 15 GB/s. That came from a test without DMA or a clock request. With the Snapdragon build of llama.cpp (b13708) the Hexagon v73 wrote replies at a rate that needs about 45 GB/s. These are the results on the Xiaomi Pad 7 with Q8_0 models:

* **Prompts.** The matrix unit of this chip seems to have no FP16, a [known limit](https://github.com/ggml-org/llama.cpp/issues/29473) of v73 parts with less than 8 MB of NPU memory. This one has 4 MB. The default mode read prompts of Qwen3 0.6B at 3,110 tokens/s, but the text was garbage. Without the matrix unit the greedy replies to the test prompts were those of the llama.cpp CPU backend, at 191 tokens/s (256-token prompt) against 367 on the CPU (512 tokens).
* **Replies.** On a prompt of 748 to 856 tokens the NPU alone, without the matrix unit, reached 61.4 tokens/s with LFM2 700M and 53.9 with Qwen3 0.6B. The CPU and GPU together reach 61.5 and 56.2 here on the same prompt file. The NPU replies were 22 or 23 tokens long, the others 91 and 128.
* **All three.** An NPU reply beside a CPU and GPU reply gave about 62 to 68 tokens/s in total by estimate, and the NPU alone gave 70. Memory is the limit, so a three-way split was not built.

Power use was not measured.

## Offline Adreno machine code

The [Rust encoder](../crates/ml2-compute/src/kernel/a8xx.rs) emits a candidate A8xx shader through `Kernel::emit_a8xx()`. It shares validation and register allocation with the CPU compiler. Its supported form is a bounds guard, two input loads into distinct registers, one or more wrapping i32 additions or subtractions, and a single output store. Integer multiplication and division are rejected. The separate `compile(Target::Adreno)` execution request still returns `UnsupportedTarget`.

[Mesa's device table](https://chromium.googlesource.com/external/gitlab.freedesktop.org/mesa/mesa/%2B/f1ec46beaa6739fb15de953e6f4dc679b4e8c07f/src/freedreno/common/freedreno_devices.py) classifies Adreno 810 as A8xx. ML2 uses the public descriptions for [branches](https://chromium.googlesource.com/external/gitlab.freedesktop.org/mesa/mesa/%2B/f1ec46beaa6739fb15de953e6f4dc679b4e8c07f/src/freedreno/isa/ir3-cat0.xml), [arithmetic](https://chromium.googlesource.com/external/gitlab.freedesktop.org/mesa/mesa/%2B/f1ec46beaa6739fb15de953e6f4dc679b4e8c07f/src/freedreno/isa/ir3-cat2.xml) and [global memory](https://chromium.googlesource.com/external/gitlab.freedesktop.org/mesa/mesa/%2B/f1ec46beaa6739fb15de953e6f4dc679b4e8c07f/src/freedreno/isa/ir3-cat6.xml) as offline references. The [compiler settings](https://chromium.googlesource.com/external/gitlab.freedesktop.org/mesa/mesa/%2B/f1ec46beaa6739fb15de953e6f4dc679b4e8c07f/src/freedreno/ir3/ir3_compiler.c) and [operand delay rules](https://chromium.googlesource.com/external/gitlab.freedesktop.org/mesa/mesa/%2B/f1ec46beaa6739fb15de953e6f4dc679b4e8c07f/src/freedreno/ir3/ir3_delay.c) informed the delay slots. The XML checks alone cannot establish scheduling, reconvergence, cache visibility or register setup on silicon. The Rust crate has no Mesa dependency.

| Proposed dispatch state | Convention |
|---|---|
| Workgroup | 64 lanes along X. The local X ID is in `r0.x` and the group X ID is in shared slot 192 (`r48.x`). |
| Constants | `c0.xy`, `c0.zw` and `c1.xy` hold the left, right and output base addresses as low/high pairs. `c1.z` holds the element count. |
| Memory | The layout checks nonzero aligned bases, byte ranges, output overlap and lengths from 1 through 2²⁹. The index is checked before scaling by four, so the largest in-range byte offset fits a signed 32-bit register. |
| Binary | Vector addition emits 17 little-endian 64-bit instructions including END and 15 alignment NOPs, totaling 256 bytes. The image contains no command stream or device mappings. |

### Offline FP32 operations

`ElementwiseF32::ResidualAdd` and `ElementwiseF32::GateProduct` emit candidate FP32 addition and multiplication respectively. GateProduct expects an already activated gate and the up projection. The kernels reuse the same guarded indexing, raw 32-bit memory transfers and distinct output buffer. They do not execute the activation, dispatch a shader or select a model backend.

The scalar instruction tests check signed zero, cancellation, partial workgroups and widths including 576 and 2,048. x86-64 and emulated ARM64 exports were byte-identical. Hardware float behavior, including denormals, remains unverified.

| Candidate | SHA-256 |
| --- | --- |
| Residual add | `f335ac860adfc1ed60d4ad2dd456323b265f758645c9246c6e95eb47637adab1` |
| Gate product | `212845c5525208b5828fc8a64095bba780c400c7510dc885d253ccffa5414c37` |
| Scaled matrix-vector product, width 4 | `4f8c5088258054d24bb93285af7c5dd171f3e3ef5c14afbec1df783b1b7b5aa2` |
| RMSNorm, width 4 | `882c2cb7a51faa9a1985a4fd38ca116a05d6cc5e67fb03e41417facdd219ed7c` |
| Softmax, width 4 | `25a50ecf38d0381d9c496e7435722ae5ce93c485adb24823856182ee3d3c6895` |

### Reproduce the binaries

The exporter creates a new file and refuses to replace an existing one. From the repository root in Linux or WSL, run the following with a fresh output directory.

~~~sh
out=$(mktemp -d)
cargo run --locked --release -p ml2-compute --example vector_add -- emit-a8xx "$out/vector_add.bin"
cargo run --locked --release -p ml2-compute --example vector_add -- emit-residual-f32 "$out/residual.bin"
cargo run --locked --release -p ml2-compute --example vector_add -- emit-gate-f32 "$out/gate.bin"
sha256sum "$out"/*.bin
~~~

The x86-64 and emulated AArch64 exports both produced `c7c3798924a890e6f733a7f4fb7c6beb7eb278420df2cacbd58d38cd8f1cd033`. The [Rust tests](../crates/ml2-compute/tests/a8xx.rs) decode bytes with a scalar model and verify the addresses and results of vector addition and a two-operation subtraction kernel. They include partial groups, a carry across a 32-bit address boundary and the last group at the length limit.

### Independently check the encoding

The optional [Python checker](../scripts/check-adreno-isa.py) uses Python 3.10+ and five core XML files plus `ir3-cat4.xml` for the row kernels from the [pinned ISA directory](https://chromium.googlesource.com/external/gitlab.freedesktop.org/mesa/mesa/%2B/f1ec46beaa6739fb15de953e6f4dc679b4e8c07f/src/freedreno/isa/). Supply a local copy of that directory as `isa`. This workspace cached it in `target/phase66-check/isa`. The checker verifies each XML digest before parsing and checks every instruction field against the requested operation. All six binaries passed. Each instruction word rejected all 64 single-bit changes. Each file also rejected four length changes.

~~~sh
isa=target/phase66-check/isa
python3 -B scripts/check-adreno-isa.py "$isa" "$out/vector_add.bin" --mutations
python3 -B scripts/check-adreno-isa.py "$isa" "$out/residual.bin" --kernel residual-f32 --mutations
python3 -B scripts/check-adreno-isa.py "$isa" "$out/gate.bin" --kernel gate-f32 --mutations
for k in matvec-f32 rms-f32 softmax-f32; do
    cargo run --locked --release -p ml2-compute --example vector_add -- "emit-$k" "$out/$k.bin"
    python3 -B scripts/check-adreno-isa.py "$isa" "$out/$k.bin" --kernel "$k" --mutations
done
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
| Android ARM64 API 30, NDK r30 | Verified the pinned KGSL layout and cross-built the example, C client and JNI library. See the separate physical checks above. |

## Remaining device work

Verify application permissions using the connector under its normal identity. Keep the shell diagnostic separate. The [row compiler](../crates/ml2-compute/src/kernel/a8xx/inference.rs) supports up to 128 columns with a single scalar reduction per row. Multirow inputs require power-of-two widths. These are bounded arithmetic checks. The separate SmolLM2 compiler uses wider two-stage reductions, rotary embeddings and a resident KV cache. Native GPU quantized projections still need implementation.

Run the checks above on the untested chips. On the Adreno 732 the GPU rows also run inside an ordinary app, the [sample app](../apps/android/README.md), with the same text as the CPU. The [phase checklist](https://github.com/kishore-bot/ML2-Engine/blob/585ed7b/PHASES.md#phase-66--custom-adreno-compute-runtime) tracks the remaining work.
