# Pad 7 CPU and GPU probes

The standalone Android ARM64 probe uses Vulkan compute and synthetic data. It does not load a model or link to ML2. Run the modes separately on an idle tablet.

- `bandwidth` streams 256 MiB through the CPU and 128 MiB through the GPU. It measures CPU-only, GPU-only, and concurrent logical read throughput over three trials. The CPU and GPU read separate datasets, so this measures contention for memory bandwidth. The GPU checksum covers every input word. The qualifying result is at least 45 GB/s combined.
- `sync` times a fence reset, a small compute dispatch and the wait for its result. It reports fence completion and host-ready time after mapped memory invalidation. Both the blocking and busy-polling paths use 20 warmup submissions and 500 timed submissions. Busy polling occupies a CPU while the GPU runs. The qualifying handoff is under 50 µs.

From the repository root on Windows, set `$ndk` to the NDK directory and use the Android SDK's `adb` on your path. The Pad 7 mask `f8` selects its five fast cores.

```powershell
New-Item -ItemType Directory -Force target/vulkan-probe | Out-Null
& "$ndk/shader-tools/windows-x86_64/glslc.exe" -O experiments/vulkan-probe/read.comp -o target/vulkan-probe/read.spv
& "$ndk/toolchains/llvm/prebuilt/windows-x86_64/bin/clang++.exe" --target=aarch64-linux-android30 -std=c++17 -O3 -static-libstdc++ experiments/vulkan-probe/probe.cpp -lvulkan -o target/vulkan-probe/vulkan-probe
$probe = (adb shell mktemp -d /data/local/tmp/ml2-vulkan-probe.XXXXXX).Trim()
adb push target/vulkan-probe/vulkan-probe target/vulkan-probe/read.spv $probe
adb shell chmod 700 "$probe/vulkan-probe"
adb shell timeout -k 2 25 taskset f8 "$probe/vulkan-probe" bandwidth "$probe/read.spv"
adb shell timeout -k 2 25 taskset f8 "$probe/vulkan-probe" sync "$probe/read.spv"
```
