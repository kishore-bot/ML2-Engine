#!/usr/bin/env bash
# ARM64 Android CPU oracle. This exercises math and offsets, not the GPU driver.
set -euo pipefail
: "${ANDROID_NDK:?Set ANDROID_NDK to the Linux NDK root}"
qemu=${QEMU_AARCH64:-qemu-aarch64}
cc="$ANDROID_NDK/toolchains/llvm/prebuilt/linux-x86_64/bin/aarch64-linux-android30-clang"
cd "$(dirname "$0")"
scratch=$(mktemp -d)
trap 'rm -f "$scratch/proj.ll" "$scratch/host.ll" "$scratch/projection.o" "$scratch/oracle"; rmdir "$scratch"' EXIT
ulimit -c 0
"$cc" -O2 -x cl -emit-llvm -S -cl-std=CL1.2 -Werror -DML2_GROUPED=1 \
    -DML2_RESIDENT_FFN=1 -cl-fp32-correctly-rounded-divide-sqrt ../projection.cl -o "$scratch/proj.ll"
# The ARM CPU backend cannot emit SPIR kernel entrypoints. Keep kernel
# bodies intact and give the two public wrappers the native C ABI.
grep -q '^define .*spir_kernel void @project(' "$scratch/proj.ll"
grep -q '^define .*spir_kernel void @activate_pack(' "$scratch/proj.ll"
sed '/^define /s/spir_kernel //g' "$scratch/proj.ll" > "$scratch/host.ll"
"$cc" -O2 -c "$scratch/host.ll" -o "$scratch/projection.o"
"$cc"++ -std=c++20 -O2 -pthread -static oracle.cpp "$scratch/projection.o" -o "$scratch/oracle"
timeout 120 "$qemu" -cpu max "$scratch/oracle"
