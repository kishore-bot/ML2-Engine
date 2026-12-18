#!/usr/bin/env bash
# Build only the Android ARM64 JNI library and Kotlin connector.
set -euo pipefail
cd "$(dirname "$0")/../.."
source scripts/android-flags.sh
: "${ANDROID_NDK:?set the Linux NDK directory}" "${KOTLIN_HOME:?set the kotlinc directory}"
out=target/connector$variant
mkdir -p "$out"
grep -Eq '^Pkg.Revision *= *30\.0\.16248370' "$ANDROID_NDK/source.properties"
ndk="$ANDROID_NDK/toolchains/llvm/prebuilt/linux-x86_64/bin"
export CARGO_TARGET_AARCH64_LINUX_ANDROID_LINKER="$ndk/aarch64-linux-android30-clang"
cargo build --locked --profile "$cargo_profile" --target aarch64-linux-android -p ml2-ffi
"$ndk/aarch64-linux-android30-clang++" -std=c++26 -fno-exceptions -fno-rtti -fPIC \
    -Wall -Wextra -Werror -O2 -fvisibility=hidden -shared -static-libstdc++ \
    -Wl,--exclude-libs,ALL,-z,defs,-z,max-page-size=16384 -Iinclude native/android/jni.cpp \
    "${CARGO_TARGET_DIR:-target}/aarch64-linux-android/$cargo_profile/libml2_ffi.a" \
    -llog -landroid -ldl -lm -o "$out/libml2_jni.so"
"$ndk/llvm-strip" --strip-unneeded "$out/libml2_jni.so"
java -cp "$KOTLIN_HOME/lib/*" org.jetbrains.kotlin.cli.jvm.K2JVMCompiler \
    -no-stdlib -no-reflect -jvm-target 17 -classpath "$KOTLIN_HOME/lib/kotlin-stdlib.jar" \
    native/android/Ml2Model.kt -d "$out/ml2.jar"
echo "$out/libml2_jni.so and $out/ml2.jar"
