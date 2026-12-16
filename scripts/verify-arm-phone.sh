#!/usr/bin/env bash
# Android cross-build and ARM Linux emulation only. No adb or x86 model runs.
set -euo pipefail
cd "$(dirname "$0")/.."
: "${ANDROID_NDK:?Set ANDROID_NDK to a Linux NDK installation}"
export QEMU_AARCH64="${QEMU_AARCH64:-qemu-aarch64}"
command -v "$QEMU_AARCH64" >/dev/null
export CARGO_TARGET_DIR="$(realpath -m "${CARGO_TARGET_DIR:-target/arm-checks}")"
export CARGO_TARGET_AARCH64_LINUX_ANDROID_LINKER="$ANDROID_NDK/toolchains/llvm/prebuilt/linux-x86_64/bin/aarch64-linux-android30-clang"
export CARGO_TARGET_AARCH64_UNKNOWN_LINUX_MUSL_LINKER=rust-lld
arm=aarch64-unknown-linux-musl
android=aarch64-linux-android
cpu=${QEMU_CPU_MODEL:-max}
export CARGO_TARGET_AARCH64_UNKNOWN_LINUX_MUSL_RUNNER="$QEMU_AARCH64 -cpu $cpu"
# Rust's self-contained musl bundles dl functions into libc. The adreno
# loader explicitly requests libdl on Linux. Resolve it without a host ABI.
mkdir -p "$CARGO_TARGET_DIR/compat"
printf 'INPUT(-lc)\n' > "$CARGO_TARGET_DIR/compat/libdl.a"
export CARGO_TARGET_AARCH64_UNKNOWN_LINUX_MUSL_RUSTFLAGS="-Lnative=$CARGO_TARGET_DIR/compat"

cargo clippy --workspace --release --locked --target "$android" --all-features --all-targets -- -D warnings
mkdir -p target/arm-phone
for flavor in ml2 ml2-adreno; do
    args=()
    if [[ $flavor = ml2-adreno ]]; then args=(--features adreno); fi
    cargo build --release --locked -p ml2 --target "$android" "${args[@]}"
    cp "$CARGO_TARGET_DIR/$android/release/ml2" "target/arm-phone/$flavor"
done
if [[ -n ${QNN_SDK_ROOT:-} ]]; then
    bash native/hexagon/build-android.sh
    cp target/aarch64-linux-android/release/ml2-htp target/arm-phone/ml2-htp
fi
bash native/adreno/host/check-arm64.sh
cargo test --workspace --release --locked --target "$arm" --all-features
for cfg in 0 1; do
    ML2_ARM_ATTN_BLOCK="$cfg" ML2_KV_REFINE="$cfg" \
        cargo test --release --locked --target "$arm" -p ml2-decoder -- attention kv
done
if [[ -n ${ML2_SMOL:-} ]]; then
    cargo test --release --locked --target "$arm" -p ml2-runtime --test session \
        panel_budget_trim_stream_and_backend_failure -- --ignored --test-threads=1
fi
