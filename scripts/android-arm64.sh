#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
: "${ANDROID_NDK:?Set ANDROID_NDK to the Linux NDK directory}"
export CARGO_TARGET_AARCH64_LINUX_ANDROID_LINKER="$ANDROID_NDK/toolchains/llvm/prebuilt/linux-x86_64/bin/aarch64-linux-android30-clang"
flags=()
case "${1:-}" in
  "") ;;
  --adreno) flags=(--features adreno --target-dir "${CARGO_TARGET_DIR:-target}/adreno") ;;
  --ablation) flags=(--features ablation --target-dir "${CARGO_TARGET_DIR:-target}/ablation") ;;
  *) echo "usage: android-arm64.sh [--ablation|--adreno]" >&2; exit 2 ;;
esac
if (( $# > 1 )); then echo "unexpected arguments" >&2; exit 2; fi
cargo build --locked --release -p ml2 --target aarch64-linux-android "${flags[@]}"
