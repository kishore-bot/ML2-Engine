#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
source scripts/android-flags.sh
: "${ANDROID_NDK:?Set ANDROID_NDK to the Linux NDK directory}"
export CARGO_TARGET_AARCH64_LINUX_ANDROID_LINKER="$ANDROID_NDK/toolchains/llvm/prebuilt/linux-x86_64/bin/aarch64-linux-android30-clang"
flags=()
case "${1:-}" in
  "") ;;
  --ablation) flags=(--features ablation --target-dir "${CARGO_TARGET_DIR:-target}/ablation") ;;
  --native-math) flags=(--features native-math --target-dir "${CARGO_TARGET_DIR:-target}/native-math") ;;
  --native-q4) flags=(--features native-q4 --target-dir "${CARGO_TARGET_DIR:-target}/native-q4") ;;
  --native-q6) flags=(--features native-math,native-q6 --target-dir "${CARGO_TARGET_DIR:-target}/native-q6") ;;
  --native-all) flags=(--features native-math,native-q6,native-q4 --target-dir "${CARGO_TARGET_DIR:-target}/native-all") ;;
  *) echo "usage: android-arm64.sh [--ablation|--native-math|--native-q4|--native-q6|--native-all]" >&2; exit 2 ;;
esac
if (( $# > 1 )); then echo "unexpected arguments" >&2; exit 2; fi
packages=(-p ml2)
if [[ ${1:-} == --native-* ]]; then packages+=(-p ml2-ffi); fi
cargo build --locked --profile "$cargo_profile" "${packages[@]}" --target aarch64-linux-android "${flags[@]}"
