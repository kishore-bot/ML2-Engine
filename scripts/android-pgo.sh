#!/usr/bin/env bash
# Phase 37. CPU only. Training is separate and always uses a real Android target.
set -euo pipefail
[[ $# == 2 && ($1 == instrument || $1 == optimize) ]] || {
    echo "usage: bash scripts/android-pgo.sh instrument|optimize RUN_DIRECTORY" >&2
    exit 2
}
: "${ANDROID_NDK:?set ANDROID_NDK to the Linux Android NDK directory}"
out=$(realpath -m -- "$2")
cd "$(dirname "$0")/.."
profdata=${LLVM_PROFDATA:-llvm-profdata}
target=aarch64-linux-android
export CARGO_INCREMENTAL=0
export CARGO_TARGET_AARCH64_LINUX_ANDROID_LINKER="$ANDROID_NDK/toolchains/llvm/prebuilt/linux-x86_64/bin/aarch64-linux-android30-clang"
export CARGO_TARGET_DIR="$out/cargo"
unset RUSTFLAGS CARGO_ENCODED_RUSTFLAGS
rust_major=$(rustc -vV | awk -F'[ .]+' '/^LLVM version:/ {print $3}')
tool_major=$("$profdata" --version | awk -F'[ .]+' '/LLVM version/ {print $4}')
if [[ -z $rust_major || $rust_major != "$tool_major" ]]; then
    echo "llvm-profdata major ($tool_major) must match rustc LLVM ($rust_major)" >&2
    exit 2
fi

fingerprint() {
    rustc -vV
    cargo -V
    "$profdata" --version
    "$CARGO_TARGET_AARCH64_LINUX_ANDROID_LINKER" --version
    sha256sum Cargo.toml Cargo.lock scripts/android-pgo.sh scripts/android-pgo-train.py scripts/qdc-bench.py
    find apps crates native/adreno -type f \( -name '*.rs' -o -name Cargo.toml -o -name '*.cl' \) -print0 |
        LC_ALL=C sort -z | xargs -0 sha256sum
}

build() {
    # --target keeps host build scripts and proc macros uninstrumented.
    export CARGO_ENCODED_RUSTFLAGS="$1"
    cargo build --locked --target "$target" --profile thin -p ml2
    fingerprint | cmp - "$out/build.txt" || { echo "sources or tools changed during build" >&2; exit 1; }
    cp -- "$out/cargo/$target/thin/ml2" "$out/$2"
}

if [[ $1 == instrument ]]; then
    [[ $out != */apps/* && $out != */crates/* && $out != */native/adreno/* ]] ||
        { echo "keep PGO output out of source trees" >&2; exit 2; }
    mkdir -- "$out"
    fingerprint >"$out/build.txt"
    build '-Cprofile-generate' ml2-instrument
    (cd "$out" && sha256sum ml2-instrument > instrument.sha256)
    echo "Training binary $out/ml2-instrument"
else
    fingerprint | cmp - "$out/build.txt" || { echo "sources or tools changed, retrain" >&2; exit 1; }
    (cd "$out" && sha256sum -c instrument.sha256 && sha256sum -c raw.sha256)
    # Merge exactly the four training cases, never stale files from a glob.
    "$profdata" merge --failure-mode=any -o "$out/train.profdata" "$out"/raw/{smol,lfm}-{short,document}.profraw
    "$profdata" show "$out/train.profdata" > "$out/profile.txt"
    grep -Eq 'Maximum function count: [1-9][0-9]*' "$out/profile.txt" ||
        { echo "empty training profile" >&2; exit 1; }
    build '' ml2-thin
    build "-Cprofile-use=$out/train.profdata" ml2-pgo
    (cd "$out" && sha256sum ml2-thin ml2-pgo train.profdata > candidates.sha256)
fi
