#!/usr/bin/env bash
# Linux host only. Supply verified ML2_SMOL and ML2_LFM and a fresh output directory.
set -euo pipefail
cd "$(dirname "$0")/.."
: "${ML2_SMOL:?}" "${ML2_LFM:?}" "${1:?provide an unused output directory}"
mkdir -- "$1"
out=$(realpath "$1")
target=$(realpath -m "${CARGO_TARGET_DIR:-target}")
host=$(rustc -vV | awk '/^host:/ {print $2}')
profdata=${LLVM_PROFDATA:-llvm-profdata}
rustc -Vv >"$out/toolchain"
"$profdata" --version >>"$out/toolchain"
export CARGO_INCREMENTAL=0
unset RUSTFLAGS CARGO_ENCODED_RUSTFLAGS
for profile in release thin fat; do
    cargo build --locked --profile "$profile" -p ml2
    cp "$target/$profile/ml2" "$out/$profile"
done
mkdir "$out/raw"
# Only instrument target code. Reuse identical flags apart from generate/use.
pgo_build() {
    RUSTFLAGS="-C$1" cargo build --locked --profile thin --target "$host" -p ml2
}
pgo_build "profile-generate=$out/raw"
for model in "$ML2_SMOL" "$ML2_LFM"; do
    ML2_SPLIT_DECODE=1 ML2_MULTI_TOKEN=1 ML2_SPIN=0 ML2_PROFILE=0 ML2_ATTN_FP32=0 ML2_STREAM=0 ML2_BATCH=32 \
        "$target/$host/thin/ml2" "$model" complete \
        "After three days of discussion, the engineering team documented the following results from their project and decided to" 12 2 256 >/dev/null
done
"$profdata" merge -o "$out/train.profdata" "$out"/raw/*.profraw
pgo_build "profile-use=$out/train.profdata"
cp "$target/$host/thin/ml2" "$out/pgo"
(cd "$out"; sha256sum release thin fat pgo > binaries.sha256)
