#!/usr/bin/env bash
# Build identical CPU sources four ways. No installation or device access.
# bash scripts/arm-build-matrix.sh NEW_RUN_DIRECTORY [--sm7635]
# The optional variants require both ASIMDDP and I8MM on every eligible CPU.
# Portable artifacts retain runtime feature checks and may also contain SMMLA.
set -euo pipefail
if [[ $# -lt 1 || $# -gt 2 || -z ${1:-} || $1 == -* || ( $# == 2 && $2 != --sm7635 ) ]]; then
    echo "usage: bash scripts/arm-build-matrix.sh NEW_RUN_DIRECTORY [--sm7635]" >&2
    exit 2
fi
: "${ANDROID_NDK:?Set ANDROID_NDK to the Linux NDK directory}"
out=$(realpath -m -- "$1")
tc=$(realpath -e -- "$ANDROID_NDK/toolchains/llvm/prebuilt/linux-x86_64/bin")
cd "$(dirname "$0")/.."
target=aarch64-linux-android
export CARGO_TARGET_AARCH64_LINUX_ANDROID_LINKER="$tc/aarch64-linux-android30-clang"
export CARGO_INCREMENTAL=0 LC_ALL=C
unset CARGO_TARGET_DIR CARGO_BUILD_BUILD_DIR RUSTFLAGS CARGO_ENCODED_RUSTFLAGS
unset CARGO_PROFILE_THIN_LTO CARGO_PROFILE_FAT_LTO
for tool in "$CARGO_TARGET_AARCH64_LINUX_ANDROID_LINKER" "$tc/llvm-objdump"; do
    [[ -x $tool ]] || { echo "missing Android tool $tool" >&2; exit 2; }
done
for source in apps crates native/adreno; do
    [[ $out != "$PWD/$source" && $out != "$PWD/$source/"* ]] ||
        { echo "choose a directory outside the source trees" >&2; exit 2; }
done
mkdir -- "$out"
mkdir "$out/src"
# Use one immutable workspace copy. Concurrent edits cannot skew later variants.
inputs() {
    sha256sum Cargo.lock Cargo.toml
    find apps crates native/adreno -type f \( -name '*.rs' -o -name Cargo.toml -o -name '*.cl' \) -print0 |
        sort -z | xargs -0 sha256sum
}
inputs > "$out/source.sha256"
cp --parents Cargo.lock Cargo.toml "$out/src"
find apps crates native/adreno -type f \( -name '*.rs' -o -name Cargo.toml -o -name '*.cl' \) \
    -exec cp --parents -t "$out/src" -- {} +
sha256sum scripts/arm-build-matrix.sh > "$out/helper.sha256"
cd "$out/src"
inputs | cmp - "$out/source.sha256" || { echo "source changed during snapshot" >&2; exit 1; }
{
    rustc -vV
    cargo -V
    "$CARGO_TARGET_AARCH64_LINUX_ANDROID_LINKER" --version
    "$tc/llvm-objdump" --version
} > "$out/toolchain.txt"

printf 'profile\tisa\tbytes\tsha256\tsdot\tusdot\tsmmla\tartifact\n' > "$out/matrix.partial"
build() {
    local profile=$1 isa=$2 flags=$3 dir="$out/$1-$2" exe digest size counts
    local -a options=()
    mkdir "$dir"
    if [[ -n $flags ]]; then options+=("$flags"); fi
    rustc --print cfg --target "$target" "${options[@]}" > "$dir/cfg.txt"
    for feature in dotprod i8mm; do
        if grep -Fxq "target_feature=\"$feature\"" "$dir/cfg.txt"; then
            [[ $isa == sm7635 ]] || { echo "unexpected $feature in baseline" >&2; exit 1; }
        elif [[ $isa == sm7635 ]]; then
            echo "missing target feature $feature" >&2
            exit 1
        fi
    done
    printf '%s\n' "$flags" > "$dir/rustflags.txt"
    echo "Building $profile $isa" >&2
    if ! CARGO_ENCODED_RUSTFLAGS="$flags" cargo build --locked --target "$target" \
        --profile "$profile" --target-dir "$dir/cargo" -p ml2 --bin ml2 >"$dir/build.log" 2>&1; then
        tail -40 "$dir/build.log" >&2
        exit 1
    fi
    exe="$dir/ml2"
    cp "$dir/cargo/$target/$profile/ml2" "$exe"
    size=$(stat -c %s "$exe")
    digest=$(sha256sum "$exe" | cut -d' ' -f1)
    # Static sites in the linked executable, not runtime invocation counts.
    counts=$("$tc/llvm-objdump" -d --no-show-raw-insn --mattr=+dotprod,+i8mm "$exe" |
        awk '$1 ~ /^[[:xdigit:]]+:$/ {if ($2=="sdot") s++; if ($2=="usdot") u++; if ($2=="smmla") m++}
             END {printf "%d\t%d\t%d",s,u,m}')
    printf '%s\t%s\t%s\t%s\t%s\t%s\n' "$profile" "$isa" "$size" "$digest" "$counts" "$profile-$isa/ml2" |
        tee -a "$out/matrix.partial"
}
for profile in thin fat; do
    build "$profile" portable ''
    if [[ ${2:-} == --sm7635 ]]; then
        build "$profile" sm7635 '-Ctarget-feature=+dotprod,+i8mm'
    fi
done
inputs | cmp - "$out/source.sha256"
mv "$out/matrix.partial" "$out/matrix.tsv"
echo "Static build measurements saved in $out/matrix.tsv"

