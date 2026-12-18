# Build settings shared by the Android builds. Source this from the repository
# root. With nothing set the build is portable and uses thin LTO (first token
# measured 5.8 s to 3.3 s on SM7635 together with the pin and repack switches).
#   ML2_BUILD_LTO=off|fat       plain release profile, or fat LTO (thin is the default)
#   ML2_BUILD_CPU=sm7635        build in dotprod, i8mm, LSE and RCpc; such a
#                               build crashes (SIGILL) on CPUs without them
#   ML2_BUILD_PGO=FILE.profdata use a merged LLVM profile (see docs/ANDROID_PGO.md)
# Sets: cargo_profile (Cargo --profile and output folder), variant (name suffix).
cargo_profile=thin
variant=
rust_flags=()
case "${ML2_BUILD_LTO:-thin}" in
  thin) ;;
  off) cargo_profile=release; variant+=-nolto ;;
  fat) cargo_profile=fat; variant+=-fat ;;
  *) echo "ML2_BUILD_LTO must be off, thin or fat" >&2; exit 2 ;;
esac
case "${ML2_BUILD_CPU:-portable}" in
  portable) ;;
  sm7635) rust_flags+=('-Ctarget-feature=+dotprod,+i8mm,+lse,+rcpc'); variant+=-sm7635 ;;
  *) echo "ML2_BUILD_CPU must be portable or sm7635" >&2; exit 2 ;;
esac
if [[ -n ${ML2_BUILD_PGO:-} ]]; then
  [[ -f $ML2_BUILD_PGO ]] || { echo "ML2_BUILD_PGO: no file $ML2_BUILD_PGO" >&2; exit 2; }
  rust_flags+=("-Cprofile-use=$(realpath -- "$ML2_BUILD_PGO")"); variant+=-pgo
fi
if (( ${#rust_flags[@]} )); then
  [[ -z ${RUSTFLAGS:-}${CARGO_ENCODED_RUSTFLAGS:-} ]] ||
    { echo "unset RUSTFLAGS before using ML2_BUILD_CPU or ML2_BUILD_PGO" >&2; exit 2; }
  CARGO_ENCODED_RUSTFLAGS=$(IFS=$'\x1f'; printf '%s' "${rust_flags[*]}")
  export CARGO_ENCODED_RUSTFLAGS
  # A separate tree so changed flags never replace the portable build.
  export CARGO_TARGET_DIR="${CARGO_TARGET_DIR:-target}/flags$variant"
fi
