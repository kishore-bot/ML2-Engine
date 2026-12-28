#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
SHADER_DIR="${SHADER_DIR:-$REPO_ROOT/crates/ml2-compute/shaders}"
OUT_DIR="${1:-${OUT_DIR:-$REPO_ROOT/target/vulkan-shaders}}"

SHADERS=(
  rows_q4_0.comp
  rows_q8_0.comp
  rows_q4_k.comp
  rows_q6_k.comp
)

COMPILER=""
COMPILER_KIND=""
if command -v glslc >/dev/null 2>&1; then
  COMPILER="$(command -v glslc)"
  COMPILER_KIND="glslc"
elif command -v glslangValidator >/dev/null 2>&1; then
  COMPILER="$(command -v glslangValidator)"
  COMPILER_KIND="glslangValidator"
else
  cat >&2 <<'EOF'
error: neither 'glslc' nor 'glslangValidator' was found in PATH.

Install one of the following to compile Vulkan 1.1 SPIR-V shaders:
  - Android NDK (includes glslc under shader-tools/<host>/)
  - LunarG Vulkan SDK (includes glslc, glslangValidator, and spirv-val)
  - Debian/Ubuntu: sudo apt install glslang-tools spirv-tools (or glslc)
  - Arch Linux:    sudo pacman -S shaderc spirv-tools
  - Fedora:        sudo dnf install shaderc glslang spirv-tools
  - macOS:         brew install shaderc glslang spirv-tools
EOF
  exit 1
fi

HAS_SPIRV_VAL=0
if command -v spirv-val >/dev/null 2>&1; then
  HAS_SPIRV_VAL=1
fi

mkdir -p "$OUT_DIR"

echo "Using $COMPILER_KIND: $COMPILER"
for shader in "${SHADERS[@]}"; do
  src="$SHADER_DIR/$shader"
  base="${shader%.comp}"
  out="$OUT_DIR/$base.spv"

  if [[ ! -f "$src" ]]; then
    echo "error: missing shader source: $src" >&2
    exit 1
  fi

  case "$COMPILER_KIND" in
    glslc)
      "$COMPILER" --target-env=vulkan1.1 -O -o "$out" "$src"
      ;;
    glslangValidator)
      "$COMPILER" -V --target-env vulkan1.1 -o "$out" "$src"
      ;;
  esac

  if [[ "$HAS_SPIRV_VAL" -eq 1 ]]; then
    spirv-val --target-env vulkan1.1 "$out"
    echo "compiled & validated: $out"
  else
    echo "compiled (spirv-val not found, skipped validation): $out"
  fi
done

echo "Done. Set ML2_VK_SHADER_DIR=$OUT_DIR when running with Vulkan compute."
