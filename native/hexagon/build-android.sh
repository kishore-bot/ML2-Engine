#!/usr/bin/env bash
set -euo pipefail
: "${ANDROID_NDK:?Set ANDROID_NDK to a Linux Android NDK}"
: "${QNN_SDK_ROOT:?Set QNN_SDK_ROOT to the matching QAIRT SDK directory}"
cd "$(dirname "$0")"
cxx="$ANDROID_NDK/toolchains/llvm/prebuilt/linux-x86_64/bin/aarch64-linux-android30-clang++"
out="../../target/aarch64-linux-android/release/ml2-htp"
mkdir -p "$(dirname "$out")"
"$cxx" -std=c++23 -O3 -Wall -Wextra -Werror -fPIE -pie \
  -Wl,-z,relro,-z,now,-z,max-page-size=16384 -isystem "$QNN_SDK_ROOT/include/QNN" \
  ml2-htp.cpp -L"$QNN_SDK_ROOT/lib/aarch64-android" -lQnnHtp -lQnnSystem -o "$out"
