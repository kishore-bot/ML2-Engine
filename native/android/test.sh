#!/usr/bin/env bash
# Linux JVM checks. Set ML2_SMOL for real JNI/CLI parity.
set -euo pipefail
cd "$(dirname "$0")/../.."
: "${KOTLIN_HOME:?set the kotlinc directory}"
out=target/connector/test
mkdir -p "$out"
stdlib="$KOTLIN_HOME/lib/kotlin-stdlib.jar"
java -cp "$KOTLIN_HOME/lib/*" org.jetbrains.kotlin.cli.jvm.K2JVMCompiler \
    -no-stdlib -no-reflect -jvm-target 17 -classpath "$stdlib" \
    native/android/Ml2Model.kt native/android/tests/ConnectorTest.kt -d "$out/test.jar"
test_cmd=(java -Xcheck:jni -Djava.library.path="$out" -cp "$out/test.jar:$stdlib" dev.ml2.ConnectorTestKt)
if [[ -z "${ML2_SMOL:-}" ]]; then
    "${test_cmd[@]}"
    echo "Kotlin checks passed. Set ML2_SMOL for JNI parity."
    exit
fi
jdk="${JAVA_HOME:-$(dirname "$(dirname "$(readlink -f "$(command -v javac)")")")}"
cargo build --locked --release -p ml2-ffi -p ml2
release="${CARGO_TARGET_DIR:-target}/release"
"${CXX:-clang++}" -std=c++26 -fno-exceptions -fno-rtti -fPIC -shared -Wall -Wextra -Werror \
    -Iinclude -I"$jdk/include" -I"$jdk/include/linux" native/android/jni.cpp \
    "$release/libml2_ffi.a" -ldl -lpthread -lm -o "$out/libml2_jni.so"
"${test_cmd[@]}" "$ML2_SMOL" > "$out/jni.txt"
cli() {
    ML2_BACKEND=cpu ML2_BATCH=8 "$release/ml2" "$ML2_SMOL" "$1" "Café repairs start on 4 June." "$2" 2 512
}
{ cli complete 12; cli chat 16; } > "$out/cli.txt" 2> "$out/cli.log"
cmp "$out/jni.txt" "$out/cli.txt"
echo "Kotlin, JNI and configured CLI parity passed"
