#!/usr/bin/env bash
# Build the sample app without Gradle. The APK is signed with a throwaway key.
set -euo pipefail
cd "$(dirname "$0")/../.."
: "${ANDROID_NDK:?set the Linux NDK directory}" "${KOTLIN_HOME:?set the kotlinc directory}"
: "${ANDROID_SDK:?set the Android SDK directory}"
tools="$ANDROID_SDK/build-tools/${BUILD_TOOLS:-36.0.0}"
platform="$ANDROID_SDK/platforms/${PLATFORM:-android-36}/android.jar"
# A Windows SDK works from WSL: its programs end in .exe and need Windows paths.
native() { if [[ -x $tools/$1 ]]; then echo "$tools/$1"; else echo "$tools/$1.exe"; fi; }
host_path() { if [[ -x $tools/aapt2 ]]; then echo "$1"; else wslpath -w "$1"; fi; }

bash native/android/build.sh
source scripts/android-flags.sh
out=target/sample
rm -rf "$out"
mkdir -p "$out/lib/arm64-v8a"
java -cp "$KOTLIN_HOME/lib/*" org.jetbrains.kotlin.cli.jvm.K2JVMCompiler \
    -no-stdlib -no-reflect -jvm-target 17 \
    -classpath "$KOTLIN_HOME/lib/kotlin-stdlib.jar:$platform:target/connector$variant/ml2.jar" \
    apps/android/MainActivity.kt -d "$out/app.jar"
java -cp "$tools/lib/d8.jar" com.android.tools.r8.D8 --release --min-api 30 --lib "$platform" \
    --output "$out" "$out/app.jar" "target/connector$variant/ml2.jar" "$KOTLIN_HOME/lib/kotlin-stdlib.jar"
cp "target/connector$variant/libml2_jni.so" "$out/lib/arm64-v8a/"
"$(native aapt2)" link -I "$(host_path "$platform")" --manifest apps/android/AndroidManifest.xml -o "$out/base.apk"
(cd "$out" && python3 -m zipfile -e base.apk unpacked && cp -r classes.dex lib unpacked/ &&
    cd unpacked && python3 - <<'PY'
import pathlib, zipfile
# resources.arsc has to stay uncompressed for Android 11 and later.
with zipfile.ZipFile("../unaligned.apk", "w", zipfile.ZIP_DEFLATED) as apk:
    for path in sorted(p for p in pathlib.Path(".").rglob("*") if p.is_file()):
        apk.write(path, compress_type=zipfile.ZIP_STORED if path.name == "resources.arsc" else None)
PY
)
"$(native zipalign)" -f 4 "$out/unaligned.apk" "$out/aligned.apk"
key=target/sample-debug.jks
[[ -f $key ]] || keytool -genkeypair -keystore "$key" -storepass android -keypass android -alias debug \
    -keyalg RSA -keysize 2048 -validity 10000 -dname "CN=ML2 Sample Debug" 2>/dev/null
java -jar "$tools/lib/apksigner.jar" sign --ks "$key" --ks-pass pass:android --out "$out/ml2-sample.apk" "$out/aligned.apk"
java -jar "$tools/lib/apksigner.jar" verify "$out/ml2-sample.apk"
echo "$out/ml2-sample.apk"
