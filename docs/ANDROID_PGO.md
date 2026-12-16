# Phase 37 | Android CPU profile-guided optimization

The experiment builds a CPU-only ARM64 instrumented executable and compares a separately compiled ThinLTO control against ThinLTO plus measured profiles. The normal Android release script and Cargo profiles are unchanged. Follow [rustc's PGO workflow](https://doc.rust-lang.org/rustc/profile-guided-optimization.html) with the same source, toolchain and build options throughout.

## Build an instrumented snapshot in WSL

Use a Linux NDK, a rustc with aarch64-linux-android installed and llvm-profdata matching the compiler's LLVM major version. The script uses a separate Cargo target tree. Choose a fresh output directory on the Linux filesystem. Stop concurrent source changes before starting.

~~~sh
export ANDROID_NDK=/path/to/android-ndk-r30
export LLVM_PROFDATA=llvm-profdata
run=/tmp/ml2-arm-pgo-01
bash scripts/android-pgo.sh instrument "$run"
readelf -WS "$run/ml2-instrument" | grep __llvm_prf
~~~

The SHA-256 manifests bind the local executable, collected files and source tree. Compiler and linker versions are part of the build fingerprint. Use the same working tree and path for both builds. Start a fresh run after any source, toolchain or instrumentation change. Keep the run directory trusted.

## Train on the authorized target

Pre-stage the instrumented executable and both verified GGUFs in a private directory on the target. Use your existing ADB connection and absolute device paths. The collector supports the Windows SDK's adb.exe from WSL because the model and executable are already on the phone. The collector never uploads or deletes those artifacts.

~~~sh
python3 -B scripts/android-pgo-train.py "$run" \
  --adb "$ADB" --serial "$SERIAL" --binary "$REMOTE/ml2-instrument" \
  --smol "$REMOTE/smol.gguf" --lfm "$REMOTE/lfm.gguf"
bash scripts/android-pgo.sh optimize "$run"
~~~

The four fixed public cases use SmolLM2 135M and LFM2.5 1.2B Q4_K_M. Each runs a two-thread completion and a four-thread short document chat. Both CPU options are enabled explicitly. Each process writes to a unique profile in a newly created device directory with a five-minute deadline and 42 C battery guard. Each file is size-checked and hashed before deletion. Check for leftovers in that temporary directory if ADB disconnects. A partial run never creates a completed manifest. Keep the same CPU policy when comparing the candidates.

Review `training.json`, `profile.txt` and `candidates.sha256`. Examine compiler warnings for missing or stale functions. A successful merge only verifies that LLVM could read the counts. Instrumented timings are unsuitable for ranking. These short training cases do not characterize sustained long-context inference.

## Validate on held-out documents

Rotate the uninstrumented `ml2-thin` and `ml2-pgo` candidates on fresh prompts and documents excluded from training. Compare at least five paired repetitions in matched thermal conditions. Keep quantization, thread count, context, batch, prompt tokens and flags identical. Record load time, first visible token, prefill, token gaps, decode rate, memory, peak battery and thermal status. Compare text and both phase hashes against the corresponding control. Reject output drift. Retest the [long-context target](QDC.md) separately before promoting any build.

## Verification status

The instrumented binary linked on a stable source snapshot in WSL using Rust 1.100.1, LLVM 23.1.5, llvm-profdata 23.1.7 and NDK r30. ELF inspection confirmed profile names, counters and data. Source changes during compilation and missing raw profiles were rejected. Five offline collector checks pass via `python3 -B scripts/test_android_pgo.py`. No phone training, derived PGO candidate or measured gain is claimed.
