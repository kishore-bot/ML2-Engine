# Android ARM64 model connector

Use `Ml2Model.checkAdrenoSubmission()` on a worker only when explicitly testing GPU access. This separate call opens the device for writing. It requests two temporary allocations, a context and one fixed command. `AdrenoSubmission.MarkerVerified` returns the raw chip ID and timestamp after readback and cleanup. `AdrenoSubmission.Failed` returns the stage and optional OS error. The timestamp wait requests two seconds and driver teardown may take longer. This check does not execute shaders or change model routing.

The [Kotlin connector](../native/android/Ml2Model.kt) uses [C++26 JNI](../native/android/jni.cpp) and the [Rust session ABI](../include/ml2.h). The caller supplies the model path, settings, polling loop and lifecycle. The connector has no Android framework dependency.

## Build

On Linux or WSL, install the Rust `aarch64-linux-android` target and set `ANDROID_NDK` to the Linux NDK r30 directory (30.0.16248370) and `KOTLIN_HOME` to the kotlinc directory. Run `bash native/android/build.sh` from the repository root. The tested compiler pair is JDK 21 and Kotlin 2.4.0.

Add `target/connector/ml2.jar` to the JVM classpath with a compatible Kotlin standard library. Package `target/connector/libml2_jni.so` under `arm64-v8a` for Android API 30 or higher. If shrinking code, preserve JNI names with `-keep class dev.ml2.Native { *; }`.

## Stream one generation

Use a worker thread. Opening is asynchronous, polling is nonblocking and closing cancels and joins the worker.

~~~kotlin
import dev.ml2.*

fun generate(path: String, prompt: String, write: (String) -> Unit) {
    val options = ModelSettings(threads = 2, context = 512, batch = 8, outputLimit = 32)
    Ml2Model.open(path, options).use { model ->
        while (true) {
            when (val event = model.poll()) {
                null -> Thread.sleep(2)
                is Event.Ready -> model.submit(prompt, Mode.CHAT)
                is Event.Text -> write(event.text)
                is Event.Finished -> return
                is Event.Cancelled -> return
                is Event.Failed -> error(event.message)
            }
        }
    }
}
~~~

* Zero threads, context or batch select runtime defaults. Pass `Mode.COMPLETE` for raw completion. Override the output cap with `submit(prompt, Mode.CHAT, limit = 16)`.
* Use one poll consumer. The session accepts one request at a time. `submit` returns the request ID. `cancel(0)` cancels loading and `cancel(id)` cancels generation. Read the terminal event before retrying. Reopen after a failed or cancelled load.
* `Event.Ready` reports the verified digest. Text preserves split UTF-8 code points. `Event.Finished` reports token counts, stop-token versus limit, elapsed microseconds and first-token time when available. `trim()` schedules cache release. `close()` is idempotent.

## Optional Adreno access check

Call `Ml2Model.probeAdreno()` from a worker in the caller process. The result includes `access`, `osError`, `modelLabel` and optional `identity`. When `access` is `UNVERIFIED`, inspect `identity?.chipId?.toString(16)`, `identity?.compatibility` and both property errors. This diagnostic requires no model session and leaves model settings unchanged. See [Phase 66](PHASE_66.md) for details.

## Verify

Run `bash native/android/test.sh` to check settings and split UTF-8. With `ML2_SMOL` set to the verified SmolLM2 GGUF and Clang with C++26 support installed, the same command tests the Linux JNI boundary, load and request cancellation, trim, retry and byte parity against the CPU CLI at two threads, context 512, batch 8 and output caps 12 and 16. Android device execution remains unverified.
