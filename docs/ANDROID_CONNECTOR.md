# Kotlin connector for Android

The [Kotlin connector](../native/android/Ml2Model.kt) uses [C++26 JNI](../native/android/jni.cpp) and the [Rust session ABI](../include/ml2.h). The caller supplies the model path, settings, polling loop and lifecycle. The connector has no Android framework dependency.

## Install

~~~kotlin
implementation("io.github.kishore-bot:ml2:0.5.0")
~~~

The package needs Android 11 (API 30) and an ARM64 device. It includes the shrinking rule, so you can skip the build below.

## Build

On Linux or WSL, install the Rust `aarch64-linux-android` target and set `ANDROID_NDK` to the Linux NDK r30 directory (30.0.16248370) and `KOTLIN_HOME` to the kotlinc directory. Run `bash native/android/build.sh` from the repository root. The tested compiler pair is JDK 21 and Kotlin 2.4.0.

Add `target/connector/ml2.jar` to the JVM classpath with a compatible Kotlin standard library. Package `target/connector/libml2_jni.so` under `arm64-v8a` for Android API 30 or higher. If shrinking code, preserve JNI names with `-keep class dev.ml2.Native { *; }`.

To make the Maven package, run `build.sh` and then `gradle -p native/android publishAllPublicationsToBuildRepository` with Gradle 9.9 and the Android SDK. The result is in `native/android/build/maven`. `-Pml2Library=PATH` packs a library from another folder.

## Stream one generation

Use a worker thread. Opening is asynchronous, `awaitEvent(timeoutMs)` blocks until an event or the timeout, and closing cancels and joins the worker.

~~~kotlin
import dev.ml2.*

fun generate(path: String, prompt: String, write: (String) -> Unit) {
    val options = ModelSettings(threads = 2, context = 512, batch = 8, outputLimit = 32)
    Ml2Model.open(path, options).use { model ->
        while (true) {
            when (val event = model.awaitEvent(100)) {
                null -> Unit
                is Event.Ready -> model.submit(prompt, Mode.CHAT)
                is Event.Text -> write(event.text)
                is Event.Finished -> return
                is Event.Cancelled -> return
                is Event.Calibrated -> Unit
                is Event.Failed -> error(event.message)
            }
        }
    }
}
~~~

* Zero threads, context or batch select runtime defaults. Pass `Mode.COMPLETE` for raw completion. Override the output cap with `submit(prompt, Mode.CHAT, limit = 16)`.
* `awaitEvent(timeoutMs)` returns the same events as `poll()`. It returns null on timeout, or when `cancel` wakes it before an event; call it again. Its wait holds no session lock, so `cancel`, `trim` and `close` run while it waits. Keep the timeout short (the sample app uses 100 ms) so a close is seen promptly. `poll()` remains for a single nonblocking check.
* Use one event consumer. The session accepts one request at a time. `submit` returns the request ID. `cancel(0)` cancels loading and `cancel(id)` cancels generation. Read the terminal event before retrying. Reopen after a failed or cancelled load.
* `Event.Ready` reports the verified digest. Text preserves split UTF-8 code points. `Event.Finished` reports token counts, stop-token versus limit, elapsed microseconds and first-token time when available. `trim()` schedules cache release. `close()` is idempotent.

## Chat with memory

Chat keeps earlier turns only when the app opens a conversation. Start one with `beginConversation()`, then send each message with `sendTurn(message)`. Each turn streams like a request. `beginConversation()` again starts a new chat, and `endConversation()` discards the transcript.

~~~kotlin
model.beginConversation()        // wait for Event.Finished
model.sendTurn("What is the capital of France?")
// ... Text events, then Event.Finished with promptTokens for the whole transcript
model.sendTurn("And its main river?")
model.endConversation()          // or beginConversation() for a new chat
~~~

* A reply joins the transcript only when its turn finishes. A cancelled or failed turn leaves the chat as it was. Send the same message again.
* The transcript has no sliding window. A turn that would not fit the context fails. Begin a new chat to go on.
* Each turn resumes from the state the previous turn saved. Attention-only models reuse any shared token. Models with convolution layers (LFM2) reuse whole 16-token pages, so up to 15 tokens are evaluated again. The previous reply's tokens are reused from decoding. Every reply stays byte-identical to a fresh evaluation, so the first token of a later turn is faster but not free.
* While a conversation is open, `setPrefixReuse` does not apply. Ending it restores the setting from before.

## Control one request

`submit(prompt, mode, limit, options)` takes a `RequestOptions`. Without it a request is greedy, as before.

~~~kotlin
val options = RequestOptions(
    grammar = "root ::= \"yes\" | \"no\"",
    stopStrings = listOf("\n\n"),
    sampling = SamplingParams(temperature = 0.7f, topP = 0.9f, seed = 1L),
    logprobs = true
)
model.submit(prompt, Mode.CHAT, 64, options)
~~~

* **Grammar.** GBNF text that starts at the rule `root`. Rule names use lowercase letters, digits, `-` and `_`.
* **Stop strings.** Up to 32, each up to 256 bytes. The text stops before the first match.
* **Sampling.** Temperature 0 is greedy. The same seed gives the same text.
* **Log-probabilities.** `Event.Text` then carries `tokenId` and `logprob`, taken before the grammar limits the choice.
* **Prompt slots.** `prefixSlot` keeps up to four prompt starts in memory at once, with `setPrefixReuse(true)`. `clearPrefixSlot` drops one.
* **Raw prompts.** In `Mode.COMPLETE`, spellings such as `<|im_start|>` are read as control tokens since 0.5.0. Use `parseSpecial = false` for text from a user, so that it cannot add a turn. Chat mode always treats them as plain text.

`submitTokens` takes prepared token IDs. `trimLight` frees caches and saved prompt starts but keeps the weights, so the next request starts fast. Grammar, sampling and log-probabilities turn guess-ahead off for that request. Conversations are always greedy.

## Optional Adreno access check

Call `Ml2Model.probeAdreno()` from a worker in the caller process. The result includes `access`, `osError`, `modelLabel` and optional `identity`. When `access` is `UNVERIFIED`, inspect `identity?.chipId?.toString(16)`, `identity?.compatibility` and both property errors. This diagnostic requires no model session and leaves model settings unchanged. See the [Adreno notes](ADRENO_RUNTIME.md) for details.

Use `Ml2Model.checkAdrenoSubmission()` on a worker only when explicitly testing GPU access. This separate call opens the device for writing. It requests two temporary allocations, a context and one fixed command. `AdrenoSubmission.MarkerVerified` returns the raw chip ID and timestamp after readback and cleanup. `AdrenoSubmission.Failed` returns the stage and optional OS error. The timestamp wait requests two seconds and driver teardown may take longer. This check does not execute shaders or change model routing.

## Verify

Run `bash native/android/test.sh` to check settings, split UTF-8 and requests that end one after the other. With `ML2_SMOL` set to the verified SmolLM2 GGUF and Clang with C++26 support installed, the same command tests the Linux JNI boundary, load and request cancellation, trim, retry and byte parity against the CPU CLI at two threads, context 512, batch 8 and output caps 12 and 16. On 20 December 2026 the same test, without its two GPU checks, also passed on a Xiaomi Pad 7 tablet (Snapdragon SM7675) in a shell process. The [sample app](../apps/android/README.md) runs the connector inside a packaged app on the same tablet.

## Build settings

Both `scripts/android-arm64.sh` and `native/android/build.sh` use thin LTO by default and take these optional variables.

| Variable | Effect |
|---|---|
| `ML2_BUILD_LTO=off` or `fat` | Plain release profile, or fat LTO (thin is the default) |
| `ML2_BUILD_CPU=sm7635` | Builds in dotprod, i8mm, LSE and RCpc. The result crashes on CPUs without them |
| `ML2_BUILD_PGO=file.profdata` | Uses a merged profile, such as `train.profdata` from [ANDROID_PGO.md](ANDROID_PGO.md) |

The default build writes to `target/aarch64-linux-android/thin` and `target/connector`. A build with any other setting is written to its own folder, such as `target/connector-nolto`. On a phone, thin LTO plus the pin and repack switches gave the fastest first token; chip-specific features added nothing. Profiles are trained with the command line program, so check how much of one applies to the library before trusting a library result.

## Automatic plan (opt-in)

`ML2_AUTO_PLAN=1` makes the worker choose prefill and decode widths and the
repack budget from battery, thermal status and free memory at the start of each
request (never during one). The policy and its first-guess thresholds are in
`crates/ml2-hardware/src/plan.rs`. Explicit `ML2_DECODE_THREADS`,
`ML2_REPACK_MIB` and `ML2_PIN_EACH` always win. The repack budget is only
managed with `ML2_ARM_REPACK=1`. There is no FFI flag yet.
