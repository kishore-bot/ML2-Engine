# Sample app

A small chat screen that shows how to use the [Kotlin connector](../../docs/ANDROID_CONNECTOR.md). One worker thread owns the model and the screen only shows its events. The chat keeps its conversation: each question is a turn that sees the earlier ones. "New chat" clears the screen and starts an empty conversation.

## Build and install

Build on Linux or WSL. Gradle is not needed. Set the Linux NDK r30, the Kotlin compiler and an Android SDK with build tools 36.0.0 and platform `android-36`. A Windows SDK works from WSL.

~~~sh
export ANDROID_NDK=/path/to/android-ndk-r30
export KOTLIN_HOME=/path/to/kotlinc
export ANDROID_SDK=/path/to/Android/Sdk
bash apps/android/build.sh
adb install -r target/sample/ml2-sample.apk
~~~

The app is signed with a throwaway key, so do not publish it.

## Add a model

Start the app once so that its folder exists, then copy a GGUF file and start it again.

~~~sh
adb push model.gguf /sdcard/Android/data/dev.ml2.sample/files/
~~~

## Chat

The first question opens a conversation on the model. Later questions continue it. "New chat" starts over. A reply that fails or is cancelled does not enter the conversation, so the same question can be asked again. A conversation stops when it no longer fits the context. Then press "New chat". The timed test below never opens a conversation, so it runs as before.

## Timed test

Extras start a fixed test and write the result to the log under the tag `ML2Sample`. Stop the app first, because the engine reads `env` once per process.

~~~sh
adb shell am force-stop dev.ml2.sample
adb shell am start -n dev.ml2.sample/.MainActivity --es model model.gguf \
  --ei repeat 8 --ei runs 3 --ei limit 64 --es env ML2_SPEC_NGRAM=0
adb logcat -s ML2Sample
~~~

| Extra | Meaning |
|---|---|
| `model` | File name. The first model found is used without it |
| `repeat`, `runs`, `limit` | Prompt length in sentences, number of requests and reply tokens |
| `threads`, `context` | Session settings |
| `wait_ms` | Longest wait per `awaitEvent` call in milliseconds, 100 by default. Events wake the wait at once; this only bounds how long a close takes to notice |
| `log` | With `--ez log true` the engine writes its diagnostics to `engine.log` beside the models |
| `env` | [Engine settings](../../docs/SETTINGS.md) as `NAME=value`, separated by commas |

## Speed inside an app

Xiaomi Pad 7, Qwen3 1.7B Q4_K_M, 177-token prompt, guess-ahead off, every run started at full clock speed and in alternating order, 20 December 2026. Medians of the first request.

| | First token | Runs |
|---|---:|---:|
| Command line program, app closed | 1.02 s | 8 |
| This library from a shell process, app closed | 1.04 s | 4 |
| Command line program, app open on the screen | 1.06 s | 4 |
| This library inside the app | 1.13 s | 8 |

Replies ran at about 30 tok/s on the command line and 27 tok/s in the app.

- The library adds almost nothing. An app is about 10% slower because of where it runs: an open app costs about 4%, and the cause of the rest is not known.
- Raising the thread priority with `Process.setThreadPriority(-10)` did not help the library: 1.16 s against 1.12 s in the same test.
- Do not judge speed with a debuggable app. Android then compiles the app's code while it runs, which used 3.4 s of processor time here and raised the first token to about 1.35 to 1.40 s.
- Checking for text every 2 or every 20 ms made no clear difference.
