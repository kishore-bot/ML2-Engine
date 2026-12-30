# ML2 user guide

This guide takes you from a first run to an app. It links to the detailed pages instead of repeating them: [settings](SETTINGS.md), [C interface](C_API.md), [Kotlin connector](ANDROID_CONNECTOR.md), [benchmarks](BENCHMARKS.md).

## What ML2 is

ML2 runs GGUF language models on an ARM64 Android device. The CPU does the work, and on the Snapdragon SM7675 and some other chips the GPU helps with replies of Q4_0, Q8_0 and Q4_K_M models. It is written in Rust and needs no llama.cpp, OpenCL, Vulkan or vendor SDK. You can use it three ways:

- **Command line program** (`ml2`), to try a model on a device.
- **C interface** (`include/ml2.h`), for C and C++ apps.
- **Kotlin connector** (`dev.ml2`), for Android apps.

Replies are the same at every thread count and with or without guess-ahead, so you can tune speed without changing the text.

## Supported devices and models

ML2 needs an ARM64 Android device with Android 11 (API 30) or later. The chip features (dot product, I8MM, FP16) are detected at run time.

Devices measured so far:

| Device | Chip | Use in the docs |
|---|---|---|
| Xiaomi Pad 7 (tablet) | Snapdragon SM7675 | Main benchmarks against llama.cpp |
| Nothing Phone (3a) Pro | Snapdragon SM7635 | Partial benchmark only (Qwen3 1.7B, single runs) |

Status of each model family. "Phone or tablet" means run on an Android device. "Computer" means a real checkpoint run on an x86 computer and compared with llama.cpp b12377 (or the cited llama.cpp build). "Synthetic only" means tests on small generated models, with no real checkpoint run.

| Family (`architecture`) | Example models | Phone or tablet | Computer | Synthetic only |
|---|---|---|---|---|
| Qwen3 (`qwen3`) | Qwen3 1.7B | Yes: tablet (benchmarks) and Nothing phone (partial) | Not listed | |
| LFM2.5 (`lfm2`) | LFM2.5 1.2B | Yes: tablet (benchmarks) | Not listed | |
| LFM2 MoE (`lfm2moe`) | LFM2-8B-A1B | No | Yes: 96-token reply identical to llama.cpp at 1, 4 and 8 threads; decode about 2x slower | |
| Llama (`llama`) | SmolLM2 135M | Connector test passes on the tablet (no benchmark) | Not listed | |
| Llama 3.2 (`llama`, `rope_freqs`, llama-bpe) | Llama 3.2 1B | No | Yes: byte-identical to llama.cpp with repacking off | |
| Llama 3.2 3B | Llama 3.2 3B | No | No | Yes |
| Qwen 2.5 (`qwen2`) | Qwen 2.5 1.5B | No | Yes: within llama.cpp's own repacking spread | |
| Gemma 3 text (`gemma3`) | Gemma 3 1B | No | Yes: chat differs from llama.cpp first at character 97, completion at 109, within llama.cpp's spread | |
| Gemma 3 text (`gemma3`) | Gemma 3 4B | No | No | Yes |

Gemma 3 vision models and the 27B model are refused with a message.

Formats: F32, F16, BF16, Q8_0, Q6_K, Q5_K, Q5_0, Q5_1, Q4_K, Q4_0, Q4_1, IQ4_NL, IQ4_XS, Q3_K and Q2_K. Q4_K_M, Q4_0 and Q8_0 files use the fastest code. The context limit is 8,192 tokens, and the engine uses the smaller of that and the model's own limit. A file that asks for something the engine does not implement is rejected with a message.

## Get a build

**Release.** Download the CLI archive from the releases page of this repository and unpack it. The [README quick start](../README.md#-quick-start) names the file. To build it yourself, follow the steps below.

**Build the CLI.** Build on Linux or WSL. You need Rust 1.100 or later, the `aarch64-linux-android` target and the Linux NDK r30.

~~~sh
rustup target add aarch64-linux-android
export ANDROID_NDK=/path/to/android-ndk-r30
bash scripts/android-arm64.sh
cp target/aarch64-linux-android/thin/ml2 .
~~~

`scripts/android-flags.sh` sets the build options:

| Variable | Effect |
|---|---|
| `ML2_BUILD_LTO=off` or `fat` | Plain release profile, or fat LTO with symbols stripped, as in the published releases from 0.2.0. The default is thin LTO, which is as fast. |
| `ML2_BUILD_CPU=sm7635` | Builds for dot product, I8MM, LSE and RCpc. The result crashes (SIGILL) on CPUs without them. |
| `ML2_BUILD_PGO=file.profdata` | Uses a merged profile. See [profile-guided builds](ANDROID_PGO.md). |

**Build the connector.** `bash native/android/build.sh` needs `ANDROID_NDK` (NDK r30, 30.0.16248370), `KOTLIN_HOME` (the tested pair is JDK 21 and Kotlin 2.4.0) and the Rust target. It writes `target/connector/ml2.jar` and `libml2_jni.so`. See the [connector guide](ANDROID_CONNECTOR.md).

**Build the sample app.** `bash apps/android/build.sh` needs the same NDK and Kotlin variables, plus an Android SDK with build tools 36.0.0 and platform `android-36`. The app is signed with a throwaway key, so do not publish it. See the [sample app](../apps/android/README.md).

Run `bash scripts/verify-arm-phone.sh` to build the Android programs and run the ARM tests in an emulator. It never uses a phone.

## Run the command line program

Copy the program and a GGUF model to the device, then open a shell:

~~~sh
adb push ml2 model.gguf /data/local/tmp/
adb shell
cd /data/local/tmp && chmod +x ml2
./ml2 model.gguf chat "What is the capital of France?"
~~~

The full form is:

~~~text
ml2 MODEL.gguf complete|chat TEXT [TOKENS [THREADS [CONTEXT]]]
~~~

- `complete` sends the text as raw text. `chat` wraps it in the model's chat template. Each run is one request, so `chat` does not remember earlier runs.
- `TOKENS` is the reply limit (default 32).
- `THREADS` defaults to a count chosen from the processor. `ML2_DECODE_THREADS` and `ML2_PREFILL_THREADS` cannot exceed it.
- `CONTEXT` is the number of positions (default 2,048).
- Use `@stdin` as the text to read it from standard input.
- The reply goes to standard output and the timings to standard error, so `./ml2 ... > reply.txt` keeps the timings on screen.

`ml2 bandwidth [--mib 512] [--seconds 2] [--json]` measures streaming read bandwidth by core set. It needs no model.

`ml2 hardware` prints as JSON what ML2 can see of the processor, GPU and memory. It needs no model either. The [Snapdragon 7 and 8 page](SNAPDRAGON_7_AND_8.md) explains the fields.

## Settings

Settings are environment variables. They are read once per process, so start a new process for each comparison. The defaults are the fastest settings measured. This table has the ones you are most likely to use. The [settings page](SETTINGS.md) has the full list and marks the experiments.

| Variable | Effect |
|---|---|
| `ML2_DECODE_THREADS`, `ML2_PREFILL_THREADS` | Threads for the reply and for the prompt. The CLI accepts 1 up to the thread count. |
| `ML2_BATCH` | Prompt tokens per batch (CLI). The library default is 48. |
| `ML2_SPEC_NGRAM` | Most guess-ahead tokens per step. The default is 15. `0` turns guess-ahead off, which is what plain speed comparisons need. Whether a pass is worth verifying uses the verify-to-decode cost ratios measured once during calibration (frozen for the session), or built-in defaults when calibration did not run. Output does not depend on these costs. |
| `ML2_KV_BITS` | History precision: `16` (default), `4` or `2`. `4` and `2` are experimental and lossy. |
| `ML2_ARM_REPACK` | `0` keeps the weight layout of the file. `1` builds separate copies under `ML2_REPACK_MIB`. |
| `ML2_ARM_ISA` | Highest instruction set to use: `auto`, `neon`, `dotprod` or `i8mm`. |
| `ML2_ATTN_HALF=0` | Uses FP32 attention. Slower on long prompts, and the scores differ slightly. |
| `ML2_HEAD_SCREEN=0` | Scores the full output matrix. Same tokens, slower. |
| `ML2_STREAM=1` | Reads weights from the file while running (CLI). For models that do not fit in memory. Much slower. |
| `ML2_AUTO_PLAN=1` | C and Kotlin only. Chooses thread counts from battery, heat and memory before each request. |
| `ML2_PROFILE=1` | Prints timings and kernel counts as JSON. It slows the run, so do not time with it. |
| `ML2_PROGRESS=1` | Prints the thread count and batch of every step. |
| `ML2_SPEC_STATS=1` | Prints guess-ahead passes and their times. |
| `ML2_BACKEND` | Unset, a run uses the CPU, and for Q4_0, Q8_0 and Q4_K_M replies also the GPU on [some chips](ADRENO_RUNTIME.md#which-chips). `cpu` keeps everything on the CPU, with the same text. The full GPU and Hexagon paths are experiments and fail with an error here. See [settings](SETTINGS.md#choosing-the-processor). |

Test-only variables such as `ML2_SMOL`, `ML2_LFM`, `ML2_QWEN`, `ML2_QWEN25`, `ML2_LLAMA32` and `ML2_GEMMA3` point the ignored model tests at a GGUF file. See [README checks](../README.md#-checks).

## Chat memory

The CLI `chat` runs are single-turn. To keep earlier turns, the app must open a conversation:

- **C:** `ml2_conversation_v1` with `ML2_CONVERSATION_BEGIN`, `ML2_CONVERSATION_TURN` and `ML2_CONVERSATION_END`. See [C interface](C_API.md#multi-turn-chat).
- **Kotlin:** `beginConversation()`, `sendTurn(message)` and `endConversation()`. See [connector](ANDROID_CONNECTOR.md#chat-with-memory).
- **Sample app:** the chat screen keeps its conversation, and "New chat" starts a new one.

Rules that apply to all of them:

- A reply joins the transcript only when its turn finishes. A cancelled or failed turn changes nothing, so send the same message again.
- Reuse between turns: attention-only models reuse any shared token. Models with convolution layers (LFM2) reuse whole 16-token pages, so up to 15 tokens of the transcript are evaluated again each turn.
- There is no sliding window. A turn that would not fit the context fails. Start a new conversation to go on.
- Each turn is byte-identical to a fresh evaluation of the whole transcript. A later turn is faster than a fresh one, but it is not free.
- Qwen3 keeps the empty thinking block of earlier replies, so later replies can differ a little from the official template.

The chat screen of the sample app has been built but not run on a device.

## Use the C interface

The [C interface](C_API.md) is in [include/ml2.h](../include/ml2.h). The steps are:

1. Set the size and ABI version fields of every options, request and event struct (`ML2_ABI_VERSION`). All lengths are in bytes.
2. Call `ml2_open_v1` with the model path. Loading is asynchronous: poll request 0 until READY, ERROR or CANCELLED.
3. Call `ml2_submit_v1` with a strictly increasing positive request ID. Poll until FINISHED, CANCELLED or ERROR. Join the PIECE bytes as they arrive, because a UTF-8 character can be split across pieces.
4. Check every return value before reading a result. `ml2_submit_v1` returns BUSY until the previous terminal event is read.
5. Use `ml2_cancel_v1` to stop a request, `ml2_trim_v1` to release cached weights between requests, and `ml2_close_v1` to close. Call `ml2_close_v1` off the main thread.

## Use the Kotlin connector

The [Kotlin connector](ANDROID_CONNECTOR.md) wraps the C interface with a JNI library. Put `ml2.jar` on the classpath, package `libml2_jni.so` under `arm64-v8a`, and keep the `dev.ml2.Native` JNI names when shrinking code.

The usual pattern is one worker thread that owns the model. It opens the model, polls for events and streams text to the screen. Use `Ml2Model.open(path, ModelSettings(...))` in a `use` block, and `submit(prompt, Mode.CHAT)` after `Event.Ready`. Use one poll consumer, because the session takes one request at a time. The [connector guide](ANDROID_CONNECTOR.md#stream-one-generation) has a full example.

## Performance tips

- **Use a release build.** Debuggable apps compile code while they run. In the sample app test the first token took about 1.35 to 1.40 s in a debuggable build, against about 1.13 s inside the release app.
- **Keep the model open.** Reuse the handle across requests so verified weights stay resident when memory allows.
- **Prepare a shared start once.** `prepare_prefix` (C: `ml2_prepare_prefix_v1`, Kotlin: `preparePrefix`) saves the state of a shared prompt start, such as a system prompt, in a file that a later process reads. The file is private to its owner. It holds about 115 KB per token for Qwen3 1.7B and contains the prompt tokens in readable form.
- **Keep guess-ahead on** for normal use. It does not change the reply, and it is faster on repetitive text. Turn it off only when comparing plain decode speed.
- **Leave threads on automatic.** On the Snapdragon SM7675 the automatic choice uses at most five threads, because a sixth made both prompt and decode slower.
- **Expect long prompts to be slow.** On the tablet a 7,151-token prompt took 88.8 s to its first token (benchmarks). Shorten the prompt or reuse a saved prefix.
- **Expect heat to matter.** ML2 lowers its thread count as the device heats up. In a 40-minute run on a warm tablet, every request finished without a thermal warning.
- **Measure properly.** Start each run from full clock speed, in a new process, and take medians. The [benchmark method](BENCHMARKS.md#method) describes the steps.

## Known limits

- Replies from Q4_0, Q8_0 and Q4_K_M models also use the Adreno GPU on some Snapdragon chips. The speed gain is measured only on the Adreno 732 of the Snapdragon SM7675. 15 other A7xx and A8xx chips use it with extra checks if a short trial shows that it helps. Of these only the 810 was tested, and there it does not. The rest run on the CPU. See [which chips](ADRENO_RUNTIME.md#which-chips). The Hexagon path is an experiment and is never chosen automatically.
- The main speed comparison is on one tablet. The phone comparison is partial, with single runs.
- LFM2-8B-A1B decodes about 2x slower than llama.cpp on a computer, and it has not run on a phone.
- Llama 3.2, Qwen 2.5 and Gemma 3 have not run on a phone. Llama 3.2 3B and Gemma 3 4B are checked only with synthetic models.
- Gemma 3 uses a scalar, serial windowed attention kernel, so it is slow. It also forces the FP16 KV cache.
- A conversation has no sliding window. Chat memory exists only where the app opens a conversation.
- A cancelled request can still have emitted text. Text already delivered cannot be recalled.
- The sample app is signed with a throwaway key.

## Troubleshooting

| Symptom | Cause and fix |
|---|---|
| `usage: ml2 MODEL.gguf complete|chat TEXT ...` | Wrong number of arguments. The mode must be `complete` or `chat`. |
| `ML2_DECODE_THREADS must be within 1..=N` | A phase thread count is above the thread count of the run. Lower it, or raise `THREADS`. |
| `ML2_BACKEND must be cpu, auto, htp or hexagon` | An unknown backend name. Use `cpu`. |
| `Adreno inference unavailable` or `HTP disabled` | You asked for an experimental backend. Use the CPU. |
| `SIGILL` at start-up | A build made with `ML2_BUILD_CPU=sm7635` on a CPU without those features. Build the default portable version. |
| The first token is much slower in the app | Check the build type. Use a release build, not a debuggable one. |
| A turn fails with ERROR and the chat does not continue | The transcript does not fit the context. Start a new conversation. |
| The model is refused | The architecture, format or Gemma 3 variant is not supported. See the [model table](#supported-devices-and-models). |
| `ml2_submit_v1` returns BUSY | The previous request has not reached its terminal event yet. Poll until it does. |

## Where to go next

- [Documentation index](README.md) lists every document.
- [Settings](SETTINGS.md), [C interface](C_API.md), [Kotlin connector](ANDROID_CONNECTOR.md) and [sample app](../apps/android/README.md) cover the interfaces in depth.
- [Benchmarks](BENCHMARKS.md) has the measurements and how they were taken.
- [Architecture](ARCHITECTURE.md) explains how the engine works. [Contributing](../CONTRIBUTING.md) explains the rules for changes.
