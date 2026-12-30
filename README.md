# ML2 Engine

<p align="center">
  <img src="docs/assets/banner.svg" alt="ML2 Engine. Fast language models on Android phones and tablets, written in Rust. A chip sends the words of a reply to a tablet" width="100%">
</p>

<p align="center">
  <a href="https://central.sonatype.com/artifact/io.github.kishore-bot/ml2"><img src="https://img.shields.io/badge/Maven%20Central-0.5.0-0369a1?style=for-the-badge&logo=apachemaven&logoColor=white" alt="Maven Central 0.5.0"></a>
  <a href="CHANGELOG.md"><img src="https://img.shields.io/badge/version-0.5.0-2563eb?style=for-the-badge" alt="Version 0.5.0"></a>
  <img src="https://img.shields.io/badge/Android-ARM64-15803d?style=for-the-badge&logo=android&logoColor=white" alt="Platform: Android ARM64">
  <img src="https://img.shields.io/badge/Rust-1.100%2B-c2410c?style=for-the-badge&logo=rust&logoColor=white" alt="Rust 1.100 or later">
  <a href="docs/ANDROID_CONNECTOR.md"><img src="https://img.shields.io/badge/Kotlin-connector-7c3aed?style=for-the-badge&logo=kotlin&logoColor=white" alt="Kotlin connector"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/licence-Apache%202.0-be185d?style=for-the-badge" alt="Licence: Apache 2.0"></a>
</p>

<p align="center">
  <a href="#-speed">⚡ Speed</a> ·
  <a href="#-quick-start">🚀 Quick start</a> ·
  <a href="#-use-it-in-an-app">📱 Use it in an app</a> ·
  <a href="#-supported-models">🧠 Models</a> ·
  <a href="#-documentation">📚 Documentation</a> ·
  <a href="#-contribute-safely">🤝 Contribute</a>
</p>

ML2 runs GGUF models on an Android phone or tablet. The processor does the work, and on the Snapdragon SM7675 and some other chips the GPU helps with replies of Q4_0, Q8_0 and Q4_K_M models. It needs no llama.cpp, OpenCL, Vulkan or vendor SDK. You can use it as a command line program, a C library or a Kotlin library.

<p align="center">
  <img src="docs/assets/stats.svg" alt="29.0 tokens per second and 1.09 seconds to the first token with a 177-token prompt, 1.8 times the reply speed of llama.cpp with a 7,151-token prompt, 8K tokens of context" width="100%">
</p>
<p align="center"><sub>Speeds: Qwen3 1.7B Q4_K_M on a Xiaomi Pad 7. <a href="docs/BENCHMARKS.md">Method and caveats</a>.</sub></p>

## ✨ Why ML2

| | |
|---|---|
| ⚡ **Fast on ARM** | Own kernels for I8MM, dot product and FP16, chosen at run time from what the processor supports. |
| 🎮 **GPU help** | The Adreno GPU does part of each Q4_0, Q8_0 or Q4_K_M reply beside the processor, with the same text. Measured on the Adreno 732, chosen by a short speed trial on [15 other Adreno models](docs/ADRENO_RUNTIME.md#which-chips). |
| 🪶 **Small in memory** | Weights are rearranged in place, so there is no second copy. |
| 🎯 **Finds its settings** | ML2 measures on each device how much the GPU should do and how many threads a reply needs, and saves the result. |
| 🔥 **Aware of the device** | The thread count follows heat and free memory. |
| 🎛️ **Controlled output** | Grammars (GBNF), stop strings, sampling and log-probabilities for each request. |
| 🔮 **Faster repeated text** | The engine guesses ahead from earlier text and checks every guess, so the reply stays the same. |
| 💾 **Quick restarts** | The state of a shared prompt start can be saved to a file and reused. |
| 💬 **Real conversations** | Multi-turn chat reuses earlier turns instead of reading them again. |

## ⚡ Speed

Xiaomi Pad 7 tablet (Snapdragon SM7675), Q4_K_M models, against llama.cpp of 19 December 2026 at the fastest settings found for it.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/assets/speed-dark.svg">
  <img src="docs/assets/speed-light.svg" alt="Bar chart of reply speed in tokens per second. ML2 is faster than llama.cpp in all seven cases">
</picture>

<p align="center">
  <img src="docs/assets/race.svg" alt="60 tokens of a reply in real time after a 7,151-token prompt: ML2 needs 4.7 seconds, llama.cpp 8.7 seconds" width="100%">
</p>

The first token of the reply also arrives sooner:

| Model | Prompt tokens | ML2 | llama.cpp |
|---|---:|---:|---:|
| Qwen3 1.7B | 177 | **1.09 s** | 1.34 s |
| Qwen3 1.7B | 3,521 | **32.9 s** | 41.2 s |
| LFM2.5 1.2B | 922 | **4.14 s** | 5.29 s |
| 4B model | 177 | **2.82 s** | 3.64 s |

This is one tablet. A partial comparison on a Nothing Phone (3a) Pro (SM7635) is also in the benchmarks: there ML2 led on the 881- and 3,521-token prompts and was about equal on the 177-token prompt. See [all results, caveats and the method](docs/BENCHMARKS.md).

### New in 0.5.0

Replies are faster than in 0.4.0 and take less processor time, with the same text:

| Model | Reply, 0.4.0 | Reply, 0.5.0 | Processor time |
|---|---:|---:|---:|
| Qwen3 1.7B Q4_0 | 30.3 tok/s | **37.3 tok/s** | 42% less |
| LFM2.5 1.2B Q4_K_M | 53.4 tok/s | **55.9 tok/s** | 13% less |
| Qwen3 0.6B Q8_0 | 65.6 tok/s | **66.8 tok/s** | 11% less |
| Qwen3 1.7B Q8_0 | 24.9 tok/s | **25.1 tok/s** | 10% less |

Xiaomi Pad 7, 5 threads, prompts of 295 to 343 tokens, replies of up to 200 tokens, guess-ahead off, medians of three runs taken in turn. Processor time is for the whole request. Reading the prompt is as fast as before.

**Phones without I8MM** gain the most, because they now use the fast weight layout too:

| Model | Prompt, 0.4.0 | Prompt, 0.5.0 | Reply, 0.4.0 | Reply, 0.5.0 |
|---|---:|---:|---:|---:|
| Qwen3 1.7B Q4_0 | 36 tok/s | **136 tok/s** | 24 tok/s | **34 tok/s** |
| LFM2.5 1.2B Q4_K_M | 97 tok/s | **170 tok/s** | 42 tok/s | **52 tok/s** |
| Qwen3 0.6B Q8_0 | 225 tok/s | **394 tok/s** | 49 tok/s | **64 tok/s** |

Measured on the same tablet with I8MM switched off (`ML2_ARM_ISA=dotprod`), medians of two runs. A phone that really lacks it has not been tested, and its processor is slower.

### Q4_0 and Q8_0 against llama.cpp

| Model | Prompt, ML2 | Prompt, llama.cpp | Reply, ML2 | Reply, llama.cpp |
|---|---:|---:|---:|---:|
| Qwen3 1.7B Q4_0 | **170 tok/s** | 154 tok/s | **35.9 tok/s** | 24.4 tok/s |
| Qwen3 0.6B Q8_0 | **460 tok/s** | 404 tok/s | **64.3 tok/s** | 38.6 tok/s |
| Qwen3 1.7B Q8_0 | **169 tok/s** | 134 tok/s | **23.6 tok/s** | 15.2 tok/s |

Xiaomi Pad 7, 4 threads each, 343-token prompt, 64-token reply at the same depth, guess-ahead off, medians of three runs taken in turn. llama.cpp of 19 December 2026 ran on the processor, without KleidiAI, which was slower here in a short check with Q4_0. ML2 was a development build of 0.5.0 before the thread choice, with the GPU. Battery use was not measured. `ML2_BACKEND=cpu` turns the GPU off.

## 🚀 Quick start

You need an ARM64 device with Android 11 or later and a [supported](#-supported-models) GGUF file.

**1. Get the program.** Download `ml2-0.5.0-android-arm64-cli.tar.gz` from the [releases](../../releases/latest) and unpack it:

~~~sh
tar xzf ml2-0.5.0-android-arm64-cli.tar.gz
~~~

<details>
<summary>Or build it yourself</summary>

Build on Linux or WSL with Rust 1.100 or later, the `aarch64-linux-android` target and NDK r30.

~~~sh
rustup target add aarch64-linux-android
export ANDROID_NDK=/path/to/android-ndk-r30
bash scripts/android-arm64.sh
cp target/aarch64-linux-android/thin/ml2 .
~~~

</details>

**2. Copy it to the device with a model and run it.**

~~~sh
adb push ml2 model.gguf /data/local/tmp/
adb shell
cd /data/local/tmp && chmod +x ml2
./ml2 model.gguf chat "What is the capital of France?"
~~~

<p align="center">
  <img src="docs/assets/terminal.svg" alt="A recorded run on a Xiaomi Pad 7: the first token after 59 ms and the whole reply, The capital of France is Paris, after 295 ms" width="100%">
</p>

The full form is `ml2 MODEL.gguf complete|chat TEXT [TOKENS [THREADS [CONTEXT]]]`. The defaults are 32 tokens, a thread count chosen from the processor and 2,048 positions. Use `@stdin` as the text to read it from standard input. Replies go to standard output and timings to standard error.

## 📱 Use it in an app

<p align="center">
  <img src="docs/assets/install.svg" alt="One line to install, a 2.0 MB package, Android 11 or later on ARM64, with a Kotlin interface" width="100%">
</p>

**📦 Add ML2 from Maven Central** in `build.gradle.kts`:

~~~kotlin
implementation("io.github.kishore-bot:ml2:0.5.0")
~~~

🧠 **Bring a model.** Your app supplies the GGUF file. Q4_K_M, Q4_0 and Q8_0 files use the fastest code.<br>
💬 **Stream a reply.** Copy the [Kotlin example](docs/ANDROID_CONNECTOR.md#stream-one-generation).

| Interface | Start here |
|---|---|
| 💜 Kotlin | [Connector guide](docs/ANDROID_CONNECTOR.md) |
| 💙 C and C++ | [C interface guide](docs/C_API.md) and [ml2.h](include/ml2.h) |
| 🦀 Rust | `ml2_runtime::Session`, with examples in the [session tests](crates/ml2-runtime/tests/session.rs) |

## 🧠 Supported models

| | |
|---|---|
| Architectures | `qwen3`, `lfm2`, `lfm2moe` (LFM2-8B-A1B), `llama` (Llama 3.2 and SmolLM2), `qwen2` (Qwen 2.5), `gemma3` (Gemma 3 text) |
| Run on a phone or tablet | Qwen3 and LFM2.5 (benchmarks), SmolLM2 (connector test) |
| Run on a computer against llama.cpp | Llama 3.2 1B, Qwen 2.5 1.5B, Gemma 3 1B, LFM2-8B-A1B. Llama 3.2 1B matches llama.cpp byte for byte with repacking off; the others are within llama.cpp's own spread. Not yet run on a phone. |
| Synthetic tests only | Llama 3.2 3B and Gemma 3 4B. Gemma 3 vision tensors and the 27B model are refused. |
| Formats | F32, F16, BF16, Q8_0, Q6_K, Q5_K, Q5_0, Q5_1, Q4_K, Q4_0, Q4_1, IQ4_NL, IQ4_XS, Q3_K, Q2_K |
| Fastest formats | Q4_K and Q6_K (as in Q4_K_M files), Q4_0 and Q8_0 |
| Context | Up to 8,192 tokens |

The [guide](docs/GUIDE.md#supported-devices-and-models) has the status of each family.

A file that asks for something the engine does not implement is rejected with a message.

## 🧩 How it fits together

~~~mermaid
flowchart TD
    CLI[Command line] --> RT
    KT[Kotlin connector] --> FFI[C interface]
    C[C and C++ apps] --> FFI
    FFI --> RT[Runtime<br>sessions, sampling, guess-ahead]
    RT --> HW[Hardware and policy<br>threads, heat, memory]
    RT --> DEC[Decoder<br>tokenizer, layers, history]
    DEC --> TEN[Tensor<br>GGUF reader, ARM kernels]
    DEC -.Q4_0, Q8_0 and Q4_K_M replies.-> GPU[Adreno GPU]
    classDef app fill:#2563eb,stroke:#1e3a8a,color:#fff
    classDef api fill:#7c3aed,stroke:#4c1d95,color:#fff
    classDef core fill:#be185d,stroke:#831843,color:#fff
    classDef low fill:#c2410c,stroke:#7c2d12,color:#fff
    classDef lab fill:#475569,stroke:#1e293b,color:#fff
    class CLI,KT,C app
    class FFI api
    class RT,DEC core
    class HW,TEN low
    class GPU lab
~~~

| Folder | Contents |
|---|---|
| `apps/cli` | Command line program |
| `apps/android` | [Sample app](apps/android/README.md) |
| `crates/ml2-runtime` | Sessions, sampling, guess-ahead and heat control |
| `crates/ml2-decoder` | Model loading, tokenizer, layers, attention and history |
| `crates/ml2-tensor` | GGUF reader, number formats and ARM kernels |
| `crates/ml2-hardware`, `crates/ml2-policy` | Processor detection, thread choice and memory limits |
| `crates/ml2-ffi`, `include` | C interface |
| `crates/ml2-compute` | Adreno GPU: rows of Q4_0, Q8_0 and Q4_K_M replies, and an experiment |
| `native` | Kotlin connector and Hexagon experiment |
| `scripts` | Builds, checks and phone measurements |

## 📚 Documentation

| Topic | Read |
|---|---|
| Start | [User guide](docs/GUIDE.md), [index of all docs](docs/README.md) |
| Use | [Settings](docs/SETTINGS.md), [Kotlin connector](docs/ANDROID_CONNECTOR.md), [C interface](docs/C_API.md), [sample app](apps/android/README.md) |
| Results | [Benchmarks and method](docs/BENCHMARKS.md), [changelog](CHANGELOG.md) |
| Design | [Architecture](docs/ARCHITECTURE.md), [attention and history](docs/ATTENTION_KV.md), [profile-guided builds](docs/ANDROID_PGO.md) |
| Experiments | [Adreno runtime](docs/ADRENO_RUNTIME.md), [SmolLM2 on Adreno](docs/ADRENO_SMOL.md), [Hexagon runner](native/hexagon/README.md), [Hexagon evidence bundle](docs/HTP_BUNDLE.md) |

## ✅ Checks

~~~sh
cargo fmt --all --check
cargo clippy --locked --workspace --all-targets --all-features -- -D warnings
cargo test --locked --workspace --all-features
~~~

Tests with real models are ignored by default. Set `ML2_SMOL`, `ML2_LFM`, `ML2_QWEN`, `ML2_QWEN25`, `ML2_LLAMA32` or `ML2_GEMMA3` to the matching GGUF file and add `-- --ignored --test-threads=1`.

## 🤝 Contribute safely

<p align="center">
  <img src="docs/assets/contribute.svg" alt="Your fork, a pull request without secrets, the owner starts the checks, lints, tests and build run, the owner reviews and merges" width="100%">
</p>

Fork the project, change what you like in your fork, and open a pull request to `prod-release`. The [contributing guide](CONTRIBUTING.md) lists the checks.

- 🔒 A pull request from outside runs no workflow until the owner starts it, and then without secrets and with read-only rights.
- 👀 Pull requests need the owner's review and passing checks.
- 🏷️ The history of `prod-release` and published version tags cannot be rewritten.
- 📦 Get ML2 only from [Maven Central](https://central.sonatype.com/artifact/io.github.kishore-bot/ml2) or the [releases](../../releases) of this repository. The releases have `SHA256SUMS`. Forks are not checked by this project.
- 🛡️ Report security problems [in private](../../security/advisories/new).

## 🚧 Known limits

- Replies from Q4_0, Q8_0 and Q4_K_M models also use the Adreno GPU on some Snapdragon chips. The speed gain is measured only on the Adreno 732 of the Snapdragon SM7675. 15 other A7xx and A8xx chips use it with extra checks if a short trial shows that it helps. Of these only the 810 was tested, and there it does not. The rest run on the CPU. See [which chips](docs/ADRENO_RUNTIME.md#which-chips). The Hexagon path is an experiment and is never chosen automatically.
- The main speed comparison is on one tablet. The phone comparison is partial (single runs) and does not cover every prompt length.
- LFM2-8B-A1B (`lfm2moe`) matched llama.cpp on a computer but decodes about 2x slower there, because its experts are read without repacking. It has not run on a phone.
- Llama 3.2, Qwen 2.5 and Gemma 3 have not run on a phone. The chat screen of the sample app has not been run on a device.
- Chat remembers earlier turns only after the caller opens a conversation (`begin_conversation`, `ml2_conversation_v1` or `beginConversation`). Otherwise each question starts fresh.
- A conversation has no sliding window. A turn that would not fit the context fails and changes nothing, so start a new chat to go on.
- A cancelled turn is rolled back. Send the same message again.
- In a conversation, Qwen3 keeps the empty thinking block of earlier replies. The official template removes it, so later replies can differ a little from that template.

## 📄 Licence

[Apache License 2.0](LICENSE). Parts that come from other projects are listed in the [third-party notices](THIRD_PARTY_NOTICES.md).

<p align="center"><sub>Built with 🦀 Rust for 📱 Android ARM64 · <a href="../../issues/new/choose">Report a problem</a> · <a href="SECURITY.md">Security</a> · <a href="CODE_OF_CONDUCT.md">Code of conduct</a></sub></p>
