# ML2 Engine

**A fast language model engine for Android ARM64 phones and tablets, written in Rust.**

![Version](https://img.shields.io/badge/version-0.1.0-blue)
![Platform](https://img.shields.io/badge/platform-Android%20ARM64-green)
![Rust](https://img.shields.io/badge/rust-1.100%2B-orange)

ML2 runs GGUF models on the CPU of an Android phone or tablet. It needs no llama.cpp, GPU driver or vendor SDK. You can use it as a command line program, a C library or a Kotlin library.

- **Fast on ARM.** Own kernels for I8MM, dot product and FP16, chosen at run time from what the processor supports.
- **Small in memory.** Weights are rearranged in place, so there is no second copy.
- **Aware of the device.** The thread count follows heat and free memory.
- **Faster repeated text.** The engine guesses ahead from earlier text and checks every guess, so the reply stays the same.
- **Quick restarts.** The state of a shared prompt start can be saved to a file and reused.

## Speed

Xiaomi Pad 7 tablet (Snapdragon SM7675), Q4_K_M models, against llama.cpp of 19 December 2026 at the fastest settings found for it.

| Model | Prompt tokens | First token, ML2 | First token, llama.cpp | Reply, ML2 | Reply, llama.cpp |
|---|---:|---:|---:|---:|---:|
| Qwen3 1.7B | 177 | **1.09 s** | 1.34 s | **29.0 tok/s** | 25.0 tok/s |
| Qwen3 1.7B | 3,521 | **32.9 s** | 41.2 s | **18.7 tok/s** | 12.2 tok/s |
| LFM2.5 1.2B | 922 | **4.14 s** | 5.29 s | **44 tok/s** | 37 tok/s |
| 4B model | 177 | **2.82 s** | 3.64 s | **12.6 tok/s** | 11.5 tok/s |

This is one device. No phone has been compared with a current llama.cpp yet. See [all results and the method](docs/BENCHMARKS.md).

## Supported models

| | |
|---|---|
| Architectures | `qwen3`, `lfm2`, `llama` (tested with Qwen3, LFM2.5 and SmolLM2) |
| Formats | F32, F16, BF16, Q8_0, Q6_K, Q5_K, Q5_0, Q5_1, Q4_K, Q4_0, Q4_1, IQ4_NL, IQ4_XS, Q3_K, Q2_K |
| Fastest formats | Q4_K and Q6_K, as in Q4_K_M files |
| Context | Up to 8,192 tokens |

A file that asks for something the engine does not implement is rejected with a message.

## Quick start

Build on Linux or WSL with Rust 1.100 or later, the `aarch64-linux-android` target and NDK r30.

~~~sh
rustup target add aarch64-linux-android
export ANDROID_NDK=/path/to/android-ndk-r30
bash scripts/android-arm64.sh
~~~

Copy the program and a model to the device and run it.

~~~sh
adb push target/aarch64-linux-android/thin/ml2 model.gguf /data/local/tmp/
adb shell
cd /data/local/tmp && chmod +x ml2
./ml2 model.gguf chat "What is the capital of France?"
~~~

The full form is `ml2 MODEL.gguf complete|chat TEXT [TOKENS [THREADS [CONTEXT]]]`. The defaults are 32 tokens, a thread count chosen from the processor and 2,048 positions. Use `@stdin` as the text to read it from standard input. Replies go to standard output and timings to standard error.

## Use it in an app

| Interface | Start here |
|---|---|
| Kotlin | [Connector guide](docs/ANDROID_CONNECTOR.md), built with `bash native/android/build.sh` |
| C and C++ | [C interface guide](docs/C_API.md) and [ml2.h](include/ml2.h) |
| Rust | `ml2_runtime::Session`, with examples in the [session tests](crates/ml2-runtime/tests/session.rs) |

## Project layout

| Folder | Contents |
|---|---|
| `apps/cli` | Command line program |
| `apps/android` | [Sample app](apps/android/README.md) |
| `crates/ml2-runtime` | Sessions, sampling, guess-ahead and heat control |
| `crates/ml2-decoder` | Model loading, tokenizer, layers, attention and history |
| `crates/ml2-tensor` | GGUF reader, number formats and ARM kernels |
| `crates/ml2-hardware`, `crates/ml2-policy` | Processor detection, thread choice and memory limits |
| `crates/ml2-ffi`, `include` | C interface |
| `crates/ml2-compute` | Adreno GPU experiment |
| `native` | Kotlin connector and Hexagon experiment |
| `scripts` | Builds, checks and phone measurements |

## Documentation

- [Architecture](docs/ARCHITECTURE.md), [settings](docs/SETTINGS.md), [attention and history](docs/ATTENTION_KV.md)
- [Benchmarks](docs/BENCHMARKS.md), [profile-guided builds](docs/ANDROID_PGO.md), [changelog](CHANGELOG.md)
- Experiments: [Adreno runtime](docs/PHASE_66.md), [SmolLM2 on Adreno](docs/ADRENO_SMOL.md), [Hexagon runner](native/hexagon/README.md)

## Checks

~~~sh
cargo fmt --all --check
cargo clippy --locked --workspace --all-targets --all-features -- -D warnings
cargo test --locked --workspace --all-features
~~~

Tests with real models are ignored by default. Set `ML2_SMOL`, `ML2_LFM` or `ML2_QWEN` to the matching GGUF file and add `-- --ignored --test-threads=1`.

## Known limits

- All normal runs use the CPU. The Adreno GPU and Hexagon paths are experiments and are never chosen automatically.
- The speed lead is measured on one tablet. No phone has been compared with a current llama.cpp.
- Chat takes a single question. Keeping a conversation is up to the caller.

## Licence

[Apache License 2.0](LICENSE). Parts that come from other projects are listed in the [third-party notices](THIRD_PARTY_NOTICES.md).
