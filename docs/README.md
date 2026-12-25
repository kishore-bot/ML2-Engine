# Documentation index

Start with the [user guide](GUIDE.md) if you are new to ML2.

## Use ML2

| Document | Read it for |
|---|---|
| [User guide](GUIDE.md) | From a first run to an app: devices, models, building, the command line program, settings, chat memory, performance, limits and troubleshooting |
| [Settings](SETTINGS.md) | Every environment variable that changes speed or routing, and which ones are experiments |
| [C interface](C_API.md) | The C functions in [`include/ml2.h`](../include/ml2.h), their limits, and multi-turn chat |
| [Kotlin connector](ANDROID_CONNECTOR.md) | Building the JNI library and `ml2.jar`, streaming replies, and chat memory from Kotlin |
| [Sample app](../apps/android/README.md) | The Android chat app, its timed test, and speed measured inside an app |

## Results

| Document | Read it for |
|---|---|
| [Benchmarks](BENCHMARKS.md) | Measurements against llama.cpp on the tablet and the partial phone comparison, with the method |
| [Changelog](../CHANGELOG.md) | What changed in each version and in the unreleased work |

## Design

| Document | Read it for |
|---|---|
| [Architecture](ARCHITECTURE.md) | How the engine is organised: kernels, memory, scheduling, failure handling |
| [Attention and history](ATTENTION_KV.md) | Tiled attention, FP16 history and the experimental compressed KV cache |
| [Profile-guided builds](ANDROID_PGO.md) | The experimental profile-guided build and how it is checked |

## Experiments (off by default)

| Document | Read it for |
|---|---|
| [Adreno runtime](ADRENO_RUNTIME.md) | The direct GPU access experiment on Adreno chips and its device results |
| [Snapdragon 7 and 8](SNAPDRAGON_7_AND_8.md) | CPU, Adreno, and DRAM inventory, ML2 execution support, and the hardware probe |
| [SmolLM2 on Adreno](ADRENO_SMOL.md) | Running the full SmolLM2 135M graph on the Adreno 810 and 732 GPUs |
| [Hexagon evidence bundle](HTP_BUNDLE.md) | The offline auditor for Hexagon runs, which needs no device |
| [Hexagon runner](../native/hexagon/README.md) | The Android runner for precompiled QNN graphs on the Hexagon processor |

## Project

| Document | Read it for |
|---|---|
| [README](../README.md) | Overview, speed summary, quick start and supported models |
| [Contributing](../CONTRIBUTING.md) | The checks to run, the rules for the engine, and how to report speed claims |
| [Native parts](../native/README.md) | What each folder under `native` contains and its state |
| [Third-party notices](../THIRD_PARTY_NOTICES.md) | Code and coefficients taken from other projects |
