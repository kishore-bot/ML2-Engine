# Native parts

| Folder | Contents | State |
|---|---|---|
| [android](android) | Kotlin connector and its JNI library. See the [guide](../docs/ANDROID_CONNECTOR.md) | In use |
| [abi](abi) | C programs that check the [C interface](../docs/C_API.md) and the GPU driver layout | Checks |
| [hexagon](hexagon/README.md) | Runner for precompiled QNN graphs on the Hexagon processor | Experiment |

The engine itself is Rust and runs on the CPU. See the [architecture](../docs/ARCHITECTURE.md).

`bash scripts/verify-arm-phone.sh` builds the Android programs, including the [Adreno experiment](../docs/ADRENO_RUNTIME.md), and runs the ARM tests in an emulator. It never uses a phone.
