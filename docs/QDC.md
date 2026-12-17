# Qualcomm Device Cloud measurements

This script uses a provisioned Android ARM64 device through an existing authorized ADB connection. It does not reserve a session, request minutes, open a tunnel, upload files or install software. Use [Qualcomm Device Cloud](https://qdc.qualcomm.com/support/faq) to select a physical mobile device with an appropriate Snapdragon SoC. Establish the interactive ADB tunnel through the session controls. Confirm the exact serial with `adb devices -l`. Use only artifacts approved for use on the remote device.

Provide one preinstalled ML2 Android executable built with the default CPU settings and a compatible GGUF on that device. The host needs Python and ADB. Use literal absolute Android paths. No serial is written to the resulting JSON.

~~~sh
python3 -B scripts/qdc-bench.py --serial "$SERIAL" --ml2 "$REMOTE_ML2" --model "$REMOTE_GGUF" > short.json
python3 -B scripts/qdc-bench.py --serial "$SERIAL" --ml2 "$REMOTE_ML2" --model "$REMOTE_SMOL" --long > long.json
python3 -B scripts/qdc-bench.py --serial "$SERIAL" --ml2 "$REMOTE_ML2" --model "$REMOTE_SMOL" --sustain cpu > sustained.json
~~~

- For one fixed-length CPU diagnostic, build with `bash scripts/android-arm64.sh --ablation`, stage that executable separately and pass its path as `--ml2` with `--stress-cpu --threads 4`. This masks stop IDs for measurement only. It cannot be combined with `--sustain` or qualify natural generation.
- Use `--cpu-only --sustain cpu` for CPU repeatability and sustained decode without a GPU control. The first CPU request is excluded from timed totals and cross-backend parity remains unset. Add `--document FILE` for a local UTF-8 completion prefix of exactly 7,168 tokens. The supplied text will be sent to the selected device over ADB. Normal stopping remains active. An early stop fails this fixed workload.
- The short workload requests 12 generated tokens. Long mode sends 7,168 copies of the ASCII bytes for a space followed by `a` over stdin and requests 1,024 generated tokens. Only an actual count of 7,168 prompt tokens qualifies. Early EOS fails the run.
- Both CPU requests use the same binary, a default two-thread budget, split decode, multi-token prefill, batch 32 and profiling. The harness checks model digest, prompt length, output and logits repeatability. Accelerator calls fail the CPU check.
- `--sustain cpu` runs a long CPU control and repeats the workload. Budget session time for every load, prefill, control and decode. A passing run requires at least 1,800 seconds of cumulative target post-first-token decode and at least 4 tokens per second averaged within **each** request. This measures repeated requests with fresh processes and intervening prefill. It cannot prove an uninterrupted half hour of decoding, a minimum instantaneous rate or a speedup. Only an explicit sustained run can set `sustained_pass` true.
- The Android shell guards each inference with battery readings before, during and after execution. Missing readings, zero, or 42 degrees Celsius and above cause failure. This measures battery temperature, not SoC junction temperature. The guard remains device-side, traps HUP, INT, TERM and PIPE and kills the inference process on an invalid reading or deadline. Closing an ADB connection may not immediately signal the remote shell. Each short invocation has a five-minute deadline, each long invocation one hour. A cloud device with unavailable telemetry is unsuitable.
- Require zero exit status and inspect the resulting JSON. A different phone or lab cooling system cannot establish Nothing Phone (3a) Pro thermal behavior. Use [the existing Android reference harness](../scripts/android-bench.py) for separate comparisons against a provisioned optimized llama.cpp control.

Offline checks with `python3 -B scripts/test_qdc_bench.py` simulate ADB responses and exercise the local shell guard. The [phone measurements](SNAPDRAGON_NATIVE.md) used Windows ADB over USB. No cloud session was used.
