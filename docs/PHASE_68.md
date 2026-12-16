# Phase 68 — Backend selection

**Decision on 2026-12-17** — The only qualified automatic route is CPU. [Custom Adreno](PHASE_66.md) has an offline shader and no verified dispatch. The older OpenCL experiment remains explicit. [Hexagon](PHASE_67.md) is excluded. The Rust session and model connector retain their CPU defaults.

| CLI setting | Behavior |
|---|---|
| `ML2_BACKEND=cpu` or unset | Run the fixed CPU policy. No route cache or accelerator setup. |
| `ML2_BACKEND=auto` | Use a matching CPU profile when configured. Otherwise use the existing CPU settings. No native graph reads, child processes, driver attachment or prompt calibration. |
| `ML2_BACKEND=htp` or `hexagon` | Explicit standalone QNN experiment. Check context digests, buffer the result and require a successful child exit. |
| `ML2_BACKEND=adreno` | Explicit legacy experiment requiring an Adreno build. Publish after checking attachment, requested dispatch and failure counters. |

Set `ML2_DISABLE_HTP=1` or `ML2_DISABLE_ADRENO=1` independently. Explicit requests for a disabled backend fail before loading a model. Automatic selection reports exclusions and the CPU choice on stderr. The experimental switches do not change the offline shader encoder.

## Prepare and reuse a CPU profile

Use the same CLI executable and a private cache directory. The first invocation is an offline benchmark. It writes no completion to stdout. The second generates one answer. Without `ML2_ROUTE_CACHE`, auto skips the filesystem cache entirely.

~~~sh
export ML2_BACKEND=auto ML2_ROUTE_CACHE="$HOME/.cache/ml2/routes"
ML2_CALIBRATE=1 ./ml2 "$MODEL" complete "The board voted to" 8 2 256
./ml2 "$MODEL" complete "The board voted to" 8 2 256
~~~

The [calibrator](../crates/ml2-runtime/src/tuning.rs) needs 2–32 requested outputs and at least two generated tokens. It warms the baseline and rotates three runs each of the four split-decode and multi-token combinations. Token IDs, stop behavior and both phase score hashes must match. It rejects changed worker budgets and incompatible admission. The fixed CPU option `ML2_TUNE=1` remains separate and cannot be combined with auto.

The [cache](../apps/cli/src/routing/cache.rs) ranks measured median request wall time plus model setup. It retains the baseline unless a contender is more than 3% faster. CPU synchronization is included in measured wall time. Separate transfer and wait charges are zero for these CPU trials. A future accelerator would need independent approval for the exact graph or kernel, driver and firmware, with setup, transfers and synchronization measured on the critical path. No timing file can enable an accelerator.

The key includes the verified model digest, CPU and system build identity, OS kernel, process affinity, runtime version and executable size and modification time, KV precision, memory and retention class, mode, exact formatted length, output limit, context, threads, batch and execution settings. The key is a digest. Records store timings and CPU switches without prompt contents or token IDs. Runtime metadata is for invalidation, not executable authentication.

A cache miss, future timestamp, age over seven days, wrong key, malformed data or a record over 4 KiB leaves the normal CPU settings in place. Recalibration replaces a record by rename. Explicit kernel overrides, differing phase thread caps, reduced budgets and missing required Android telemetry bypass the profile. The live governor still applies during generation. A stop decision interrupts the request.

## Output and checks

The CLI selects CPU before output when automatic qualification fails. It never replays a partially delivered request. A streaming failure returns an error and reports interruption. Explicit experiments withhold generated text if execution or validation fails. No cross-backend KV migration is implemented.

~~~sh
cargo build --locked --release -p ml2
python3 -B scripts/native-smoke.py "${CARGO_TARGET_DIR:-target}/release/ml2" "$ML2_SMOL" "$ML2_LFM"
~~~

The host smoke test checks SmolLM2 and LFM CPU results, profile creation and reuse, a changed batch, corrupt and oversized profiles, both disable switches, graph exclusion, wrong digests and partial child output followed by failure. A test-only process exercises the HTP protocol. These checks establish no device performance result.
