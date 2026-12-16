# Phase 63 — Sustained execution and thermal control

**Status** — The CPU harness and runtime instrumentation are implemented. The host tests exercised the guard with simulated sensors and the CLI emitted live progress on a short SmolLM2 request. No physical SM7635 session qualified here. The thermal service format, accessible frequency files, battery sensors, overhead, capacity and sustained throughput still require device validation.

Use the [Phase 63 harness](../scripts/sustain-arm.py) for this gate. The earlier battery-only experiments remain historical comparisons. No phone provisioning or installation occurs in this harness.

## Run on one authorized SM7635

Use a current ARM64 CLI with profiling support and a verified [Phase 57 checkpoint](measurements/arm57/run/meta.json). Select the fixed thread and batch settings from measurements on that device. The example widths below illustrate the command syntax. The capacity test requires a separate build with the ablation feature to mask stop tokens.

~~~bash
phone=(--serial "$SERIAL" --model "$PHONE_MODEL" --checkpoint qwen)
python3 scripts/sustain-arm.py run "${phone[@]}" --ml2 "$PHONE_ML2" \
  --mode sweep --policy adaptive --cpu 4:32 > sweep.json
python3 scripts/sustain-arm.py run "${phone[@]}" --ml2 "$PHONE_ABLATION_ML2" \
  --mode capacity --policy adaptive --cpu 4:32 > capacity.json
~~~

The sweep requests 32 natural tokens at 512, 2,048 and 7,168 input positions. The capacity probe requests 7,168 inputs plus 1,024 forced outputs. Neither mode can qualify endurance. Every mode uses an 8,192-position context and a fresh process per request. The harness verifies model and executable digests before generation.

Use a local UTF-8 completion prompt that tokenizes to exactly 7,168 positions including any automatic prefix. Omitting --document selects synthetic repeated text. Early end tokens fail qualification. Choose a separate natural workload before repeating an experiment. Never mask end tokens to obtain a passing endurance run.

~~~bash
python3 scripts/sustain-arm.py run "${phone[@]}" --ml2 "$PHONE_ML2" \
  --mode sustain --document "$PROMPT" --policy fixed --cpu 3:32 > fixed.json
# Return the phone to the same starting temperature and charge state.
python3 scripts/sustain-arm.py run "${phone[@]}" --ml2 "$PHONE_ML2" \
  --mode sustain --document "$PROMPT" --policy adaptive --cpu 4:32 > adaptive.json
python3 scripts/sustain-arm.py compare fixed.json adaptive.json > comparison.json
~~~

Each arm must generate 1,024 unforced tokens on every request, average at least four post-first tokens/s in each request, preserve the output and both score hashes, and accumulate at least 1,800 post-first seconds within 128 requests. Load, prefill and intervals between runs earn no decode time. First and last five-minute rates use cumulative decode time. These are repeated requests, with model loading and prefill between them. A passing report does not establish an instantaneous minimum rate, an uninterrupted decode, or a power improvement.

The comparison requires the same serial digest, binary, model, input and signature. Initial battery temperature in tenths of a degree, battery level, charge status and thermal status must match exactly. Account for the verification read when preparing the phone. Any mismatch or failed trial produces a nonzero exit. Keep the failed reports.

## Guards and telemetry

* The [on-device shell watchdog](../scripts/sustain-watch.sh) samples before launch, at one-second sleep intervals during work, and after exit. It also guards checksum verification. Battery temperature at or above 420 deci-°C, Android status 3 or higher, missing or stale required samples, disconnection and deadline all stop the run. Service queries have two-second timeouts. It rejects frozen battery updates. The watchdog kills its own direct child on abort. Sensor output remains separate from model output.
* The [Rust control loop](../crates/ml2-runtime/src/control.rs) refreshes observations at most once per second. Both policies retain all thermal and memory limits. ML2_QUALIFY=fixed stops when the governor must change the budget. ML2_QUALIFY=adaptive accepts reductions and requires consecutive observations to relax them. Both stop on missing runtime thermal or memory data. These opt-in settings leave ordinary runtime policy unchanged.
* In the JSON report, samples use device uptime. They include temperature, charge status, battery level, thermal status, running RSS and readable CPU frequencies in kHz. Voltage and charge-counter values are optional. These are whole-device readings. Power supply and background activity can distort any estimate of energy attributable to inference.
* ML2_PROGRESS=1 emits one step at admission and before each prefill batch or decode step. Each steps row holds request nanoseconds, prompt offset, generated count, selected threads including caller, governor batch ceiling, active restriction, Android status, thermal forecast and available memory in bytes. The optional forecast uses -1 when unavailable. The profile records actual prefill batches, peak RSS, TTFT, process storage reads where available and final thread count. Token times use the next step boundary and final elapsed time for the last token. The final per-second bucket may be partial.
* The events list records each governor width or batch throttle and recovery with its cause, plus early stops and aborts. Hardware clock changes are sampled independently. A clock change alone cannot establish its cause. Host reports are written at session exit. Interrupted ADB, invalid telemetry or missing profile data fail closed. No automatic retries occur.

Run the [offline tests](../scripts/test_sustain_arm.py) with Python 3.11 or newer. The Linux watchdog test executes the real shell loop against a local process with synthetic sensor output.

~~~bash
python3 -B scripts/test_sustain_arm.py
cargo test --locked -p ml2-policy
~~~
