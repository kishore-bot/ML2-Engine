# Phase 61 — ARM kernels and worker scheduling

**Status** — The CPU release builds for Android ARM64. The scheduling controls passed host tests and the ARM kernels ran under QEMU. The [SM7635 comparison](SM7635_CROSSOVER.md) exercises four threads with fast-cluster placement. A sweep of widths and placements remains open. The default remains dynamic, with the session's existing CPU policy. No device-specific winner has been selected. The [Phase 60 score differences](PHASE_60.md) remain open.

## Reproduce a fixed baseline on SM7635

The [scheduler harness](../scripts/schedule-arm.py) uses the [Phase 57 checkpoints and prompts](measurements/arm57/run/meta.json). All trials start a new process and require verified resident weights. The control uses four threads or the largest supported width that fits a smaller allowed CPU set. The OS places the caller and the workers. The batch is 32 and the context is 1024. The CPU kernels use automatic instruction detection, fixed cache sizing policy, split decode and multi-token projections. Experimental switches, tuning and spin are off in the control.

Preview the launch count without adb. With all eight CPUs allowed, the full matrix contains 23 configurations each for Qwen and LFM and 25 for Smol. Two rounds across three prompts require 138, 138 and 150 fresh processes respectively.

~~~sh
python3 scripts/schedule-arm.py --checkpoint qwen --matrix all --dry-run --allowed 0-7
~~~

Run a small baseline first on an authorized phone with the current ARM64 CLI and GGUF already installed. Use the adb serial and absolute paths on the phone. Repeat with `--checkpoint lfm` and `--checkpoint smol` and their matching files.

~~~sh
python3 scripts/schedule-arm.py --checkpoint qwen --matrix baseline --runs 2 \
  --serial "$SERIAL" --model "$PHONE_MODEL" --ml2 "$PHONE_ML2" > qwen-control.json
python3 scripts/schedule-arm.py --checkpoint qwen --matrix threads --cases short memo --runs 2 \
  --serial "$SERIAL" --model "$PHONE_MODEL" --ml2 "$PHONE_ML2" > qwen-widths.json
~~~

Use `--matrix placement` for affinity and partitioning, `kernels` for instruction and kernel controls or `all` for the full set. The thread matrix varies one phase at a time using eligible widths 1, 2, 3, 4, 6 and 8. Add a repeatable `--pair 4:2` to retest a chosen prefill/decode combination against the baseline. This example is an experiment, without a speed recommendation.

Check the exit code, `parity_pass`, exclusions and individual trials. The harness verifies the model digest, binary digest format, allowed CPUs, token counts, admission and budget transitions. It rejects a changed CPU set, missing telemetry, unexpected rebuilds or a reduced budget. It compares prompt IDs, generated IDs, output bytes by SHA-256 and both phase score hashes to the first control. Only matching configurations without recorded fallback receive timing summaries. Repeat order reverses between rounds. The existing on-device battery guard and timeout still apply. Rerun final candidates without profiling and under sustained load before selecting a policy.

## Runtime controls and measurements

| Control | Behavior |
|---|---|
| `ML2_PREFILL_THREADS`, `ML2_DECODE_THREADS` | Each includes the caller and defaults to the CLI thread count. Both must fit that count. Rust callers use `Session::set_phase_threads`. The governor can reduce either width. |
| `ML2_PLACEMENT=os\|fast\|pinned` | Explicit OS scheduling, eligible fast cluster or one eligible fast CPU per worker. The caller remains unpinned. Unknown topology or insufficient cores for individual pins fall back to OS placement. Partial pinning is reported. |
| `ML2_SCHEDULE=dynamic\|static` | Dynamic claims or fixed contiguous partitions of independent math chunks. Callbacks that may depend on each other keep dynamic claims. |
| `ML2_ARM_ISA=auto\|neon\|dotprod\|i8mm` | A ceiling on explicit ARM dispatch. Hardware detection is always required. Start a new process for each setting. |

The [pool](../crates/ml2-decoder/src/profiles/pool.rs) parks surplus workers and reuses their slots. A width increase beyond capacity or a change of pin policy can still create a new pool. Static participants must acquire their partition before the caller withdraws the job. Active peers finish before any output is reused. Android performance hints receive only active worker IDs.

* `open.pool_creation_ms` measures thread creation, placement and initialization within `pool_setup_ms`. Per-phase `workers.capacity` includes the caller. `width_changes` and `transition_ms` cover changing the active set. `rebuilds` and `rebuild_ms` count replacements during the request.
* `wakeups` counts returns from the job condition variable, which can include spurious wakeups. `entries` counts peer job entries. `entry_wait_max_ms` includes the time from job preparation to peer entry. The spread between maximum and minimum cumulative peer work includes idle active slots. The times are elapsed wall times and overlap. Join time includes useful work.
* `arm_isa` reports the requested ceiling, effective features and fallback. In each phase, `kernels` distinguishes head and projection work by format, path, rows, tokens and row stride. Use `head_ms` for the tied output projection. A requested switch alone cannot establish dispatch.

## Validation evidence

On the host, the 12-token board completion matched across dynamic 4/4, dynamic 1/4, dynamic 4/1 and static 4/4 on all three models. All eleven single-phase width configurations on Smol also matched token IDs and phase hashes. In one WSL run, 200 changes between two and four threads took 42,586 µs with pool recreation and 643 µs for active-set updates. This microbenchmark excludes subsequent kernel work and wake latency. It cannot predict phone latency.

QEMU 11.1.4 ran all 40 ARM tensor tests at each of the NEON, DOTPROD and I8MM ceilings. The [model checker](../scripts/check-arm-kernels.py) uses the board prompt and three output tokens. It compares hashes within each model and verifies dispatch. Smol also exercised the Cortex-A53 fallback from I8MM to NEON. The combined experiment uses static 4/2, Q4_K and Q6_K SMMLA, paired decode and Smol Q5_0 pairing. Smol's head uses Q8_0. Qwen and LFM use Q6_K.

| Model | Prefill hash | Decode hash |
|---|---|---|
| SmolLM2 135M | `b2c6be671df24b6d` | `33b46bd1c893cdfa` |
| LFM2.5 1.2B | `64c14d1b26da12a6` | `cc888918e753518f` |
| Qwen3 1.7B | `7b99e360a206c7ae` | `e3a1cef738fb4605` |

With a configured AArch64 Linux musl Rust target, linker and QEMU user-mode runner, use the following checks. The emulator runs a static Linux CLI. The Android binary is built separately with the NDK.

~~~sh
cargo test --release --locked -p ml2-decoder --lib compare_pool_recreation -- --ignored --nocapture
export CARGO_TARGET_AARCH64_UNKNOWN_LINUX_MUSL_RUNNER=qemu-aarch64
for isa in neon dotprod i8mm; do
  QEMU_CPU=max ML2_ARM_ISA=$isa ML2_ARM_TILES=1 ML2_ARM_Q5PAIR=1 ML2_ARM_Q6X4=1 \
    cargo test --release --locked --target aarch64-unknown-linux-musl -p ml2-tensor --lib
done
cargo build --release --locked --target aarch64-unknown-linux-musl -p ml2
for model in smol lfm qwen; do
  case "$model" in
    smol) file="$ML2_SMOL" ;;
    lfm) file="$ML2_LFM" ;;
    qwen) file="$ML2_QWEN" ;;
  esac
  python3 scripts/check-arm-kernels.py --checkpoint "$model" --model "$file" \
    --ml2 target/aarch64-unknown-linux-musl/release/ml2
done
~~~
