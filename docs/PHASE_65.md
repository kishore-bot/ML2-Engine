# Phase 65 — Long context and memory

**Status** — The decoder and Android ARM64 diagnostic build. The [17 measurements](measurements/phase65/host.jsonl) come from an Intel i7-11800H under WSL. Some runs overlapped. The timings describe host work under contention. Android measurements, full-length sweeps of every variant and additional numerical comparisons under compression remain open. FP16 stays the reference. No optional path has been promoted.

## What the measurements show

The SmolLM2 135M FP16 sweep used synthetic token IDs, four threads and batch 32. Each process loaded one verified checkpoint and scored the last position. The peak includes model loading. Attention wall time is nested within prompt evaluation.

| Positions | Peak RSS KiB | KV allocated bytes | KV head-page visits | Activation copy bytes | Reused rows | Attention seconds |
|---:|---:|---:|---:|---:|---:|---:|
| 512 | 129,560 | 11,819,520 | 190,080 | 70,815,744 | 480 | 0.455 |
| 2,048 | 164,220 | 47,278,080 | 2,972,160 | 283,262,976 | 2,016 | 5.358 |
| 7,168 | 279,752 | 165,473,280 | 36,207,360 | 991,420,416 | 7,136 | 104.971 |

At 7,168 positions, attention consumed about 60% of the 174.95 seconds spent evaluating the prompt. The sweep shows why KV capacity and attention work need separate measurements. There were 14 times as many positions as the 512 run and about 190 times as many head-page visits.

At 512 positions the checker compared every final vocabulary score. Tiling alone changes arithmetic. Both compressed variants use tiled attention, so each comparison below changes one variable at a time.

| Model | Variant | KV bytes | Compared with | Max absolute logit difference |
|---|---|---:|---|---:|
| SmolLM2 135M | Tiled FP16 | 11,819,520 | Standard FP16 | 0.61705 |
| SmolLM2 135M | KV4 | 6,747,840 | Tiled FP16 | 0.67864 |
| SmolLM2 135M | KV2 | 9,262,080 | Tiled FP16 | 1.49075 |
| LFM2.5 1.2B | Tiled FP16 | 6,296,064 | Standard FP16 | 0.69453 |
| LFM2.5 1.2B | KV4 | 3,576,768 | Tiled FP16 | 1.14393 |
| LFM2.5 1.2B | KV2 | 4,924,416 | Tiled FP16 | 2.00433 |

The highest scoring token stayed the same in these cases. The score changes still require numerical review. KV2 kept a 256-token FP16 suffix, compared with 32 for KV4. On this short prompt KV2 used more memory.

**Exact prefix replay** preserved every score bit for Smol, LFM and Qwen3 1.7B at 512 positions. Each trial first evaluated 480 positions and a different 32-token ending, then rewound and scored the requested ending. LFM retained 163,840 bytes of convolution history plus a separate rollback copy. Prefix bookkeeping and rollback totaled 165,760 bytes for LFM and 1,920 for each other model. The prefix elapsed time includes copying the output scores. Preparation is recorded separately.

## Bounds and invalidation

The [decoder experiment](../crates/ml2-decoder/src/profiles/request/prefix.rs) holds an exclusive borrow of one verified model. Its tokenizer, digest, execution settings and precision cannot be swapped. The API requires fresh CPU FP16 state at position zero and a prefix of whole batches. Each call checks owner, template revision, sequence bounds and every prefix token. A failed identity check, replay error or memory-pressure rejection invalidates the prefix. Drop the object or call `trim()` when abandoning it. A new request is needed after invalidation. The connector and CLI keep independent request state.

FP16 KV rewinds in place and releases excess pages. Both LFM history rows are restored per convolution layer. Prefix admission checks the caller's extra allocation cap and sampled memory headroom. The probe caps rollback storage at 1 MiB and reserves 512 MiB for other work. Existing [runtime admission](../crates/ml2-runtime/src/planning.rs) can shrink batches under pressure, and the decoder can release resident weights for bounded tile reads.

The probe's explicit workspace limit covers projected request storage and prefix rollback. Model residency, allocator overhead and test-driver buffers remain separate. On Smol at 512 positions, 14 MiB reduced batch 32 to 8 and the scores still matched the unconstrained run. At 13 MiB even batch 1 failed admission. Neither case truncated the prompt or switched precision. A comparison with different admitted batches stops to avoid attributing batch effects to compression.

## Reproduce

Run from the repository root with Python 3.11 or later. Substitute each of the verified GGUF files. The default matrix runs all five variants at 512, 2,048 and 7,168 positions, one fresh process per combination. Smaller checks are shown here.

~~~sh
cargo build --release --locked -p ml2-decoder --example long_context
probe="${CARGO_TARGET_DIR:-target}/release/examples/long_context"
python3 -B scripts/long_context.py "$probe" "$ML2_SMOL" --variants fp16
python3 -B scripts/long_context.py "$probe" "$ML2_SMOL" --positions 512
python3 -B scripts/long_context.py "$probe" "$ML2_SMOL" --positions 512 --variants fp16 --workspace-mib 14
python3 -B scripts/long_context.py "$probe" "$ML2_LFM" --positions 512 --variants prefix
python3 -B scripts/long_context.py "$probe" "$ML2_QWEN" --positions 512 --variants prefix
cargo test --release --locked -p ml2-decoder --test prefix -- --ignored
python3 -B -m unittest discover -s scripts -p test_long_context.py
~~~

For Android, use the pinned Linux NDK and an authorized device. Set `PHONE_MODEL` to an absolute path on the device. The [driver](../scripts/long_context.py) uses the [Phase 63 watchdog](../scripts/sustain-watch.sh) for on-device runs. It rejects unsafe or missing telemetry and stops on an incomplete comparison.

~~~sh
export CARGO_TARGET_AARCH64_LINUX_ANDROID_LINKER="$ANDROID_NDK/toolchains/llvm/prebuilt/linux-x86_64/bin/aarch64-linux-android30-clang"
cargo build --release --locked -p ml2-decoder --example long_context --target aarch64-linux-android
adb -s "$SERIAL" push "${CARGO_TARGET_DIR:-target}/aarch64-linux-android/release/examples/long_context" /data/local/tmp/ml2-context
adb -s "$SERIAL" shell chmod 755 /data/local/tmp/ml2-context
python3 -B scripts/long_context.py --serial "$SERIAL" /data/local/tmp/ml2-context "$PHONE_MODEL" --positions 512
~~~

## Reading the counters

* The [probe](../crates/ml2-decoder/examples/long_context.rs) uses IDs `32 + ((37 * position) % 967)`, zero-based. These are capacity and drift probes. They do not establish natural generation speed.
* The CLI also exposes the counters under `prefill.context` and `decode.context` with profiling enabled. Each scan counts a logical visit per KV head and 16-position page, including partial tails. Shared queries count once per scanned block. Hardware cache misses are unmeasured. Worker time for tiled page expansion can overlap and includes clock overhead. Standard attention unpacks within the fused loop.
* Copy bytes count explicit embedding and normalization staging. Row counters track reuse of residual workspace slots. KV bytes cover allocated page directories, payloads and quantization axes. Convolution bytes cover both recurrent history rows. Process peak is Linux `VmHWM` in KiB.
* The JSONL records include the executable and checkpoint digests, output score digest, memory peaks, phase times and logit deltas. The archive adds a suite name to identify repeated controls. No logits, model weights or user text are stored.
