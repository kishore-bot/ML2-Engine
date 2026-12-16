"""Offline-controlled ARM CPU sweeps and guarded 8K trials on one authorized Android phone.

Use preinstalled Android binaries and a verified GGUF. No installation or remote
files. CPU controls are THREADS:BATCH, e.g. --ml2-cpu 2:32 4:64. The reference
is the ml-engine llama.cpp wrapper with visible_sha256 reporting.
"""
import argparse
import hashlib
import json
import math
from pathlib import Path
import re
import runpy
import shlex
import statistics
import subprocess
import sys

qdc = runpy.run_path(str(Path(__file__).with_name("qdc-bench.py")))
bench = qdc["common"]
LENGTHS = (32, 128, 189, 512, 2048, 7168)
# Count the model's automatic prefix when constructing the synthetic input.
# Both engines must still report the exact length after tokenization.
BOS = {
    "2e8040ceae7815abe0dcb3540b9995eaa1fa0d2ca9e797d0a635ae4433c68c2d": 0,
    "b1b3de114215d9507409a662a501a631095a479a419584e8a2ded6304b19b4f5": 1,
}


def cpu(text):
    if not re.fullmatch(r"[1-8]:[1-9]\d{0,2}", text) or int(text.split(":")[1]) > 128:
        raise argparse.ArgumentTypeError("use THREADS:BATCH with 1..8 threads and batch 1..128")
    return tuple(map(int, text.split(":")))


def options(argv):
    p = argparse.ArgumentParser(description=__doc__)
    for flag in ("serial", "model", "ml2"):
        p.add_argument("--" + flag, required=True)
    p.add_argument("--adb", default="adb")
    p.add_argument("--reference")
    p.add_argument("--mode", choices=("sweep", "stress", "sustain"), default="sweep",
                   help="stress masks stop tokens once, sustain requires normal generation")
    p.add_argument("--ml2-cpu", nargs="+", type=cpu, default=[(2, 32)])
    p.add_argument("--reference-cpu", nargs="+", type=cpu, default=[(2, 32)])
    p.add_argument("--lengths", nargs="+", type=int, choices=LENGTHS)
    p.add_argument("--runs", type=int)
    p.add_argument("--tokens", type=int)
    p.add_argument("--claim-batch", type=int, choices=(1, 2, 4), default=1)
    p.add_argument("--arm-tiles", action="store_true")
    p.add_argument("--q5x4", action="store_true", help="request four-token Q5_0 kernels")
    p.add_argument("--q6x4", action="store_true", help="request four-token Q6_K kernels")
    p.add_argument("--query-tile", type=int, choices=(1, 2, 4, 8), default=4,
                   help="maximum queries per attention tile")
    p.add_argument("--document", type=Path, help="local UTF-8 input, sustain only (exactly 7168 tokens)")
    a = p.parse_args(argv)
    if not a.serial.strip() or any(not path.startswith("/") for path in (a.ml2, a.model)):
        p.error("specify one authorized serial and absolute Android paths")
    if a.document and a.mode != "sustain":
        p.error("documents require natural --mode sustain")
    if a.mode == "sweep":
        if not a.reference or not a.reference.startswith("/"):
            p.error("sweep requires --reference /absolute/android/path")
        a.tokens = 4 if a.tokens is None else a.tokens
        a.runs = 2 if a.runs is None else a.runs
        a.lengths = a.lengths or LENGTHS
        if not 2 <= a.runs <= 16 or not 2 <= a.tokens <= 1024:
            p.error("sweep requires 2..16 rounds and 2..1024 generated tokens")
    else:
        if len(a.ml2_cpu) != 1 or any(v is not None for v in (a.tokens, a.lengths, a.runs)):
            p.error("8K modes use one ML2 CPU configuration and fixed lengths")
        a.tokens, a.lengths = 1024, [7168]
    for values in (a.ml2_cpu, a.reference_cpu, a.lengths):
        if len(values) != len(set(values)):
            p.error("duplicate configuration or length")
    return a


def guarded(a, command, seconds, stdin=None):
    # The watchdog lives on the phone and survives a host timeout. Pass long
    # reference prompts as a shell script over stdin to avoid ADB argv limits.
    args = ["sh", "-c", qdc["GUARD"], "guard", str(seconds), *map(str, command)]
    script = shlex.join(args)
    if stdin is None:
        stdin = ("exec " + script + " </dev/null\n").encode()
        script = "sh -s"
    proc = subprocess.run([a.adb, "-s", a.serial, "shell", "-T", script],
                          capture_output=True, input=stdin, timeout=seconds + 30)
    if proc.returncode:
        raise ValueError({42: "battery cutoff or telemetry failure", 124: "device deadline",
                          125: "disconnected"}.get(proc.returncode, "ADB or executable failed"))
    log = proc.stderr.decode("utf8", "replace").replace("\r\n", "\n")
    temps = [int(v) for v in re.findall(r"^battery_deci_c=(\d+)$", log, re.M)]
    if len(temps) < 2 or min(temps) <= 0 or max(temps) >= 420:
        raise ValueError("unsafe or missing battery telemetry")
    return proc.stdout, log


def trial(a, engine, config, n, prompt, model_hash):
    threads, batch = config
    settings = argparse.Namespace(threads=threads, batch=batch, context=8192, tokens=a.tokens,
                                  cutoff=42, profile=True, isolate=None, ablate_arm=False)
    stress = a.mode == "stress"
    if engine == "ml2":
        cmd = ["env", "ML2_BACKEND=cpu", "ML2_PROFILE=1", "ML2_WARMUPS=0",
               "ML2_STREAM=0", "ML2_TUNE=0", "ML2_REPACK_MIB=0", "ML2_RESIDENT_MIB=0",
               "ML2_SPLIT_DECODE=1", "ML2_MULTI_TOKEN=1", "ML2_GRAPH_SPIN=0", "ML2_SPIN=0",
               f"ML2_BATCH={batch}", f"ML2_CLAIM_BATCH={a.claim_batch}",
               f"ML2_ARM_Q5X4={int(a.q5x4)}", f"ML2_ARM_Q6X4={int(a.q6x4)}",
               f"ML2_QUERY_TILE={a.query_tile}", "ML2_ARM_REFERENCE=0",
               f"ML2_ARM_TILES={int(a.arm_tiles)}", a.ml2, a.model,
               "stress" if stress else "complete", "@stdin", a.tokens, threads, 8192]
    else:
        cmd = [a.reference, "run", a.model, prompt.decode(), "--fixed", "--runs", 1,
               "--top-k", 1, "--tokens", a.tokens, "--threads", threads,
               "--batch", batch, "--context", 8192]
    out, log = guarded(a, cmd, 3600 if n >= 2048 else 600, prompt if engine == "ml2" else None)
    row = bench["parse"](engine, out, log.encode(), settings)
    if row["prompt_tokens"] != n:
        raise ValueError(f"{engine} prompt length mismatch, expected {n}")
    if any(not math.isfinite(row[k]) or row[k] < 0 for k in
           ("load_ms", "ttft_ms", "elapsed_ms", "post_first_tokens_s")):
        raise ValueError("invalid timings")
    if engine == "ml2":
        if row["profile"]["model_sha256"] != model_hash:
            raise ValueError("model digest changed")
        if stress != ("benchmark_only=fixed_length_stop_ids_masked" in log.splitlines()):
            raise ValueError("incorrect stop-token policy")
        if not re.search(r"\bweight_bytes_read: 0,", log):
            raise ValueError("unexpected weight streaming")
        for field in ("accelerator_calls", "accelerator_failures"):
            if re.findall(rf"\b{field}: (\d+)", log) != ["0", "0"]:
                raise ValueError("expected verified CPU execution")
        admission = re.findall(r"^admitted_batch=(\d+) governor_batch=(\d+) ", log, re.M)
        if len(admission) != 1 or int(admission[0][0]) != min(batch, n):
            raise ValueError("missing or reduced effective prefill batch")
        row["effective_batch"] = min(batch, n)
        arm = int(a.arm_tiles)
        row["arm"] = bench["arm_config"](log, (arm, arm, arm))
    row.update(threads=threads, batch=batch, prompt_sha256=hashlib.sha256(prompt).hexdigest())
    return row


def sweep(a, result):
    cases = [(engine, config) for engine, configs in
             (("ml2", a.ml2_cpu), ("reference", a.reference_cpu)) for config in configs]
    model_hash = result["model_sha256"]
    summaries = result["summaries"] = []
    for n in a.lengths:
        prompt = b" a" * (n - BOS[model_hash])
        by_case = {case: [] for case in cases}
        for run in range(a.runs):
            # Reverse every other round so each pair gets both orderings.
            for engine, config in (cases if run % 2 == 0 else reversed(cases)):
                row = trial(a, engine, config, n, prompt, model_hash)
                row["round"] = run + 1
                result["trials"].append(row)
                by_case[engine, config].append(row)
        parity = len({r["sha256"] for rows in by_case.values() for r in rows}) == 1
        for (engine, (threads, batch)), rows in by_case.items():
            stable = len({json.dumps(r["profile"].get("logits_hash"), sort_keys=True)
                          for r in rows}) == 1
            valid = parity and stable
            metrics = {k: statistics.median(r[k] for r in rows) for k in
                       ("load_ms", "ttft_ms", "elapsed_ms", "post_first_tokens_s")}
            summaries.append(dict(prompt_tokens=n, engine=engine, threads=threads, batch=batch,
                                  output_parity=parity, repeatable_logits=stable if engine == "ml2" else None,
                                  medians=metrics if valid else None))
    result["sweep_pass"] = all(r["medians"] is not None for r in summaries)
    return result["sweep_pass"]


def long_run(a, result):
    model_hash = result["model_sha256"]
    prompt = b" a" * (7168 - BOS[model_hash])
    if a.document:
        with a.document.open("rb") as f:
            prompt = f.read(1048577)
        if not 1 <= len(prompt) <= 1048576 or b"\0" in prompt:
            raise ValueError("document must be 1..1048576 bytes without NUL")
        prompt.decode("utf8")
    result.update(input_kind="document" if a.document else "synthetic",
                  forced_length=a.mode == "stress", decode_seconds=0)
    signature = None
    for _ in range(128):
        row = trial(a, "ml2", a.ml2_cpu[0], 7168, prompt, model_hash)
        result["trials"].append(row)
        current = row["sha256"], row["profile"]["logits_hash"]
        if signature is not None and signature != current:
            raise ValueError("output or score hash changed across repeats")
        signature = current
        result["decode_seconds"] += (row["elapsed_ms"] - row["ttft_ms"]) / 1000
        if row["post_first_tokens_s"] < 4:
            raise ValueError("decode below 4 tokens/s")
        if a.mode == "stress":
            result["stress_pass"] = True
            return True
        if result["decode_seconds"] >= 1800:
            result["sustained_pass"] = True
            return True
    raise ValueError("request safety limit")


def run(a, result):
    state = subprocess.run([a.adb, "-s", a.serial, "get-state"], timeout=15,
                           check=True, capture_output=True)
    if state.stdout.strip() != b"device":
        raise ValueError("device not authorized")
    device = bench["hardware"](a)
    if "abi=arm64-v8a" not in device or "soc=SM7635" not in device:
        raise ValueError("expected Snapdragon SM7635 Android ARM64")
    digest, _ = guarded(a, ["sha256sum", a.model], 300)
    model_hash = digest.decode().split(maxsplit=1)[0] if digest.strip() else ""
    if model_hash not in BOS:
        raise ValueError("unknown checkpoint")
    result.update(device=device, model_sha256=model_hash)
    return sweep(a, result) if a.mode == "sweep" else long_run(a, result)


def main(argv=None):
    a = options(argv)
    # Requested switches do not prove a particular kernel ran for a given shape.
    result = dict(mode=a.mode, sustained_pass=False, trials=[], context=8192, tokens=a.tokens,
                  claim_batch=a.claim_batch, arm_tiles=a.arm_tiles, q5x4=a.q5x4,
                  q6x4=a.q6x4, query_tile=a.query_tile)
    try:
        ok = run(a, result)
    except (ValueError, TypeError, KeyError, OSError, subprocess.SubprocessError) as exc:
        ok = False
        result["error"] = str(exc) if type(exc) is ValueError else type(exc).__name__
    print(json.dumps(result, indent=2, allow_nan=False))
    return int(not ok)


if __name__ == "__main__":
    sys.exit(main())
