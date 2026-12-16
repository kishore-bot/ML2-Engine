"""Benchmark an already authorized Android QDC session. No provisioning or uploads."""
import argparse
import hashlib
import json
import math
from pathlib import Path
import re
import runpy
import shlex
import subprocess
import sys

common = runpy.run_path(str(Path(__file__).with_name("android-bench.py")))
# Keep stdin for the background process even in a non-interactive Android shell.
# Deadline uses monotonic uptime on the phone. Host loss cannot remove this guard.
GUARD = r"""
now() {
    read stamp rest < /proc/uptime || return 1
    stamp=${stamp%%.*}
    case "$stamp" in ''|*[!0-9]*) return 1;; esac
}
sample() {
    raw=$(timeout 3 dumpsys battery) || return 1
    t=$(printf '%s\n' "$raw" | awk '/^[[:space:]]*temperature:/ {print $2}')
    case "$t" in ''|*[!0-9]*) return 1;; esac
    echo "battery_deci_c=$t" >&2 || return 1
    [ "$t" -gt 0 ] && [ "$t" -lt 420 ]
}
stop() {
    trap - HUP INT TERM PIPE
    kill -KILL "$pid" 2>/dev/null
    wait "$pid" 2>/dev/null
    exit "$1"
}
sample || exit 42
now || exit 124
end=$((stamp+$1))
shift
exec 3<&0
"$@" <&3 3<&- &
pid=$!
trap 'stop 125' HUP INT TERM PIPE
exec 3<&-
while kill -0 "$pid" 2>/dev/null; do
    sleep 1
    sample || stop 42
    now && [ "$stamp" -lt "$end" ] || stop 124
done
wait "$pid"
rc=$?
trap - HUP INT TERM PIPE
sample || exit 42
exit "$rc"
"""


def request(args, backend):
    prompt = args.document if args.document is not None else (b" a"*7168 if args.long else b"The board voted to")
    command = ["env", "ML2_BACKEND=" + backend, "ML2_PROFILE=1", "ML2_TUNE=0",
               "ML2_STREAM=0", "ML2_REPACK_MIB=0", "ML2_WARMUPS=0", "ML2_BATCH=32",
               "ML2_SPLIT_DECODE=1", "ML2_MULTI_TOKEN=1", "ML2_ADRENO_MIB=128",
               args.ml2, args.model, "stress" if args.stress_cpu else "complete", "@stdin", str(args.tokens),
               str(args.threads), str(args.context)]
    limit = 3600 if args.long else 300
    shell = shlex.join(["sh", "-c", GUARD, "guard", str(limit), *command])
    job = subprocess.run([args.adb, "-s", args.serial, "shell", "-T", shell],
                         input=prompt, capture_output=True, timeout=limit+30)
    if job.returncode:
        reason = {42: "battery limit or sensor failure", 124: "deadline or clock failure",
                  125: "session disconnected"}.get(job.returncode, "ADB or inference failed")
        raise ValueError(f"{backend} failed ({job.returncode}): {reason}")
    row = common["parse"]("ml2", job.stdout, job.stderr, args)
    if args.long and row["prompt_tokens"] != 7168:
        raise ValueError("expected exactly 7168 prompt tokens")
    log = job.stderr.decode("utf8", "replace").replace("\r\n","\n")
    if args.stress_cpu != ("benchmark_only=fixed_length_stop_ids_masked" in log.splitlines()):
        raise ValueError("wrong generation mode for the requested benchmark")
    if len(re.findall(r"^battery_deci_c=\d+$", log, re.M)) < 2:
        raise ValueError("incomplete battery observations")
    if any(not math.isfinite(row[k]) for k in ("ttft_ms", "elapsed_ms", "post_first_tokens_s")):
        raise ValueError("invalid timings")
    calls = [int(i) for i in re.findall(r"\baccelerator_calls: (\d+)", log)]
    failures = re.findall(r"\baccelerator_failures: (\d+)", log)
    if len(calls) != 2 or failures != ["0", "0"]:
        raise ValueError("missing accelerator counters or execution failure")
    if backend == "adreno":
        if calls[1] == 0 or "adreno_attached_after_request=true" not in log.splitlines():
            raise ValueError("Adreno decode missing or detached")
    elif any(calls):
        raise ValueError("CPU control used an accelerator")
    row.update(engine=backend, decode_calls=calls[1], prompt_sha256=hashlib.sha256(prompt).hexdigest())
    return row


def run(args):
    state = subprocess.run([args.adb, "-s", args.serial, "get-state"],
                           timeout=15, capture_output=True, check=True)
    if state.stdout.strip() != b"device":
        raise ValueError("serial is not connected and authorized")
    metadata = common["hardware"](args)
    if "abi=arm64-v8a" not in metadata:
        raise ValueError("expected an Android ARM64 device")
    rows = []
    result = dict(device=metadata, workload="7168+1024" if args.long else "short",
                  requested_sustain=args.sustain, trials=rows, parity=False, sustained_pass=False)
    result["input_kind"] = "user_document" if args.document is not None else "synthetic"
    if args.stress_cpu:
        row = request(args, "cpu")
        rows.append(row)
        result.update(workload="7168+1024 fixed length, stop IDs masked", parity=None,
                      single_request_pass=row["post_first_tokens_s"] >= 4.0)
        return result
    # Start with the opposite backend to leave the requested sustained run uninterrupted by controls.
    order = ["adreno", "cpu"] if args.sustain == "cpu" else ["cpu", "adreno"]
    if args.cpu_only:
        order = ["cpu","cpu"]
        result.update(parity=None, repeatable=False)
    baseline = None
    active_ms = 0
    for i in range(128):
        backend = order[i] if i < 2 else args.sustain
        row = request(args, backend)
        rows.append(row)
        signature = (row["profile"]["model_sha256"], row["prompt_tokens"],
                     row["sha256"], row["profile"]["logits_hash"])
        if i == 0:
            baseline = signature
            continue
        if signature != baseline:
            raise ValueError("model, length, output or logits parity failed")
        if args.cpu_only:
            result["repeatable"] = True
        else:
            result["parity"] = True
        if not args.sustain:
            return result
        active_ms += row["elapsed_ms"] - row["ttft_ms"]
        result["decode_seconds"] = active_ms / 1000
        if row["post_first_tokens_s"] < 4.0:
            result["reason"] = "decode below 4 tokens/s"
            return result
        if active_ms >= 1_800_000:
            result["sustained_pass"] = True
            return result
    result["reason"] = "request safety limit"
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for flag in ("serial", "model", "ml2"):
        parser.add_argument("--"+flag, required=True)
    parser.add_argument("--adb", default="adb")
    parser.add_argument("--threads", type=int, choices=range(1, 9), default=2)
    parser.add_argument("--long", action="store_true", help="synthetic SmolLM2 7168+1024")
    parser.add_argument("--stress-cpu", action="store_true", help="single fixed-length CPU stress run with an ablation executable, no quality claim")
    parser.add_argument("--sustain", choices=("cpu", "adreno"), help="repeat long workload for 30 decode minutes")
    parser.set_defaults(profile=True, cutoff=42, isolate=None, ablate_arm=False)
    parser.add_argument("--cpu-only", action="store_true",
                        help="independent CPU sustain trial with a separate CPU repeatability control")
    parser.add_argument("--document", type=Path, help="UTF-8 completion prefix of exactly 7168 model tokens")
    args = parser.parse_args()
    if args.cpu_only and args.sustain != "cpu":
        parser.error("--cpu-only requires --sustain cpu")
    if args.document is not None:
        if args.stress_cpu:
            parser.error("document runs use normal stop IDs")
        try:
            with args.document.open("rb") as f:
                args.document = f.read(1048577)
            if not 1 <= len(args.document) <= 1048576 or b"\0" in args.document:
                parser.error("document must be 1..1048576 bytes without NUL")
            args.document.decode("utf8")
        except (OSError, UnicodeError) as exc:
            parser.error(str(exc))
        args.long = True
    if not args.serial.strip() or not all(p.startswith("/") for p in (args.model, args.ml2)):
        parser.error("supply one authorized serial and absolute Android paths")
    if args.stress_cpu and args.sustain:
        parser.error("a fixed-length stress trial cannot establish sustained performance")
    args.long = args.long or bool(args.sustain) or args.stress_cpu
    args.tokens, args.context = (1024, 8192) if args.long else (12, 256)
    try:
        report = run(args)
    except (ValueError, OSError, subprocess.SubprocessError) as e:
        print(json.dumps(dict(qualified=False, error=str(e) if isinstance(e, ValueError)
                              else type(e).__name__)))
        return 1
    print(json.dumps(report, indent=2))
    if args.stress_cpu:
        return int(not report["single_request_pass"])
    return int(bool(args.sustain and not report["sustained_pass"]))


if __name__ == "__main__":
    sys.exit(main())

