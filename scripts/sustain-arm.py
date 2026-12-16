"""Phase 63. Guarded CPU endurance, capacity and shape trials on an authorized SM7635."""
import argparse
from bisect import bisect_right
from hashlib import sha256
import json
import math
from pathlib import Path
import re
import runpy
import shlex
import subprocess
import sys

HERE = Path(__file__).resolve().parent
WATCH = (HERE / "sustain-watch.sh").read_text(encoding="utf8")
ARM = runpy.run_path(str(HERE / "schedule-arm.py"))
SECONDS = 1800


def device_samples(stdout, trial):
    rows = trial["samples"] = []
    for line in stdout.decode().splitlines():
        if line.startswith("abort "):
            raise ValueError(line[6:])
        kind, tick, temp, power, level, mv, uah, status, rss, *clocks = line.split()
        if kind != "sample":
            raise ValueError("unexpected device telemetry")
        rows.append(dict(uptime_s=float(tick), battery_deci_c=int(temp), power_status=int(power),
                         level=int(level), thermal=int(status), rss_kib=None if rss == "-" else int(rss),
                         charge_uah=None if uah == "-" else int(uah), mv=None if mv == "-" else int(mv),
                         frequency_khz={k: int(v) for k, v in (s.split(":") for s in clocks)}))
    validate_samples(rows)


def validate_samples(rows):
    if len(rows) < 2:
        raise ValueError("missing device telemetry")
    previous = rows[0]["uptime_s"]
    for sample in rows:
        t = sample["uptime_s"]
        if (not math.isfinite(t) or t < 0 or not 0 <= t - previous <= 6
                or not 0 < sample["battery_deci_c"] < 420 or sample["thermal"] not in range(3)
                or sample["power_status"] not in range(2, 6) or not 0 <= sample["level"] <= 100):
            raise ValueError("unsafe, missing or stale device telemetry")
        previous = t


def progress(log, trial, threads, batch):
    events, points = trial["events"], trial["steps"]
    prev, reason = (threads, batch), "none"
    for line in log.splitlines():
        if not line.startswith("ml2_progress="):
            continue
        ns, off, gen, width, cap, cause, heat, forecast, avail = line[13:].split()
        ns, off, gen, width, cap = map(int, (ns, off, gen, width, cap))
        if (not 0 < width <= threads or not 0 < cap <= batch or ns < 0 or min(off, gen) < 0
                or (points and (ns <= points[-1][0] or off < points[-1][1] or gen < points[-1][2]))
                or not math.isfinite(float(forecast))):
            raise ValueError("invalid progress")
        points.append([ns, off, gen, width, cap, cause, int(heat), float(forecast), int(avail)])
        for i, key in enumerate(("threads", "batch")):
            value = (width, cap)[i]
            if prev[i] != value:
                down = prev[i] > value
                events.append(dict(kind="throttle" if down else "recovery", resource=key,
                                   ns=ns, before=prev[i], after=value, cause=cause if down else reason))
        prev, reason = (width, cap), cause


def assess(r, trial, mode, policy, config, expected):
    n, tokens = trial["prompt_tokens"], trial["tokens"]
    threads, batch = config
    if (r["model_sha256"] != expected or r["backend"] != "cpu" or r["fallback_reason"]
            or not r["resident_at_start"] or r["weight_bytes_read"] or r["requested_threads"] != threads
            or r["prompt_tokens"] != n or not r["process_peak_rss_kib"]
            or any(r[p]["accelerator_calls"] or r[p]["accelerator_failures"] for p in ("prefill", "decode"))):
        raise ValueError("checkpoint, CPU, prompt length or memory mismatch")
    if r["ended"] or r["generated"] != tokens:
        trial["events"].append(dict(kind="early_stop", cause="end_token" if r["ended"] else "short_output",
                                    generated=r["generated"]))
        raise ValueError("early stop")
    points = trial["steps"]
    if not points or any(s[6] not in range(3) or s[8] <= 0 for s in points):
        raise ValueError("missing runtime telemetry")
    if policy == "fixed" and (r["admitted_batch"] != batch or trial["events"]):
        raise ValueError("fixed budget reduced by governor or admission")
    changes = []
    for ns, off, gen, width, cap, *_ in points:
        if not changes or (width, cap) != (changes[-1]["threads"], changes[-1]["batch"]):
            changes.append(dict(prompt_offset=off, generated=gen, threads=width, batch=cap))
    if changes != r["budgets"] or r["final_threads"] != points[-1][3]:
        raise ValueError("incomplete budget history")
    first, elapsed = r["ttft_ms"], r["elapsed_ms"]
    decode = (elapsed - first) / 1000
    marks = [s[0]/1e9 - first/1000 for s in points if s[2] > 1] + [decode]
    if (not math.isfinite(decode) or not 0 < first < elapsed or marks[0] <= 0
            or [s[2] for s in points if s[2]] != list(range(1, tokens))
            or any(a >= b for a, b in zip(marks, marks[1:]))):
        raise ValueError("incomplete token timing")
    samples = trial["samples"]
    if (not any(r["rss_kib"] for r in samples)
            or samples[-1]["uptime_s"] - samples[0]["uptime_s"] + .1 < elapsed/1000):
        raise ValueError("incomplete watchdog coverage")
    trial.update(decode_seconds=decode, post_first_tps=(tokens-1)/decode, token_seconds=marks,
                 tokens_each_second=[bisect_right(marks, i+1) - bisect_right(marks, i)
                                     for i in range(math.ceil(decode))])
    if mode == "sustain" and trial["post_first_tps"] < 4:
        raise ValueError("decode below 4 tokens/s")
    return (r["output_sha256"], r["prefill"]["logits_hash"], r["decode"]["logits_hash"])


def inspect(stdout, stderr, code, trial, args, expected):
    log = stderr.decode("utf8", "replace")
    progress(log, trial, *args.cpu)
    device_samples(stdout, trial)
    if code:
        error = next((line[7:] for line in log.splitlines() if line.startswith("Error: ")), None)
        raise ValueError(error or f"adb or runtime failure {code}")
    forced = args.mode == "capacity"
    if log.splitlines().count("benchmark_only=fixed_length_stop_ids_masked") != int(forced):
        raise ValueError("stop policy mismatch")
    profiles = [json.loads(s[12:], parse_float=finite, parse_constant=finite)
                for s in log.splitlines() if s.startswith("ml2_profile=")]
    if len(profiles) != 1:
        raise ValueError("missing or ambiguous runtime profile")
    trial["profile"] = profiles[0]
    return assess(profiles[0], trial, args.mode, args.policy, args.cpu, expected)


def guarded(a, command, seconds, data):
    shell = shlex.join(["sh", "-c", WATCH, "guard", str(seconds), *map(str, command)])
    return subprocess.run([a.adb, "-s", a.serial, "shell", "-T", shell], capture_output=True,
                          input=data, timeout=seconds + 30)


def trial_run(a, trial, prompt, expected):
    width, batch = a.cpu
    cfg = dict(prefill=width, decode=width, placement="os", schedule="dynamic", isa="auto", switch=None)
    command = ARM["command"](a, cfg, "short")
    command[command.index("ML2_BATCH=32")] = f"ML2_BATCH={batch}"
    command[1:1] = ["ML2_PROGRESS=1", f"ML2_QUALIFY={a.policy}"]
    command.remove("ML2_TRACE_IDS=1")
    command[-5:] = ["stress" if a.mode == "capacity" else "complete", "@stdin", trial["tokens"], width, 8192]
    try:
        proc = guarded(a, command, 3600, prompt)
    except subprocess.TimeoutExpired as err:
        progress((err.stderr or b"").decode("utf8", "replace"), trial, *a.cpu)
        try:
            device_samples(err.stdout or b"", trial)
        except ValueError:
            pass
        raise ValueError("host timeout") from err
    return inspect(proc.stdout, proc.stderr, proc.returncode, trial, a, expected)


def aggregate(rows):
    marks = []
    total = 0
    for row in rows:
        marks.extend(total + t for t in row["token_seconds"])
        total += row["decode_seconds"]
    window = min(total, 300)
    return dict(decode_seconds=total, cumulative_tps=len(marks)/total, window_seconds=window,
                first_tps=bisect_right(marks, window)/window,
                last_tps=(len(marks) - bisect_right(marks, total-window))/window)


def finite(value):
    number = float(value)
    if not math.isfinite(number):
        raise ValueError("nonfinite measurement")
    return number


def run(a, report):
    if (not a.serial.strip() or not all(p.startswith("/") for p in (a.model, a.ml2))
            or (a.document and a.mode != "sustain")):
        raise ValueError("need authorized serial, absolute device paths and documents only in sustain mode")

    def hash_files(args, command, seconds):
        # Reserve stdout for the sensor stream even during the 1+ GiB read.
        proc = guarded(args, ["sh", "-c", 'exec "$@" >&2', "hash", *command], seconds, b"")
        device_samples(proc.stdout, report.setdefault("verification", {}))
        proc.check_returncode()
        return proc.stderr, ""

    allowed = ARM["device"](a, report, hash_files)
    if a.cpu[0] > len(allowed):
        raise ValueError("requested width exceeds available CPUs")
    digest = report["model_sha256"]
    report.update(device_id=sha256(a.serial.encode()).hexdigest(), cpu=a.cpu, policy=a.policy,
                  mode=a.mode, context=8192, forced=a.mode == "capacity", trials=[],
                  input_kind="document" if a.document else "synthetic")
    document = None
    if a.document:
        with a.document.open("rb") as f:
            document = f.read(1048577)
        if not 0 < len(document) <= 1048576 or b"\0" in document:
            raise ValueError("document must be 1..1048576 bytes without NUL")
        document.decode()
    signature = None
    lengths = {"sweep": [512, 2048, 7168], "capacity": [7168], "sustain": [7168]*128}
    for n in lengths[a.mode]:
        prompt = document or b" a" * (n - ARM["QUAL"]["BOS"][digest])
        row = dict(prompt_tokens=n, tokens=32 if a.mode == "sweep" else 1024,
                   prompt_sha256=sha256(prompt).hexdigest(), steps=[], events=[], samples=[])
        report["trials"].append(row)
        result = trial_run(a, row, prompt, digest)
        if a.mode != "sustain":
            continue
        if signature is not None and result != signature:
            raise ValueError("output or score drift")
        signature = report["signature"] = result
        report.update(aggregate(report["trials"]))
        if report["decode_seconds"] >= SECONDS:
            report["sustained_pass"] = True
            return
    if a.mode == "sustain":
        raise ValueError("request safety limit")
    report[a.mode + "_pass"] = True


def compare(reports):
    if [r["policy"] for r in reports] != ["fixed", "adaptive"]:
        raise ValueError("supply fixed then adaptive results")
    keys = ("device_id", "ml2_sha256", "model_sha256", "signature")
    if any(not r["trials"] or not r["trials"][0]["samples"] for r in reports):
        raise ValueError("missing trial or initial telemetry")
    baseline = reports[0]
    first = baseline["trials"][0]
    for r in reports:
        initial = r["trials"][0]
        if (not r["sustained_pass"] or r["forced"] or r["mode"] != "sustain"
                or r["decode_seconds"] < SECONDS or any(r[k] != baseline[k] for k in keys)
                or initial["prompt_sha256"] != first["prompt_sha256"]
                or any(first["samples"][0][k] != initial["samples"][0][k]
                       for k in ("battery_deci_c", "thermal", "power_status", "level"))):
            raise ValueError("unqualified or unmatched sessions")
        for trial in r["trials"]:
            if (trial["prompt_tokens"] != 7168 or trial["tokens"] != 1024
                    or trial["prompt_sha256"] != first["prompt_sha256"]
                    or trial["profile"]["generated"] != 1024 or trial["profile"]["ended"]
                    or len(trial["token_seconds"]) != 1023
                    or trial["post_first_tps"] < 4 or trial["decode_seconds"] > 1023/4
                    or any(e["kind"] in ("early_stop", "abort") for e in trial["events"])):
                raise ValueError("incomplete or unqualified trial")
            # A saved pass flag alone cannot establish that the same workload
            # ran safely or that the reported rate matches its token timings.
            validate_samples(trial["samples"])
            replay = dict(trial, events=list(trial["events"]))
            signature = assess(trial["profile"], replay, "sustain", r["policy"], r["cpu"],
                               r["model_sha256"])
            if (signature != tuple(r["signature"]) or any(replay[k] != trial[k] for k in
                    ("token_seconds", "decode_seconds", "post_first_tps", "tokens_each_second"))):
                raise ValueError("profile, signature or token timings changed")
        if aggregate(r["trials"])["decode_seconds"] != r["decode_seconds"]:
            raise ValueError("decode duration mismatch")
    return {r["policy"]: dict(cpu=r["cpu"], **aggregate(r["trials"])) for r in reports}


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="action", required=True)
    run_args = sub.add_parser("run")
    for key in ("serial", "model", "ml2"):
        run_args.add_argument("--" + key, required=True)
    run_args.add_argument("--adb", default="adb")
    run_args.add_argument("--checkpoint", choices=ARM["COUNTS"], required=True)
    run_args.add_argument("--mode", choices=("sweep", "capacity", "sustain"), required=True)
    run_args.add_argument("--policy", choices=("fixed", "adaptive"), required=True)
    run_args.add_argument("--cpu", required=True, type=ARM["QUAL"]["cpu"], help="THREADS:BATCH")
    run_args.add_argument("--document", type=Path)
    sub.add_parser("compare").add_argument("reports", nargs=2, type=Path)
    a = p.parse_args(argv)
    result = dict(sustained_pass=False)
    try:
        if a.action == "compare":
            result["comparison"] = compare([json.loads(f.read_text(encoding="utf8"), parse_float=finite,
                                                       parse_constant=finite) for f in a.reports])
        else:
            run(a, result)
        text = json.dumps(result, allow_nan=False)
    except (ValueError, KeyError, IndexError, TypeError, OSError, subprocess.SubprocessError, KeyboardInterrupt) as exc:
        reason = str(exc) if type(exc) is ValueError else type(exc).__name__
        result.update(abort=reason, sustained_pass=False)
        if result.get("trials"):
            result["trials"][-1]["events"].append(dict(kind="abort", cause=reason))
        print(json.dumps(result, allow_nan=False))
        return 1
    print(text)
    return 0


if __name__ == "__main__":
    sys.exit(main())
