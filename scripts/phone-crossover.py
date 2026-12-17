"""Guarded wall-clock comparison of Rust, native math and the pinned ARM reference."""
import argparse
import csv
import hashlib
import io
import itertools
import json
import math
from pathlib import Path
import runpy
import shlex
from statistics import median
import subprocess
import time

GUARD = runpy.run_path(str(Path(__file__).with_name("sustain-arm.py")))
ARM = GUARD["ARM"]
META = ARM["META"]
ENGINES = ("rust-arm64", "native-arm64", "cpp-arm64", "all-arm64", "ref-i8mm")
MODELS = ("smol", "lfm", "qwen")


def order(group):
    cycle, model = divmod(group, len(MODELS))
    i = (cycle + model) % len(ENGINES)
    return MODELS[model], ENGINES[i:] + ENGINES[:i]


def summarize(records, csv_file):
    """Keep the entire thermal window but compare only intact crossover groups."""
    check, *trials, end = records
    if check["kind"] != "verification" or not 1200 <= check["seconds"] <= 3600:
        raise ValueError("missing verification or short window")
    for name in ("ref-i8mm", *(m+".gguf" for m in MODELS)):
        if check["hashes"][name] != META["hashes"][name]:
            raise ValueError("wrong reference or model")
    tail = []
    if end["kind"] == "complete":
        duration = end["elapsed"]
    elif end["kind"] == "window_end" and end["error"] == "deadline":
        duration = end["end"]
        tail = end["samples"]
    else:
        raise ValueError("incomplete or aborted session")
    if not math.isfinite(duration) or duration < check["seconds"]:
        raise ValueError("short window")
    count = len(trials) // len(ENGINES) * len(ENGINES)
    samples, signatures, identities = [], {}, {}
    prev = 0
    for i, r in enumerate(trials):
        g, slot = divmod(i, len(ENGINES))
        m, engines = order(g)
        e = engines[slot]
        if (r["kind"] != "trial" or "error" in r or (r["group"], r["model"], r["engine"]) != (g, m, e)
                or not prev <= r["start"] < r["end"] <= duration
                or not 1 < r["generated"] <= check["tokens"]
                or not 0 < r["ttft_ms"] < r["elapsed_ms"]
                or not math.isclose(r["tps"], (r["generated"]-1)*1000/(r["elapsed_ms"]-r["ttft_ms"]))):
            raise ValueError("invalid trial or crossover order")
        prev = r["end"]
        GUARD["validate_samples"](r["samples"])
        samples.extend(r["samples"])
        key = (m, e == "ref-i8mm")
        identity = [r["sha256"], r["generated"], r["ended"]]
        if identities.setdefault(key, identity) != identity:
            raise ValueError("output changed")
        if e != "ref-i8mm":
            if r["signature"][0] != r["sha256"] or signatures.setdefault(m, r["signature"]) != r["signature"]:
                raise ValueError("logits or output changed")
    samples.extend(tail)
    GUARD["validate_samples"](samples)
    if samples[-1]["uptime_s"] - samples[0]["uptime_s"] < check["seconds"] - 6:
        raise ValueError("insufficient sensor coverage")
    summary = dict(seconds=round(duration, 3), token_limit=check["tokens"], trials=len(trials), paired_trials=count,
                   terminal=end["kind"], hashes=check["hashes"], samples=len(samples),
                   sensor_span_s=round(samples[-1]["uptime_s"]-samples[0]["uptime_s"], 3),
                   max_sample_gap_s=round(max(b["uptime_s"]-a["uptime_s"] for a, b in zip(samples, samples[1:])), 3),
                   peak_status=max(x["thermal"] for x in samples),
                   events=sum(len(t["events"]) for t in trials),
                   battery_c=[f(x["battery_deci_c"] for x in samples)/10 for f in (min, max)],
                   models={})
    for model in MODELS:
        data = {}
        for engine in ENGINES:
            rows = [r for r in trials[:count] if (r["model"], r["engine"]) == (model, engine)]
            if not rows:
                raise ValueError("missing model or build")
            data[engine] = dict(n=len(rows), **{
                name: round(median(r[name] for r in rows), 3) for name in ("load_ms", "ttft_ms", "tps")})
            data[engine]["tps_range"] = [round(f(r["tps"] for r in rows), 3) for f in (min, max)]
            if engine != "ref-i8mm":
                data[engine]["native_calls"] = {
                    path: sum(v["calls"] for r in rows for phase in ("prefill", "decode")
                              for v in r["profile"][phase]["kernels"].values() if v["path"] == path)
                    for path in ("cpp_q4_sdot", "cpp_q6_sdot")}
        ml2, ref = identities[model, False], identities[model, True]
        summary["models"][model] = dict(medians=data, matched=ml2 == ref, ml2=ml2, reference=ref,
                                        logits=signatures[model][1:])
    writer = csv.writer(csv_file, lineterminator="\n")
    writer.writerow("group model engine paired start_s end_s generated load_ms ttft_ms elapsed_ms tps peak_rss_kib max_deci_c max_status".split())
    for i, r in enumerate(trials):
        profile = r["profile"]
        peak = (profile["process_peak_rss_bytes"] // 1024 if r["engine"] == "ref-i8mm"
                else profile["process_peak_rss_kib"])
        writer.writerow([r["group"], r["model"], r["engine"], int(i < count),
                         *(round(r[k], 4) for k in ("start", "end", "generated", "load_ms", "ttft_ms",
                                                    "elapsed_ms", "tps")), peak,
                         *(max(s[k] for s in r["samples"]) for k in ("battery_deci_c", "thermal"))])
    return summary


def guarded(a, command, seconds, trial):
    cmd = ["env", "ML2_CAPTURE_OUTPUT=1", "sh", "-c", GUARD["WATCH"], "guard",
           str(seconds), *command]
    proc = subprocess.run([a.adb, "-P", str(a.port), "-s", a.serial, "shell", "-T", shlex.join(cmd)],
                          input=b"", capture_output=True, timeout=seconds+20)
    lines = proc.stderr.decode("utf8", "replace").splitlines()
    sensor = [line for line in lines if line.startswith(("sample ", "abort "))]
    GUARD["device_samples"]("\n".join(sensor).encode(), trial)
    if proc.returncode:
        raise ValueError(f"exit {proc.returncode}: {lines[-5:]}")
    return proc.stdout.replace(b"\r\n", b"\n"), lines


def run_one(a, row, seconds):
    model, engine = row["model"], row["engine"]
    path = a.remote + "/" + model + ".gguf"
    binary = a.remote + "/" + engine
    prompt = META["cases"]["sequence"][0]
    limit = str(a.tokens)
    if engine == "ref-i8mm":
        command = [binary, "run", path, prompt, "--fixed", "--runs", "1", "--top-k", "1",
                   "--tokens", limit, "--threads", "4", "--batch", "32", "--context", "1024"]
    else:
        command = ["env", "ML2_BACKEND=cpu", "ML2_PROFILE=1", "ML2_PROGRESS=1", "ML2_QUALIFY=adaptive",
                   "ML2_BATCH=32", "ML2_SPLIT_DECODE=1", "ML2_MULTI_TOKEN=1", "ML2_QKV_JOBS=0",
                   binary, path, "complete", prompt, limit, "4", "1024"]
    out, log = guarded(a, command, seconds, row)
    row["sha256"] = hashlib.sha256(out.removesuffix(b"\n")).hexdigest()
    if engine == "ref-i8mm":
        r, = [json.loads(s) for s in log if s.startswith("{") and '"device"' in s]
        if (r["device"] != "CPU" or r["adaptive"] or r["thermal_budget_changes"]
                or (r["base_threads"], r["batch"], r["context"]) != (4, 32, 1024)):
            raise ValueError("reference configuration mismatch")
        row["ended"] = r["end_of_generation"]
    else:
        r, = [json.loads(s[12:]) for s in log if s.startswith("ml2_profile=")]
        GUARD["progress"]("\n".join(log), row, 4, 32)
        if (r["backend"] != "cpu" or r["fallback_reason"] or not r["resident_at_start"]
                or r["output_sha256"] != row["sha256"]
                or r["model_sha256"] != META["hashes"][model+".gguf"] or not row["steps"]
                or any(p[6] not in range(3) or p[8] <= 0 for p in row["steps"])):
            raise ValueError("model, backend or thermal telemetry mismatch")
        row.update(ended=r["ended"], signature=[r["output_sha256"], r["prefill"]["logits_hash"],
                                               r["decode"]["logits_hash"]])
    row.update(profile=r, generated=r["generated"], load_ms=r["load_ms"], ttft_ms=r["ttft_ms"],
               elapsed_ms=r["elapsed_ms"])
    if (not out or r["prompt_tokens"] != ARM["COUNTS"][model]["sequence"]
            or not 1 < r["generated"] <= a.tokens or not 0 < r["ttft_ms"] < r["elapsed_ms"]):
        raise ValueError("unexpected prompt, output or timing")
    row["tps"] = (r["generated"] - 1)*1000 / (r["elapsed_ms"] - r["ttft_ms"])


def q4_pairs(a):
    """Isolate the new four-token kernel using two builds with Rust math and Q6."""
    baseline, candidate = "rust-arm64", "q4-arm64"
    paths = [a.remote+"/"+f for f in (baseline, candidate, "qwen.gguf")]
    hashes, _ = guarded(a, ["sha256sum", *paths], 90, {})
    old, new, model = [s.split()[0] for s in hashes.decode().splitlines()]
    if model != META["hashes"]["qwen.gguf"] or old == new:
        raise ValueError("expected pinned Qwen and two different binaries")
    results = []
    signature = None
    for i in range(a.q4_pairs):
        for engine in ((baseline, candidate) if i % 2 == 0 else (candidate, baseline)):
            row = dict(model="qwen", engine=engine, events=[], steps=[])
            run_one(a, row, 180)
            profile = row["profile"]
            kernels = profile["prefill"]["kernels"]
            q4 = sum(v["calls"] for v in kernels.values() if v["path"] == "cpp_q4_sdot")
            key = [row["signature"], row["sha256"], row["generated"], row["ended"]]
            if signature is None:
                signature = key
            if (signature != key or bool(q4) != (engine == candidate) or row["events"]
                    or any("cpp_q6" in k for k in kernels)):
                raise ValueError("unexpected dispatch, output or resource change")
            results.append(dict(pair=i, engine=engine, q4_calls=q4, load_ms=row["load_ms"],
                                ttft_ms=row["ttft_ms"], projection_ms=profile["prefill"]["projection_ms"],
                                max_deci_c=max(s["battery_deci_c"] for s in row["samples"]),
                                max_status=max(s["thermal"] for s in row["samples"])))
    print(json.dumps(dict(hashes={baseline: old, candidate: new, "qwen.gguf": model},
                          tokens=a.tokens, signature=signature, trials=results), indent=2, allow_nan=False))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--report", type=Path, help="summarize a completed JSONL window to stdout")
    p.add_argument("--csv", type=Path, help="save individual trial measurements with --report")
    p.add_argument("--adb", default="adb")
    p.add_argument("--port", type=int, default=5037)
    p.add_argument("--serial")
    p.add_argument("--remote")
    p.add_argument("--seconds", type=int, default=1200)
    p.add_argument("--tokens", type=int, default=64)
    p.add_argument("--q4-pairs", type=int, default=0, help="run a separate Rust vs Q4-only Qwen comparison")
    a = p.parse_args()
    if a.report or a.csv:
        if not a.report or not a.csv or a.report.resolve() == a.csv.resolve():
            p.error("specify distinct --report INPUT.jsonl and --csv OUTPUT.csv paths")
        csv_data = io.StringIO()
        with a.report.open(encoding="utf8") as f:
            report = json.dumps(summarize(map(json.loads, f), csv_data), indent=2, allow_nan=False)
        with a.csv.open("x", encoding="utf8", newline="") as dest:
            dest.write(csv_data.getvalue())
        print(report)
        return
    if not a.serial or not a.remote:
        p.error("device run requires --serial and --remote")
    if not 1 <= a.seconds <= 3600 or not 2 <= a.tokens <= 512 or not 0 <= a.q4_pairs <= 10:
        p.error("invalid duration, pair count or token limit")
    if a.q4_pairs:
        q4_pairs(a)
        return
    files = [*ENGINES, *(model+".gguf" for model in MODELS)]
    check = dict(kind="verification", seconds=a.seconds, tokens=a.tokens)
    hashes, _ = guarded(a, ["sha256sum", *(a.remote+"/"+f for f in files)], 90, check)
    check["hashes"] = {Path(name).name: digest for digest, name in
                       (s.split(maxsplit=1) for s in hashes.decode().splitlines())}
    if set(check["hashes"]) != set(files) or any(
            check["hashes"][f] != META["hashes"][f] for f in files[len(ENGINES)-1:]):
        raise ValueError("unexpected files or reference hash")
    print(json.dumps(check), flush=True)
    start = time.monotonic()
    signatures = {}
    for group in itertools.count():
        model, engines = order(group)
        for engine in engines:
            elapsed = time.monotonic() - start
            if elapsed >= a.seconds:
                print(json.dumps(dict(kind="complete", elapsed=elapsed)), flush=True)
                return
            row = dict(kind="trial", engine=engine, model=model, group=group, start=elapsed,
                       events=[], steps=[])
            try:
                run_one(a, row, min(180, math.ceil(a.seconds-elapsed)+1))
                if engine != "ref-i8mm":
                    signature = (row["sha256"], row["signature"], row["generated"], row["ended"])
                    if signatures.setdefault(model, signature) != signature:
                        raise ValueError("ML2 output or score drift")
            except ValueError as e:
                row.update(error=str(e), end=time.monotonic()-start)
                if str(e) == "deadline" and row["end"] >= a.seconds:
                    row["kind"] = "window_end"
                    print(json.dumps(row), flush=True)
                    return
                print(json.dumps(row), flush=True)
                raise
            row["end"] = time.monotonic()-start
            print(json.dumps(row, allow_nan=False), flush=True)


if __name__ == "__main__":
    main()
