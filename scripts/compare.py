"""Compare fresh Linux CLI processes. The reference is Ml Engine's llama.cpp run command."""
import argparse
import hashlib
import json
import os
import platform
import re
import statistics
import subprocess
import tempfile
import time
from pathlib import Path


def duration(log, name):
    m = re.search(rf"{name}: (?:Some\()?([\d.]+)(ns|.s|s)", log)
    if not m:
        raise ValueError(f"missing {name}")
    return float(m[1]) * {"ns": 1e-6, "\u00b5s": .001, "ms": 1, "s": 1000}[m[2]]


def run(args, engine):
    reference = engine == "llama.cpp"
    env = {k: v for k, v in os.environ.items() if not k.startswith("ML2_")}
    if reference:
        cmd = [args.reference, "run", args.model, args.prompt, "--tokens", args.tokens,
               "--threads", args.threads, "--context", args.context, "--batch", args.batch,
               "--fixed", "--runs", 1]
    else:
        cmd = [args.baseline if engine in ("before", "prior-both") else args.ml2, args.model,
               "complete", args.prompt, args.tokens, args.threads, args.context]
        env.update(ML2_GGML_REPACK=str(int(getattr(args,"ggml_repack",False))), ML2_GRAPH_SPIN=str(getattr(args,"graph_spin",0)), ML2_REPACK_MIB=str(getattr(args,"repack_mib",0)), ML2_SPIN=str(getattr(args, "spin", 0)), ML2_STREAM=str(int(engine == "stream")), ML2_BATCH=str(args.batch), ML2_SPLIT_DECODE=str(int(engine in ("split", "both", "prior-both"))),
                   ML2_MULTI_TOKEN=str(int(engine in ("multi", "both", "prior-both"))))
    with tempfile.TemporaryFile() as out, tempfile.TemporaryFile() as err:
        start = time.perf_counter()
        with subprocess.Popen(list(map(str, cmd)), stdout=out, stderr=err, env=env) as proc:
            _, status, usage = os.wait4(proc.pid, 0)
            proc.returncode = os.waitstatus_to_exitcode(status)
        wall = (time.perf_counter() - start) * 1000
        out.seek(0)
        err.seek(0)
        log = err.read().decode(errors="replace")
        if proc.returncode:
            raise RuntimeError(log[-900:])
        digest = hashlib.sha256(out.read().removesuffix(b"\n")).hexdigest()
    if reference:
        r = json.loads(next(line for line in reversed(log.splitlines()) if line.startswith("{")))
        if (r["device"], r["base_threads"], r["batch"], r["context"], r["adaptive"]) != (
                "CPU", args.threads, args.batch, args.context, False) or r["thermal_budget_changes"] or (digest != r["visible_sha256"] if "visible_sha256" in r else not getattr(args, "legacy_reference", False)):
            raise ValueError("reference settings or output mismatch")
        load, first, elapsed = r["load_ms"], r["ttft_ms"], r["elapsed_ms"]
        prompt, generated, ended = r["prompt_tokens"], r["generated"], r["end_of_generation"]
    else:
        def count(key):
            return int(re.search(rf"{key}: (\d+)", log)[1])
        if count("final_threads") != args.threads:
            raise ValueError("thread budget changed")
        load = float(re.search(r"load_ms=([\d.]+)", log)[1])
        first, elapsed = duration(log, "first_token"), duration(log, "elapsed")
        prompt, generated, ended = count("prompt_tokens"), count("generated"), "ended: true" in log
    if generated < 2 or elapsed <= first:
        raise ValueError("insufficient decode steps")
    return dict(engine=engine, wall_ms=round(wall, 3), load_ms=load,
                ttft_ms=round(first, 3), elapsed_ms=round(elapsed, 3),
                after_first_tps=round((generated - 1) * 1000 / (elapsed - first), 3),
                cpu_ms=round((usage.ru_utime + usage.ru_stime)*1000, 3), voluntary_switches=usage.ru_nvcsw,
                peak_kib=usage.ru_maxrss, prompt_tokens=prompt, generated=generated,
                ended=ended, sha256=digest)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("model", type=Path)
    p.add_argument("--reference", required=True)
    p.add_argument("--legacy-reference", action="store_true", help="older runner without an internal digest, still compare captured stdout hashes")
    p.add_argument("--baseline")
    p.add_argument("--ml2", default="target/release/ml2")
    p.add_argument("--prompt", default="The board voted to")
    p.add_argument("--stream", action="store_true")
    p.add_argument("--optimized", action="store_true", help="compare split decode and multi-token ML2 to llama.cpp")
    p.add_argument("--optimized-pair", action="store_true",
                   help="both switches on for both ML2 binaries, plus llama.cpp")
    p.add_argument("--ggml-repack",action="store_true",help="SmolLM2 or LFM2.5-1.2B x86 grouped Q4_K compatibility")
    p.add_argument("--matrix", action="store_true")
    for key, n in dict(tokens=8, threads=2, context=256, batch=32, runs=3).items():
        p.add_argument("--" + key, type=int, default=n)
    a = p.parse_args()
    if a.runs < 1 or (a.baseline and not a.optimized_pair and a.batch != min(32, a.context)):
        p.error("use positive runs and the original default batch for before comparisons")
    engines = (["before"] if a.baseline else []) + ["ml2", "llama.cpp"]
    if a.optimized:
        if a.matrix or a.baseline or a.optimized_pair:
            p.error("use --optimized by itself")
        engines = ["both", "llama.cpp"]
    if a.optimized_pair:
        if not a.baseline or a.matrix:
            p.error("optimized pair requires --baseline and excludes --matrix")
        engines = ["prior-both", "both", "llama.cpp"]
    if a.matrix:
        engines.extend(["split", "multi", "both"])
    if a.stream:
        engines.append("stream")
    rows = []
    with a.model.open("rb") as f:
        model_hash = hashlib.file_digest(f, "sha256").hexdigest()
    for trial in range(a.runs):
        offset = trial % len(engines)
        for engine in engines[offset:] + engines[:offset]:
            rows.append(run(a, engine))
    parity = len({(r["prompt_tokens"], r["generated"], r["ended"], r["sha256"]) for r in rows}) == 1
    medians = {e: {k: statistics.median(r[k] for r in rows if r["engine"] == e)
                   for k in ("wall_ms", "load_ms", "ttft_ms", "after_first_tps", "peak_kib")}
               for e in engines}
    print(json.dumps(dict(platform=platform.platform(), model=a.model.name, model_sha256=model_hash,
                          legacy_reference=a.legacy_reference, prompt=a.prompt, threads=a.threads, batch=a.batch, context=a.context,
                          tokens=a.tokens, parity=parity, medians=medians, trials=rows), indent=2))
    if not parity:
        raise SystemExit("Output or token count differs. Do not infer a speedup.")


if __name__ == "__main__":
    main()
