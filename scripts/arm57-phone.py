"""Guarded 20-minute ADB CPU crossover. Stage and verify binaries before use."""
import argparse
import datetime
import hashlib
import itertools
import json
import re
import runpy
import shlex
import subprocess
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
GUARD = runpy.run_path(str(ROOT / "scripts/qdc-bench.py"))["GUARD"]
CASES = json.loads((ROOT / "docs/measurements/arm20/meta.json").read_text())["cases"]
CASES["sequence"][1] = 32
HASHES = {
    "qwen.gguf": "b139949c5bd74937ad8ed8c8cf3d9ffb1e99c866c823204dc42c0d91fa181897",
    "lfm.gguf": "b1b3de114215d9507409a662a501a631095a479a419584e8a2ded6304b19b4f5",
    "smol.gguf": "2e8040ceae7815abe0dcb3540b9995eaa1fa0d2ca9e797d0a635ae4433c68c2d",
    "ref-i8mm": "423c6f57117b5109adddd02c2a94889d1687c335325a45c0e348c9eccf80459a",
    "ml2": "901a54f77296ca0929a4de65b8901187418ada049c9a1f8f6d9b6a0efa15af74",
}
ENGINES = ("ref", "base", "opt")
ORDER = list(itertools.permutations(ENGINES))
TASKS = [("qwen", "short"), ("smol", "sequence"), ("qwen", "memo"),
         ("lfm", "short"), ("qwen", "sequence"), ("smol", "memo"),
         ("lfm", "memo"), ("smol", "short")]
SWITCHES = ["ML2_ARM_ATTN_PAIR", "ML2_ARM_Q5PAIR", "ML2_LAST_ONLY", "ML2_ARM_LAYOUT"]


def now():
    return datetime.datetime.now().astimezone().isoformat(timespec="seconds")


def shell(cmd, timeout=45):
    return subprocess.run([args.adb, "-s", args.serial, "shell", "-T", cmd],
                          stdin=subprocess.DEVNULL, capture_output=True, timeout=timeout)


def thermal():
    out = shell("dumpsys thermalservice | grep 'Thermal Status:' | head -1")
    m = re.search(rb"Thermal Status:\s*(\d+)", out.stdout)
    return int(m[1]) if m else None


def command(engine, model, prompt, limit):
    path = args.remote + "/" + model + ".gguf"
    if engine == "ref":
        return [args.remote + "/ref-i8mm", "run", path, prompt, "--fixed", "--runs", "1",
                "--top-k", "1", "--tokens", str(limit), "--threads", "4", "--batch", "32",
                "--context", "1024"]
    return ["env", "ML2_BACKEND=cpu", "ML2_BATCH=32", "ML2_PROFILE=1",
            "ML2_MULTI_TOKEN=1", "ML2_SPLIT_DECODE=1", "ML2_ARM_REFERENCE=0",
            "ML2_ARM_ATTN_BLOCK=1", "ML2_QUERY_TILE=8", "ML2_ATTN_REUSE=1",
            "ML2_TUNE=0", "ML2_WARMUPS=0", "ML2_REPACK_MIB=0", "ML2_STREAM=0",
            *(f"{k}={int(engine == 'opt')}" for k in SWITCHES),
            args.remote + "/ml2", path, "complete", prompt, str(limit), "4", "1024"]


def parse(engine, log, digest, model):
    if engine == "ref":
        rec, = [json.loads(l) for l in log.splitlines() if l.startswith("{") and '"device"' in l]
        if (rec["device"] != "CPU" or rec["adaptive"] or rec["thermal_budget_changes"]
                or (rec["base_threads"], rec["batch"], rec["context"]) != (4, 32, 1024)
                or rec.get("visible_sha256", digest) != digest):
            raise ValueError("reference configuration or output")
        return dict(n=rec["prompt_tokens"], generated=rec["generated"], ended=rec["end_of_generation"],
                    load=rec["load_ms"], first=rec["ttft_ms"], elapsed=rec["elapsed_ms"])
    load = re.search(r"^load_ms=([\d.]+) sha256=(\w+)", log, re.M)
    m = re.search(r"Metrics \{ prompt_tokens: (\d+), generated: (\d+), ended: (true|false), "
                  r"first_token: Some\(([\d.]+)(\w+)\), elapsed: ([\d.]+)(\w+),"
                  r".*?final_threads: (\d+)\b", log)
    if not m or not load or load[2] != HASHES[model+".gguf"]:
        raise ValueError("ML2 digest or metrics")
    units = {"ns": .000001, "\u00b5s": .001, "ms": 1., "s": 1000.}
    info = dict(n=int(m[1]), generated=int(m[2]), ended=m[3]=="true", load=float(load[1]),
                first=float(m[4])*units[m[5]], elapsed=float(m[6])*units[m[7]], threads=int(m[8]))
    for field in ("logits_hash", "skipped_macs", "weight_bytes_read", "retained_bytes",
                  "workspace_bytes", "accelerator_calls", "kv_rows", "projection_macs", "attention_macs"):
        info[field] = re.findall(rf"\b{field}: (\d+)", log)
    if any(int(v) for v in info["accelerator_calls"]):
        raise ValueError("unexpected accelerator")
    return info


def trial(group, model, case, engine, start, deadline, output, temp):
    prompt, limit = CASES[case]
    cmd = command(engine, model, prompt, limit)
    t = time.monotonic()
    remaining = int(deadline - t)
    if remaining < 2:
        return False
    job = shell(shlex.join(["sh", "-c", GUARD, "guard", str(min(remaining, 150)), *cmd]),
                min(remaining, 150)+12)
    log = job.stderr.decode("utf-8","replace").replace("\r\n","\n")
    samples = [int(x) for x in re.findall(r"^battery_deci_c=(\d+)", log, re.M)]
    raw = job.stdout.replace(b"\r\n", b"\n").removesuffix(b"\n")
    digest = hashlib.sha256(raw).hexdigest()
    row = dict(group=group, model=model, case=case, limit=limit, engine=engine,
               start=round(t-start, 3), end=round(time.monotonic()-start, 3),
               thermal=temp, battery=samples, rc=job.returncode, text=raw.decode("utf8","replace"),
               sha256=digest)
    if not samples or min(samples) <= 0 or max(samples) >= 420 or job.returncode == 42:
        raise RuntimeError("thermal guard stopped the run")
    if job.returncode == 124 and remaining <= 150:
        output.write(json.dumps(row)+"\n")
        return False
    try:
        if job.returncode:
            raise RuntimeError(f"engine exited {job.returncode}")
        row.update(parse(engine, log, digest, model))
        if row["elapsed"] > row["first"] and row["generated"] > 1:
            row["tps"] = 1000*(row["generated"]-1)/(row["elapsed"]-row["first"])
        row["open_first"] = row["load"]+row["first"]
        row["full"] = (row["generated"] == limit and not row["ended"] and "tps" in row
                       and bool(raw) and row.get("threads", 4) == 4)
    except Exception:
        print(log[-1600:], flush=True)
        raise
    output.write(json.dumps(row)+"\n")
    print(group, model, case, engine, row["n"], row["generated"],
          round(row.get("tps",0), 2), round(row["first"]), max(samples)/10, digest[:7], flush=True)
    return True


def main():
    if not re.fullmatch(r"/data/local/tmp/ml2[a-zA-Z0-9_]+", args.remote):
        raise ValueError("expected test directory")
    hashes = shell("cd " + args.remote + " && sha256sum " + " ".join(HASHES), 90)
    if hashes.returncode or {s.split()[1]:s.split()[0] for s in hashes.stdout.decode().splitlines()} != HASHES:
        raise ValueError("staged files failed SHA-256 verification")
    device = shell("getprop ro.product.model;getprop ro.soc.model;getprop ro.build.version.sdk;"
                   "dumpsys battery |grep -E 'powered:|temperature:|level: '").stdout.decode()
    if "SM7635" not in device:
        raise RuntimeError("wrong phone")
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    meta = dict(start=now(), device=device, hashes=HASHES, cases=CASES, batch=32, context=1024,
                threads=4, cutoff=42, switches=SWITCHES)
    start = time.monotonic()
    deadline = start + (180 if args.preflight else 1200)
    meta["status"] = "interrupted"
    try:
        with (out/"trials.jsonl").open("x", buffering=1) as f:
            for group in itertools.count():
                cycle, index = divmod(group, len(TASKS))
                model, case = TASKS[index]
                temp = thermal()
                if temp is not None and temp >= 3:
                    raise RuntimeError("severe thermal status")
                for engine in ORDER[(cycle+index)%6]:
                    if not trial(group, model, case, engine, start, deadline, f, temp):
                        if args.preflight:
                            raise RuntimeError("preflight deadline")
                        time.sleep(max(0,deadline-time.monotonic()))
                        meta["status"] = "completed"
                        return
                if args.preflight and group == 0:
                    meta["status"] = "preflight"
                    return
    finally:
        meta.update(end=now(), seconds=round(time.monotonic()-start,3))
        (out/"meta.json").write_text(json.dumps(meta, indent=2)+"\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("adb", "serial", "remote", "out"):
        parser.add_argument("--"+key, required=True)
    parser.add_argument("--preflight", action="store_true")
    args = parser.parse_args()
    main()
