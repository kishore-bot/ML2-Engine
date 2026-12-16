"""Phase 61. Fixed CPU comparisons on an authorized SM7635 with preinstalled files.

Compare individual settings or retest a chosen pair of widths against the
OS-scheduled control. Each trial starts a process. --dry-run never calls adb.
"""
import argparse
import hashlib
import json
import math
from pathlib import Path
import re
import runpy
import statistics
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
QUAL = runpy.run_path(str(ROOT / "scripts/qualify-arm.py"))
META = json.loads((ROOT / "docs/measurements/arm57/run/meta.json").read_text(encoding="utf8"))
COUNTS = {
    "smol": dict(short=4, memo=89, sequence=189),
    "lfm": dict(short=5, memo=87, sequence=151),
    "qwen": dict(short=4, memo=86, sequence=189),
}
WIDTHS = (1, 2, 3, 4, 6, 8)
SWITCHES = [*META["switches"], "ML2_ARM_GEMM", "ML2_ARM_DECODE", "ML2_ARM_Q6X4", "ML2_ARM_Q5X4"]


def cpus(mask):
    ids = set()
    for part in mask.split(","):
        if not re.fullmatch(r"\d{1,3}(-\d{1,3})?", part):
            raise ValueError("invalid allowed CPU list")
        start, _, end = part.partition("-")
        lo, hi = int(start), int(end or start)
        if not 0 <= lo <= hi <= 7:
            raise ValueError("invalid SM7635 CPU range")
        ids.update(range(lo, hi+1))
    return sorted(ids)


def matrix(checkpoint, group, allowed, pairs=()):
    widths = [n for n in WIDTHS if n <= len(allowed)]
    base = min(META["threads"], max(widths))
    control = dict(prefill=base, decode=base, placement="os", schedule="dynamic",
                   isa="auto", switch=None)
    configs = {"baseline": control}
    if group in ("threads", "all"):
        for phase in ("prefill", "decode"):
            for n in widths:
                if n != base:
                    configs[f"{phase}-{n}"] = {**control, phase: n}
    if group in ("placement", "all") and base > 1:
        for placement in ("fast", "pinned"):
            configs[placement] = dict(control, placement=placement)
        configs["static"] = dict(control, schedule="static")
    if group in ("kernels", "all"):
        for isa in ("neon", "dotprod", "i8mm"):
            configs[isa] = dict(control, isa=isa)
        for flag in SWITCHES:
            if "Q5" in flag and checkpoint != "smol":
                continue
            configs[flag.removeprefix("ML2_").lower()] = dict(control, switch=flag)
    for pair in pairs:
        if not re.fullmatch("[123468]:[123468]", pair):
            raise ValueError("expected PREFILL:DECODE using widths 1, 2, 3, 4, 6 or 8")
        prefill, decode = map(int, pair.split(":"))
        if max(prefill, decode) > len(allowed):
            raise ValueError("width pair exceeds allowed CPUs")
        config = dict(control, prefill=prefill, decode=decode)
        if config not in configs.values():
            configs[f"pair-{prefill}-{decode}"] = config
    return configs


def command(a, config, case):
    # Cache sizing is fixed to the ARM57 SM7635 default, independently of GEMM.
    env = dict(ML2_BACKEND="cpu", ML2_PROFILE=1, ML2_TRACE_IDS=1, ML2_BATCH=META["batch"],
               ML2_MULTI_TOKEN=1, ML2_SPLIT_DECODE=1, ML2_ARM_REFERENCE=0, ML2_ARM_CACHE=1,
               ML2_ARM_ATTN_BLOCK=1, ML2_QUERY_TILE=8, ML2_ATTN_REUSE=1, ML2_CLAIM_BATCH=1,
               ML2_TUNE=0, ML2_WARMUPS=0, ML2_REPACK_MIB=0, ML2_STREAM=0,
               ML2_DEFER_RETENTION=0, ML2_SPIN=0, ML2_GRAPH_SPIN=0,
               ML2_PREFILL_THREADS=config["prefill"], ML2_DECODE_THREADS=config["decode"],
               ML2_PLACEMENT=config["placement"], ML2_SCHEDULE=config["schedule"],
               ML2_ARM_ISA=config["isa"])
    env.update({key: int(config["switch"] == key) for key in SWITCHES})
    return ["env", *(f"{k}={v}" for k, v in env.items()), a.ml2, a.model, "complete", "@stdin",
            META["cases"][case][1], max(config["prefill"], config["decode"]), META["context"]]


def validate_phase(p, phase, config, head, reasons):
    width = config[phase]
    if (p["pool_threads"] != width or p["schedule"] != config["schedule"]
            or p["accelerator_calls"] or p["accelerator_failures"]
            or not re.fullmatch("[0-9a-f]{16}", p["logits_hash"])):
        raise ValueError("unexpected CPU policy or missing scores")
    if p["placement_fallback"]:
        reasons.append(f"{phase}: {p['placement_fallback']}")
    elif (p["placement"] != config["placement"]
          or p["pinned_workers"] != (0 if config["placement"] == "os" else width-1)):
        raise ValueError("silent placement change")
    w = p["workers"]
    timings = [p["compute_ms"], p["head_ms"], *(w[k] for k in
               ("join_ms", "transition_ms", "entry_wait_max_ms", "peer_work_sum_ms", "peer_work_min_ms",
                "peer_work_max_ms", "caller_ms"))]
    if (not all(0 <= t < math.inf for t in timings) or not p["compute_ms"]
            or not 0 <= w["active_peer_slots"] < width or w["wakeups"] < 0
            or w["capacity"] != max(config["prefill"], config["decode"])
            or w["peer_work_min_ms"] > w["peer_work_max_ms"] or w["rebuilds"]
            or w["width_changes"] != int(width != w["capacity"] if phase == "prefill"
                                        else width != config["prefill"])
            or not 0 <= w["static_jobs"] <= w["jobs"]):
        raise ValueError("invalid worker telemetry")
    if config["schedule"] == "static" and not w["static_jobs"]:
        reasons.append(f"{phase}: no static partitions")
    kernels = list(p["kernels"].values())
    heads = {k["format"] for k in kernels if k["operation"] == "head"}
    if (heads != {head} or not any(k["operation"] == "projection" for k in kernels)
            or any(k["calls"] <= 0 for k in kernels)):
        raise ValueError("missing or wrong kernel operation")
    return kernels


def validate(a, case, config, allowed, out, log):
    model_hash = META["hashes"][a.checkpoint + ".gguf"]
    records = [json.loads(line.removeprefix("ml2_profile="))
               for line in log.splitlines() if line.startswith("ml2_profile=")]
    if len(records) != 1:
        raise ValueError("expected one profiled request")
    r = records[0]
    n, limit = COUNTS[a.checkpoint][case], META["cases"][case][1]
    expected = [dict(prompt_offset=0, generated=0, threads=config["prefill"], batch=32)]
    if config["prefill"] != config["decode"]:
        expected.append(dict(prompt_offset=n, generated=1, threads=config["decode"], batch=32))
    if out.endswith(b"\r\n"):
        out = out.replace(b"\r\n", b"\n")
    if (r["schema_version"] != 1 or r["lifecycle"] != "fresh"
            or r["model_sha256"] != model_hash or r["backend"] != "cpu" or r["fallback_reason"]
            or r["allowed_cpus"] != allowed or r["prompt_tokens"] != n
            or r["generated"] != limit or r["ended"] or not out.endswith(b"\n") or not out[:-1]
            or r["output_sha256"] != hashlib.sha256(out[:-1]).hexdigest()
            or r["open"]["bytes_read"] != QUAL["CHECKPOINT_BYTES"][model_hash]
            or not 0 <= r["open"]["pool_creation_ms"] < math.inf
            or r["weight_bytes_read"] or not r["resident_at_open"] or not r["resident_at_end"]
            or r["requested_threads"] != max(config["prefill"], config["decode"])
            or r["budgets"] != expected or r["final_threads"] != config["decode"]
            or r["admitted_batch"] != min(32, n)
            or r["prefill_batches"] != [min(32, n-i) for i in range(0, n, 32)]
            or not 0 < r["ttft_ms"] < r["elapsed_ms"] < math.inf):
        raise ValueError("request identity, timing, residency or CPU budget mismatch")
    prompt_ids, = [json.loads(s) for s in re.findall(r"^prompt_ids=(.*)$", log, re.M)]
    tokens = [int(i) for i in re.findall(r"^token_id=(\d+)$", log, re.M)]
    if len(prompt_ids) != n or len(tokens) != limit:
        raise ValueError("incomplete token trace")
    flag = config["switch"]
    actual = QUAL["bench"]["arm_config"](log, (int(flag == "ML2_ARM_DECODE"),
                                                int(flag == "ML2_ARM_GEMM"), 1))
    cap = r["arm_isa"]
    if (cap["requested"] != config["isa"] or not cap["neon"]
            or (config["isa"] == "neon" and cap["dotprod"])
            or (config["isa"] in ("neon", "dotprod") and cap["i8mm"])):
        raise ValueError("unexpected instruction set")
    reasons = [cap["fallback"]] if cap["fallback"] else []
    head = "Q8_0" if a.checkpoint == "smol" else "Q6_K"
    kernels = []
    for phase in ("prefill", "decode"):
        kernels.extend(validate_phase(r[phase], phase, config, head, reasons))
    paths = {k["path"].split("_")[0] for k in kernels}
    if any(not cap[isa] for isa in paths & {"dotprod", "i8mm"}):
        raise ValueError("kernel exceeded detected capability")
    if config["isa"] != "auto" and config["isa"] not in paths:
        reasons.append("requested ISA did not dispatch")
    shapes = {(k["format"], k["rows"], k["tokens"]) for k in kernels}
    target = {"ML2_ARM_Q5PAIR": ("Q5_0", 2, 4), "ML2_ARM_Q5X4": ("Q5_0", 1, 4),
              "ML2_ARM_Q6X4": ("Q6_K", 2, 4), "ML2_ARM_GEMM": ("Q4_K", 2, 4)}
    if flag in target and target[flag] not in shapes:
        reasons.append("requested tile did not dispatch")
    if flag == "ML2_ARM_DECODE" and not any(rows == 2 and t == 1 for _, rows, t in shapes):
        reasons.append("paired decode did not dispatch")
    signature = (prompt_ids, tokens, r["output_sha256"], r["prefill"]["logits_hash"],
                 r["decode"]["logits_hash"])
    temps = [int(v) for v in re.findall(r"^battery_deci_c=(\d+)$", log, re.M)]
    return signature, dict(profile=r, arm=actual, peak_battery_c=max(temps)/10,
                           prompt_ids=prompt_ids, token_ids=tokens, excluded=reasons)


def device(a, report, guarded=None):
    state = subprocess.run([a.adb, "-s", a.serial, "get-state"], capture_output=True,
                           check=True, timeout=15)
    if state.stdout.strip() != b"device":
        raise ValueError("unauthorized device")
    hw = QUAL["bench"]["hardware"](a)
    if "abi=arm64-v8a" not in hw or "soc=SM7635" not in hw:
        raise ValueError("expected SM7635 Android ARM64")
    mask, = [line.split(":", 1)[1].strip() for line in hw if line.startswith("Cpus_allowed_list:")]
    guard = guarded or QUAL["guarded"]
    digest, _ = guard(a, ["sha256sum", a.model, a.ml2], 300)
    model, cli = [line.split()[0] for line in digest.decode().splitlines()]
    if model != META["hashes"][a.checkpoint + ".gguf"] or not re.fullmatch("[0-9a-f]{64}", cli):
        raise ValueError("wrong checkpoint or missing binary digest")
    report.update(device=hw, model_sha256=model, ml2_sha256=cli)
    return cpus(mask)


def measure(a, report):
    allowed = cpus(a.allowed or "0-7") if a.dry_run else device(a, report)
    configs = matrix(a.checkpoint, a.matrix, allowed, a.pair)
    names = list(configs)
    report.update(allowed_cpus=allowed, configs=configs, cases=a.cases, runs=a.runs,
                  launches=a.runs*len(names)*len(a.cases), batch=32, context=META["context"])
    if a.dry_run:
        return
    report.update(trials=[], summaries=[], parity_pass=False)
    for case in a.cases:
        prompt = META["cases"][case][0].encode()
        rows = {key: [] for key in names}
        reference = None
        for i in range(a.runs):
            # Mirror pairs and rotate the starting position of each pair.
            start = (i//2) % len(names)
            order = names[start:] + names[:start]
            for key in (reversed(order) if i % 2 else order):
                config = configs[key]
                out, log = QUAL["guarded"](a, command(a, config, case), 600, prompt)
                signature, row = validate(a, case, config, allowed, out, log)
                if reference is None:
                    reference = signature
                row.update(case=case, config=key, round=i+1, parity=signature == reference,
                           prompt_sha256=hashlib.sha256(prompt).hexdigest())
                report["trials"].append(row)
                rows[key].append(row)
        for key, trials in rows.items():
            summary = dict(case=case, config=key, parity=all(t["parity"] for t in trials),
                           excluded=sorted({s for t in trials for s in t["excluded"]}))
            if summary["parity"] and not summary["excluded"]:
                for metric in ("ttft_ms", "elapsed_ms"):
                    summary["median_" + metric] = statistics.median(
                        t["profile"][metric] for t in trials)
                summary["pool_creation_median_ms"] = statistics.median(
                    t["profile"]["open"]["pool_creation_ms"] for t in trials)
                for phase in ("prefill", "decode"):
                    workers = [t["profile"][phase]["workers"] for t in trials]
                    for metric in ("join_ms", "transition_ms", "wakeups"):
                        summary[f"{phase}_median_{metric}"] = statistics.median(
                            w[metric] for w in workers)
                    summary[phase + "_peer_spread_median_ms"] = statistics.median(
                        w["peer_work_max_ms"] - w["peer_work_min_ms"] for w in workers)
                    summary[phase + "_median_ms"] = statistics.median(
                        t["profile"][phase]["compute_ms"] for t in trials)
                    summary[phase + "_head_median_ms"] = statistics.median(
                        t["profile"][phase]["head_ms"] for t in trials)
            report["summaries"].append(summary)
    report["parity_pass"] = all(t["parity"] for t in report["trials"])


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--checkpoint", choices=COUNTS, required=True)
    p.add_argument("--matrix", choices=("baseline", "threads", "placement", "kernels", "all"),
                   default="baseline")
    p.add_argument("--cases", nargs="+", choices=META["cases"], default=list(META["cases"]))
    p.add_argument("--runs", type=int, default=2)
    p.add_argument("--pair", action="append", default=[], help="retest PREFILL:DECODE, repeatable")
    p.add_argument("--dry-run", action="store_true")
    p.add_argument("--allowed", help="simulated allowed CPUs for --dry-run, e.g. 0-3,6")
    p.add_argument("--adb", default="adb")
    for flag in ("serial", "model", "ml2"):
        p.add_argument("--" + flag, default="")
    a = p.parse_args(argv)
    if not 2 <= a.runs <= 16 or len(a.cases) != len(set(a.cases)):
        p.error("expected 2..16 runs and distinct cases")
    if not a.dry_run and (a.allowed is not None or not a.serial.strip()
                          or not all(s.startswith("/") for s in (a.ml2, a.model))):
        p.error("provide --serial and absolute --ml2 and --model paths, omit --allowed")
    report = dict(checkpoint=a.checkpoint, matrix=a.matrix, dry_run=a.dry_run)
    try:
        measure(a, report)
    except (ValueError, TypeError, KeyError, IndexError, OSError, subprocess.SubprocessError) as e:
        report["error"] = str(e) if type(e) is ValueError else type(e).__name__
    print(json.dumps(report, allow_nan=False))
    return int("error" in report or not (a.dry_run or report["parity_pass"]))


if __name__ == "__main__":
    sys.exit(main())
