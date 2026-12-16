"""One-change-at-a-time ML2 comparisons. Requires cargo build -p ml2 --release --features ablation."""
import argparse
import hashlib
import json
import os
import platform
import re
import statistics
import subprocess
from pathlib import Path
from compare import duration


def trial(a, case, profile):
    env = {k: v for k, v in os.environ.items() if not k.startswith("ML2_")}
    disable = "none" if case in ("current", "split", "multi") else case
    env.update(ML2_DISABLE=disable, ML2_PROFILE=str(int(profile)), ML2_BATCH="32",
               ML2_SPLIT_DECODE=str(int(case != "split")), ML2_MULTI_TOKEN=str(int(case != "multi")))
    cmd = [a.ml2, a.model, "complete", a.prompt, str(a.tokens), str(a.threads), str(a.context)]
    proc = subprocess.run(cmd, env=env, capture_output=True, timeout=300)
    log = proc.stderr.decode(errors="replace")
    if proc.returncode or f"ablation={disable}" not in log.splitlines():
        raise RuntimeError(f"wrong build or failed case {case}\n{log[-600:]}")
    def number(k):
        return int(re.search(rf"\b{k}: (\d+)", log)[1])
    if number("final_threads") != a.threads or number("generated") != a.tokens or "ended: true" in log:
        raise ValueError("thread budget changed or generation ended early")
    if number("weight_bytes_read") != 0:
        raise ValueError("streamed weights invalidate this resident benchmark")
    first = duration(log, "first_token")
    elapsed = duration(log, "elapsed")
    opened = re.search(r"^load_ms=([\d.]+) sha256=([0-9a-f]{64})$", log, re.M)
    result = dict(case=case, model_hash=opened[2], output=hashlib.sha256(proc.stdout).hexdigest(),
                  prompt_tokens=number("prompt_tokens"), load_ms=float(opened[1]), ttft_ms=first,
                  decode_tps=(a.tokens - 1)*1000/(elapsed-first), elapsed_ms=elapsed)
    if profile:
        result["scores"] = re.findall(r"logits_hash: (\d+)", log)
        result["shared_qkv"] = [int(n) for n in re.findall(r"shared_qkv_calls: (\d+)", log)]
        result["attention"] = [json.loads(s) for s in re.findall(r"attention_calls: (\[.*?\])", log)]
        if len(result["scores"]) != 2 or re.findall(r"pool_threads: (\d+)", log) != [str(a.threads)]*2:
            raise ValueError("missing profile or incomplete pool")
        if (case == "qkv") != (sum(result["shared_qkv"]) == 0):
            raise ValueError("unexpected QKV execution path")
        if a.long and (result["prompt_tokens"] <= 2048 or
                       (case == "attention") != (sum(result["attention"][1][2:]) == 0)):
            raise ValueError("attention comparison did not exercise both paths")
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("model", type=Path)
    p.add_argument("--ml2", type=Path, default=Path("target/release/ml2"))
    p.add_argument("--runs", default=5, type=int)
    p.add_argument("--tokens", default=12, type=int)
    p.add_argument("--threads", default=2, type=int)
    p.add_argument("--long", action="store_true")
    a = p.parse_args()
    if min(a.runs, a.tokens, a.threads) < 2:
        p.error("at least two runs, tokens and threads required")
    a.context = 4096 if a.long else 256
    a.prompt = ("The board voted to approve the new policy. "*230 if a.long else "")+"The board voted to"
    cases = ["current", "attention"] if a.long else [
        "current", "resident", "tokenizer", "memory", "scratch", "qkv", "rope", "split", "multi"]
    checks = [trial(a, case, True) for case in cases]
    def signature(r):
        return r["model_hash"], r["output"], r["prompt_tokens"]
    if any(signature(r) != signature(checks[0]) or r["scores"] != checks[0]["scores"] for r in checks):
        raise ValueError("profiled model, text or score mismatch")
    samples = []
    for i in range(a.runs):
        shift = i % len(cases)
        for case in cases[shift:] + cases[:shift]:
            row = trial(a, case, False)
            if signature(row) != signature(checks[0]):
                raise ValueError(f"output or model mismatch on {case}")
            samples.append(dict(round=i+1, **row))
    paired = {k: [r for r in samples if r["case"] == k] for k in cases}
    summary = {}
    for case, rows in paired.items():
        summary[case] = {}
        for metric in ("load_ms", "ttft_ms", "decode_tps", "elapsed_ms"):
            values = [r[metric] for r in rows]
            summary[case][metric] = round(statistics.median(values), 3)
            if case != "current":
                gain = [(a[metric]-b[metric])*(1 if metric == "decode_tps" else -1)
                        for a, b in zip(paired["current"], rows)]
                summary[case][metric+"_wins"] = sum(v > 0 for v in gain)
    print(json.dumps(dict(platform=platform.platform(), binary=hashlib.sha256(a.ml2.read_bytes()).hexdigest(),
                          model=a.model.name, threads=a.threads, tokens=a.tokens, batch=32,
                          context=a.context, runs=a.runs, parity=True, profiles=checks,
                          medians=summary, samples=samples), indent=2))


if __name__ == "__main__":
    main()
