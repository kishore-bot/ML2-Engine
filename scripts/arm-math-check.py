#!/usr/bin/env python3
"""Compare independent ARM64 processes. Emulation is for correctness only."""
import argparse
import concurrent.futures
import json
import os
from pathlib import Path
import re
import subprocess

FLAGS = ("ML2_ARM_ATTN_PAIR", "ML2_ARM_Q5PAIR", "ML2_LAST_ONLY", "ML2_ARM_LAYOUT")
COMMON = dict(ML2_MULTI_TOKEN="1", ML2_QUERY_TILE="8", ML2_ARM_ATTN_BLOCK="1",
              ML2_PROFILE="1", ML2_TRACE_IDS="1", ML2_ATTN_REUSE="1")
FIXTURES = json.loads((Path(__file__).resolve().parents[1] /
                       "docs/measurements/arm20/meta.json").read_text())["cases"]
CASES = {
    "sequence": (FIXTURES["sequence"][0], 64, 4),
    "memo": (FIXTURES["memo"][0], 32, 32),
    "smol": ("The board voted to approve the new policy. The board voted to", 8, 3),
    "lfm": ("The board voted to", 3, 2),
}


def check(condition, message):
    if not condition:
        raise RuntimeError(message)


def phase(log):
    math = re.search(r"MathProfile \{ ([^}]+) \}", log)[1]
    counts = {k: int(v) for k, v in re.findall(r"(\w+): (\d+)(?=,|$)", math.strip())}
    counts["format_macs"] = json.loads(re.search(r"format_macs: (\[[^]]+\])", math)[1])
    check(sum(counts["format_macs"]) == counts["projection_macs"], "format count mismatch")
    counts["logits_hash"] = re.search(r"logits_hash: (\d+)", log)[1]
    return counts


def run(args, name, flags):
    prompt, batch, limit = CASES[name]
    env = {k: v for k, v in os.environ.items() if not k.startswith("ML2_")}
    env.update(COMMON, ML2_BATCH=str(batch))
    env.update(dict.fromkeys(flags, "1"))
    cmd = [args.qemu, "-cpu", args.cpu, args.binary, args.lfm if name == "lfm" else args.smol,
           "complete", prompt, str(limit), "2", "256"]
    p = subprocess.run(cmd, capture_output=True, env=env, timeout=600)
    log = p.stderr.decode()
    check(p.returncode == 0, log[-1000:])
    check("cpu_arch=aarch64" in log, "requires ARM64")
    pre, dec = log.split("prefill: Some(Phases {")[1].split("decode: Some(Phases {")
    data = dict(flags=flags, batch=batch, model_sha256=re.search(r"sha256=(\w+)", log)[1],
                prompt_ids=json.loads(re.search(r"prompt_ids=(\[.*?\])", log)[1]),
                output_ids=list(map(int, re.findall(r"^token_id=(\d+)", log, re.M))),
                output=p.stdout.decode(), prefill=phase(pre), decode=phase(dec))
    n = len(data["prompt_ids"])
    m = data["prefill"]
    check(n > batch and m["tokens"] == n and m["batches"] == 1 + (n-1)//batch, "batching")
    check(len(data["output_ids"]) == limit and data["decode"]["tokens"] == limit-1, "decode")
    prune = "ML2_LAST_ONLY" in flags
    check(m["skipped_ffn_rows"] == ((n-1)//batch if prune else 0), "final FFN")
    if name != "lfm":
        check(m["kv_rows"] == n*30, "KV rows")
        check(m["attention_scores"] + m["skipped_scores"] == 30*9*n*(n+1)//2, "scores")
        check(m["skipped_query_rows"] == (n-1 if prune else 0), "queries")
        check(m["format_macs"][3] > 0, "no Q5_0 work")
    print(name, flags, m["logits_hash"], data["decode"]["logits_hash"], flush=True)
    return data


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("binary", "smol", "lfm", "out"):
        parser.add_argument("--"+arg, required=True)
    parser.add_argument("--cpu", default="max")
    parser.add_argument("--qemu", default="qemu-aarch64")
    parser.add_argument("--long", action="store_true", help="also replay the ARM sequence and memo")
    args = parser.parse_args()
    report = dict(cpu=args.cpu, common=COMMON)
    with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
        for name in CASES:
            if name in ("sequence", "memo") and not args.long:
                continue
            configs = [(), *((x,) for x in FLAGS), FLAGS] if name == "smol" else [(), FLAGS]
            runs = list(pool.map(lambda flags: run(args, name, flags), configs))
            ref = runs[0]
            for r in runs:
                for key in ("model_sha256", "prompt_ids", "output_ids", "output", "decode"):
                    check(ref[key] == r[key], (name, key, r["flags"]))
                m, b = r["prefill"], ref["prefill"]
                for key in ("logits_hash", "kv_rows"):
                    check(m[key] == b[key], (name, key, r["flags"]))
                check(m["projection_macs"] + m["attention_macs"] + m["skipped_macs"]
                      == b["projection_macs"] + b["attention_macs"], "work mismatch")
            report[name] = runs
    Path(args.out).write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
