"""Paired fresh-process CPU comparison. Require identical tokens and score hashes."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import statistics
import subprocess
import sys


def run(binary, args, text, fused):
    env = {k: v for k, v in os.environ.items() if not k.startswith("ML2_")}
    env.update(ML2_PROFILE="1", ML2_BACKEND="cpu", ML2_TRACE_IDS="1", ML2_BATCH="32",
               ML2_SPLIT_DECODE="1", ML2_MULTI_TOKEN="1", ML2_QKV_JOBS=str(int(fused)))
    p = subprocess.run([binary, args.model, args.mode, "@stdin", str(args.tokens),
                        str(args.threads), "2048"], input=text, capture_output=True,
                       timeout=300, env=env, check=True)
    log = p.stderr.decode()
    row, = [json.loads(line[12:]) for line in log.splitlines() if line.startswith("ml2_profile=")]
    prompt, = re.findall(r"^prompt_ids=(.+)$", log, re.M)
    ids = re.findall(r"^token_id=(\d+)$", log, re.M)
    pre, dec = row["prefill"], row["decode"]
    if (len(json.loads(prompt)) != row["prompt_tokens"] or len(ids) != row["generated"]
            or row["generated"] < 2 or not row["resident_at_end"] or row["fallback_reason"]
            or row["final_threads"] != args.threads or row["backend"] != "cpu"):
        raise ValueError("incomplete, throttled or nonresident run")
    signature = [row["model_sha256"], prompt, ids, row["ended"], row["output_sha256"],
                 pre["logits_hash"], dec["logits_hash"], p.stdout, row["admitted_batch"]]
    metrics = dict(parse_ms=row["open"]["parse_ms"], load_ms=row["load_ms"],
                   tokenization_ms=row["tokenization_ms"], peak_kib=row["process_peak_rss_kib"],
                   ttft_ms=row["ttft_ms"], elapsed_ms=row["elapsed_ms"],
                   copy_bytes=sum(r["context"]["activation_copy_bytes"] for r in (pre, dec)),
                   norm_ms=pre["normalization_ms"] + dec["normalization_ms"],
                   jobs=dec["workers"]["jobs"], fused=dec.get("fused_qkv_calls", 0),
                   decode_ms=dec["compute_ms"], qkv_ms=dec["qkv_ms"])
    return signature, metrics


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("baseline", type=Path)
    p.add_argument("candidate", type=Path)
    p.add_argument("model", type=Path)
    p.add_argument("--mode", choices=("complete", "chat"), default="complete")
    p.add_argument("--rounds", type=int, default=3)
    p.add_argument("--threads", type=int, default=4)
    p.add_argument("--tokens", type=int, default=8)
    p.add_argument("--qkv", action="store_true", help="also require combined QKV on both builds")
    args = p.parse_args()
    text = sys.stdin.buffer.read(1_048_577)
    if not 0 < len(text) <= 1_048_576 or args.rounds < 1:
        p.error("provide a nonempty prompt up to 1 MiB and at least one round")
    paths = {"before": args.baseline.resolve(), "after": args.candidate.resolve()}
    if args.qkv:
        paths["before_combined"] = paths["before"]
        paths["combined"] = paths["after"]
    rows = {k: [] for k in paths}
    expected = None
    for i in range(args.rounds):
        order = list(paths)
        start = i % len(order)
        for name in order[start:] + order[:start]:
            signature, metrics = run(paths[name], args, text, name in ("combined", "before_combined"))
            if expected is None:
                expected = signature
            if signature != expected:
                raise ValueError(f"output, token, score or batch mismatch for {name} in round {i}")
            rows[name].append(metrics)
        if args.qkv:
            for default, enabled in (("before", "before_combined"), ("after", "combined")):
                one, combined = rows[default][-1], rows[enabled][-1]
                if (one["fused"] or not combined["fused"]
                        or one["jobs"] - combined["jobs"] != 2 * combined["fused"]):
                    raise ValueError(f"{enabled} did not save two dispatches per eligible triple")
    medians = {k: {field: statistics.median(r[field] for r in runs) for field in runs[0]}
               for k, runs in rows.items()}
    print(json.dumps(dict(model=expected[0], prompt_sha256=hashlib.sha256(text).hexdigest(),
                          mode=args.mode, threads=args.threads, generated=len(expected[2]),
                          prompt_tokens=len(json.loads(expected[1])), parity=True,
                          binaries={k: hashlib.sha256(v.read_bytes()).hexdigest() for k, v in paths.items()},
                          medians=medians, trials=rows), allow_nan=False))


if __name__ == "__main__":
    main()
