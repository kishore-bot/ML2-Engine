"""Compare identical kernels across compiler profiles with separate score audits."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import statistics
import subprocess
import compare


def digest(path):
    with path.open("rb") as src:
        return hashlib.file_digest(src, "sha256").hexdigest()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("directory", type=Path)
    p.add_argument("model", type=Path)
    p.add_argument("--baseline", required=True, type=Path)
    p.add_argument("--reference", required=True, type=Path)
    p.add_argument("--batch", type=int, default=32)
    p.add_argument("--threads", type=int, default=2)
    p.add_argument("--runs", type=int, default=5)
    p.add_argument("--tokens", type=int, default=16)
    args = p.parse_args()
    if args.runs < 1:
        p.error("positive runs required")
    args.context = 256
    args.prompt = "The board voted to"
    variants = {"previous": args.baseline}
    variants.update({name: args.directory / name for name in ("release", "thin", "fat", "pgo")})
    variants["spin256"] = variants["release"]
    variants["llama.cpp"] = args.reference
    names = list(variants)
    checks = {}
    rows = []
    for trial in range(args.runs):
        start = trial * 3 % len(names)
        for name in names[start:] + names[:start]:
            args.ml2 = variants[name]
            args.spin = 256 if name == "spin256" else 0
            row = compare.run(args, "llama.cpp" if name == "llama.cpp" else "both")
            rows.append(dict(row, engine=name, trial=trial))
    for name, binary in variants.items():
        if name == "llama.cpp":
            continue
        env = {k: v for k, v in os.environ.items() if not k.startswith("ML2_")}
        env.update(ML2_PROFILE="1", ML2_SPLIT_DECODE="1", ML2_MULTI_TOKEN="1",
                   ML2_BATCH=str(args.batch), ML2_SPIN="256" if name == "spin256" else "0")
        profile = subprocess.run([binary, args.model, "complete", args.prompt, str(args.tokens),
                                  str(args.threads), str(args.context)], env=env, check=True,
                                 capture_output=True)
        log = profile.stderr.decode()
        scores = re.findall(r"logits_hash: (\d+)", log)
        if len(scores) != 2:
            raise ValueError("missing score hashes")
        checks[name] = dict(scores=scores, profile=log,
                            output=hashlib.sha256(profile.stdout.removesuffix(b"\n")).hexdigest())
    parity = (len({(r["sha256"], r["generated"], r["ended"], r["prompt_tokens"]) for r in rows}) == 1
              and all(r["generated"] == args.tokens and not r["ended"] for r in rows)
              and all(c["scores"] == checks["previous"]["scores"] and
                      c["output"] == rows[0]["sha256"] for c in checks.values()))
    metrics = ("load_ms", "wall_ms", "ttft_ms", "after_first_tps", "peak_kib", "cpu_ms", "voluntary_switches")
    medians = {n: {k: statistics.median(r[k] for r in rows if r["engine"] == n)
                   for k in metrics} for n in names}
    print(json.dumps(dict(model=args.model.name, model_sha256=digest(args.model), prompt=args.prompt,
                          batch=args.batch, threads=args.threads, tokens=args.tokens, parity=parity,
                          builds={k: digest(v) for k, v in variants.items()}, medians=medians,
                          audits=checks, trials=rows), indent=2))
    if not parity:
        raise SystemExit("Parity failure, exclude these runs")


if __name__ == "__main__":
    main()
