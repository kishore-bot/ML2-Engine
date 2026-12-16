"""Compare saved and current CPU builds with rotated process order."""
import argparse
import json
import statistics
from compare import run

p = argparse.ArgumentParser(description=__doc__)
p.add_argument("model")
p.add_argument("--ml2", default="target/release/ml2")
p.add_argument("--baseline")
p.add_argument("--ggml-repack", action="store_true", help="compare compatible ML2 only against the reference")
p.add_argument("--reference", required=True)
p.add_argument("--batch", required=True, type=int)
p.add_argument("--runs", default=4, type=int)
a = p.parse_args()
a.tokens, a.threads, a.context, a.prompt = 16, 2, 256, "The board voted to"
if a.runs < 1:
    p.error("runs must be positive")
if not a.ggml_repack and not a.baseline:
    p.error("supply the previous release with --baseline")
order = ([] if a.ggml_repack else ["prior-both"]) + ["both", "graph", "llama.cpp"]
rows = {k: [] for k in order}
for i in range(a.runs):
    for name in order:
        a.graph_spin = 4096 if name == "graph" else 0
        rows[name].append(run(a, "both" if name == "graph" else name))
    order = order[1:] + order[:1]
same = len({tuple(r[k] for k in ("sha256", "generated", "prompt_tokens", "ended"))
            for trials in rows.values() for r in trials}) == 1
summary = {k: {m: statistics.median(t[m] for t in v)
               for m in ("after_first_tps", "ttft_ms", "wall_ms", "cpu_ms", "voluntary_switches")}
           for k, v in rows.items()}
a.graph_spin = {"graph": 4096, "both": 0}
print(json.dumps(dict(settings=vars(a), parity=same, medians=summary, runs=rows), indent=2))
if not same:
    raise SystemExit("output mismatch")
