"""Cold release comparison and batch stability check for the SmolLM2 checkpoint."""
import argparse
import json
import statistics
from compare import run

p = argparse.ArgumentParser(description=__doc__)
for flag in ("model", "ml2", "baseline", "reference"):
    p.add_argument("--"+flag, required=True)
p.add_argument("--runs", type=int, default=5)
a = p.parse_args()
a.threads, a.context, a.tokens = 2, 256, 16
a.prompt = "The board voted to"
if a.runs < 1:
    p.error("positive runs required")
variants = ["prior-both", "both", "panels", "llama.cpp"]
def measure(name, batch):
    a.batch = batch
    a.repack_mib = 128 if name == "panels" else 0
    r = run(a, "both" if name == "panels" else name)
    return dict(r, engine=name, batch=batch)

def signature(r):
    return r["prompt_tokens"], r["generated"], r["ended"], r["sha256"]
trials = [measure(variants[(i+j)%4], 1) for i in range(a.runs) for j in range(4)]
medians = {k:{metric:statistics.median(r[metric] for r in trials if r["engine"]==k)
              for metric in ("wall_ms","ttft_ms","after_first_tps","peak_kib")} for k in variants}
sweep = [measure(k,b) for b in [2,3,4,8,32] for k in variants]
base = signature(trials[0])
ok = all(signature(r)==base for r in trials+sweep if r["engine"]!="llama.cpp" or r["batch"]==1)
print(json.dumps(dict(prompt=a.prompt,threads=a.threads,tokens=a.tokens,medians=medians,
                      batch1_and_ml2_parity=ok,trials=trials,sweep=sweep,
                      reference_differences=[r["batch"] for r in sweep if r["engine"]=="llama.cpp"
                                             and signature(r)!=base]),indent=2))
if not ok or base[1:3]!=(16,False):
    raise SystemExit("Mismatch in controlled comparison")
