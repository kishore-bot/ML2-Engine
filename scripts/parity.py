"""Check visible greedy parity with the optimized reference without disabling repacking."""
import argparse
import json
from compare import run

p = argparse.ArgumentParser(description=__doc__)
p.add_argument("model")
p.add_argument("--ml2", default="target/release/ml2")
p.add_argument("--reference", required=True)
p.add_argument("--legacy-reference", action="store_true")
a = p.parse_args()
a.tokens, a.threads, a.context = 16, 2, 256
a.ggml_repack = True
results = []
for a.prompt in ["The board voted to", "The capital city of France is",
                 "The board reviewed the financial report and the mayor requested another meeting. The board voted to"]:
    for a.batch in [1, 2, 3, 4, 8, 32]:
        ours, reference = run(a, "both"), run(a, "llama.cpp")
        parity = all(ours[k] == reference[k] for k in ("sha256", "generated", "prompt_tokens", "ended"))
        results.append(dict(prompt=a.prompt, batch=a.batch, parity=parity, ours=ours, reference=reference))
print(json.dumps(results, indent=2))
if not all(r["parity"] for r in results):
    raise SystemExit("Numerical parity mismatch. Inspect the failed cases.")
