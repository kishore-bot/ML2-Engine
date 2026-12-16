"""Compare phase-06 and current release, including a separate host-tuned configuration."""
import argparse
import hashlib
import json
from pathlib import Path
import statistics
from compare import run

p = argparse.ArgumentParser(description=__doc__)
for name in ("model", "previous", "release", "pgo", "reference"):
    p.add_argument("--" + name, type=Path, required=True)
p.add_argument("--batch", type=int, default=32)
p.add_argument("--runs", type=int, default=5)
a = p.parse_args()
a.threads, a.tokens, a.context = 2, 16, 256
a.prompt = "The board voted to"
if a.runs < 1:
    p.error("positive runs required")
variants = [("previous", a.previous, 0), ("release", a.release, 0),
            ("release-spin", a.release, 4096), ("pgo-spin", a.pgo, 4096),
            ("llama.cpp", a.reference, 0)]
rows = []
for trial in range(a.runs):
    offset = 2 * trial % len(variants)
    for name, a.ml2, a.spin in variants[offset:] + variants[:offset]:
        result = run(a, name if name == "llama.cpp" else "both")
        rows.append(dict(result, engine=name, trial=trial))
fields = ("after_first_tps", "ttft_ms", "wall_ms", "cpu_ms", "voluntary_switches", "peak_kib")
medians = {name: {key: statistics.median(r[key] for r in rows if r["engine"] == name)
                  for key in fields} for name, _, _ in variants}
parity = (len({(r["sha256"], r["prompt_tokens"]) for r in rows}) == 1
          and all(r["generated"] == a.tokens and not r["ended"] for r in rows))
def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()
print(json.dumps(dict(model=a.model.name, model_sha256=digest(a.model), prompt=a.prompt,
                      batch=a.batch, threads=a.threads, tokens=a.tokens, parity=parity,
                      builds={k:digest(v) for k,v,_ in variants}, medians=medians, trials=rows), indent=2))
if not parity:
    raise SystemExit("Output or length mismatch. Exclude this comparison.")
