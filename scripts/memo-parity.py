"""Free-running memo regression against the fixed CPU llama.cpp wrapper."""
import argparse
import json
import runpy
from pathlib import Path

from compare import run


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("ml2")
    p.add_argument("reference")
    p.add_argument("smol")
    p.add_argument("lfm")
    p.add_argument("--legacy-reference", action="store_true")
    a = p.parse_args()
    docs = runpy.run_path(str(Path(__file__).with_name("optimization-smoke.py")))
    a.tokens, a.threads, a.context, a.batch = 32, 2, 256, 32
    rows = []
    for model in ("smol", "lfm"):
        a.model = getattr(a, model)
        for case in ("MEMO", "MEMO_TWO"):
            a.prompt = docs[case]
            reference = run(a, "llama.cpp")
            for a.ggml_repack in (False, True):
                candidate = run(a, "both")
                matched = all(candidate[k] == reference[k] for k in
                              ("sha256", "prompt_tokens", "generated", "ended"))
                rows.append(dict(model=model, case=case, repack=a.ggml_repack, matched=matched,
                                 candidate=candidate, reference=reference))
    print(json.dumps(rows, indent=2))
    if not all(r["matched"] for r in rows if r["repack"]):
        raise SystemExit("repacked completion mismatch")


if __name__ == "__main__":
    main()
