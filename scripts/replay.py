"""Compare two ML2 CPU configurations on exactly the same token history."""
import argparse
import json
import os
import re
import subprocess
import sys


def parse(stdout, stderr, *, details=False):
    layers, steps = {}, []
    for line in stderr.splitlines():
        if line.startswith("layer="):
            fields = dict(x.split("=", 1) for x in line.split())
            key = fields["layer"] + "/" + fields["stage"]
            # A prefill can contain multiple batches. Keep the last row only.
            if key == "0/input":
                layers = {}
            layers[key] = (dict(hash=fields["hash"], n=int(fields["n"]), rms=float(fields["rms"]))
                           if details else fields["hash"])
        elif line.startswith("head_id="):
            head = dict(x.split("=", 1) for x in line.split())
            if not layers:
                raise ValueError("missing layer trace")
            steps.append(dict(layers=layers, head=int(head["head_id"]),
                              head_delta=float(head["delta"])))
            layers = {}
    rows = stdout.splitlines()
    if not rows or len(rows) != len(steps):
        raise ValueError("incomplete projection trace")
    for i, (row, step) in enumerate(zip(rows, steps)):
        index, best, second, score, margin, forced, target, digest = row.split()
        if int(index) != i or int(best) != step.pop("head"):
            raise ValueError("inconsistent projection trace")
        step.update(best=int(best), second=int(second), margin=float(margin),
                    score=float(score), forced=int(forced), target=float(target), hash=digest)
    ids = json.loads(re.search(r"(?m)^prompt_ids=(.+)$", stderr)[1])
    model = re.search(r"sha256=([0-9a-f]{64})", stderr)[1]
    return model, ids, steps


def compare(left, right):
    model, ids, a = left
    b = right[2]
    if (model, ids) != right[:2] or len(a) != len(b):
        raise ValueError("different checkpoint, prompt IDs or step count")
    first = None
    for i, (x, y) in enumerate(zip(a, b)):
        if x["best"] != x["forced"] or x["best"] != y["forced"]:
            raise ValueError("different history")
        if x["layers"].keys() != y["layers"].keys():
            raise ValueError("incompatible layer trace")
        for key, value in x.pop("layers").items():
            if value != y["layers"][key] and first is None:
                first = dict(step=i, layer_stage=key)
        y.pop("layers")
    return dict(model=model, prompt_tokens=len(ids), steps=len(a), first_activation=first,
                score_mismatches=sum(x["hash"] != y["hash"] for x, y in zip(a, b)),
                token_mismatches=sum(x["best"] != y["best"] for x, y in zip(a, b)),
                reference=a, candidate=b)


def llama(a, baseline):
    _, ids, steps = baseline
    teacher = [s["best"] for s in steps]
    payload = [len(ids), len(steps), *ids, *teacher]
    cmd = [a.llama, a.model, str(a.batch), str(a.threads), str(a.context)]
    proc = subprocess.run(cmd, input=" ".join(map(str, payload)), capture_output=True,
                          timeout=1800, text=True, errors="replace", check=True)
    rows = []
    for i, line in enumerate(proc.stdout.splitlines()):
        index, best, second, score, margin, forced, target = line.split()
        if int(index) != i or int(forced) != teacher[i]:
            raise ValueError("llama.cpp replay changed history")
        rows.append(dict(best=int(best), second=int(second), score=float(score),
                         margin=float(margin), target=float(target)))
    if len(rows) != len(teacher):
        raise ValueError("incomplete llama.cpp replay")
    return rows


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("ml2")
    p.add_argument("model")
    p.add_argument("--candidate")
    p.add_argument("--llama", help="optional llama-replay binary")
    p.add_argument("--batch", type=int, default=32)
    p.add_argument("--threads", type=int, default=2)
    p.add_argument("--tokens", type=int, default=8)
    p.add_argument("--context", type=int, default=8192)
    p.add_argument("--mode", choices=["complete", "chat"], default="complete")
    p.add_argument("--set", action="append", default=[], help="candidate ML2_KEY=value")
    p.add_argument("--require-exact", action="store_true")
    a = p.parse_args()
    doc = sys.stdin.buffer.read(1048577)
    if not 0 < len(doc) <= 1048576:
        p.error("provide 1 byte to 1 MiB on stdin")
    if not 1 <= a.tokens <= 1024:
        p.error("replay supports 1..1024 steps")

    def run(binary, batch, teacher=None):
        env = {k: v for k, v in os.environ.items() if not k.startswith("ML2_")}
        if teacher:
            for arg in a.set:
                key, sep, value = arg.partition("=")
                if not sep or not re.fullmatch("ML2_[A-Z0-9_]+", key):
                    p.error("expected ML2_KEY=value")
                env[key] = value
            env["ML2_FORCE_IDS"] = ",".join(str(x["best"]) for x in teacher)
        env.update(ML2_BATCH=str(batch), ML2_REPLAY="1", ML2_TRACE_LAYERS="1",
                   ML2_BACKEND="cpu", ML2_MEMORY_POLICY="capacity")
        cmd = [binary, a.model, a.mode, "@stdin", str(len(teacher) if teacher else a.tokens),
               str(a.threads), str(a.context)]
        out = subprocess.run(cmd, input=doc, capture_output=True, env=env, timeout=1800)
        if out.returncode:
            raise RuntimeError(out.stderr.decode(errors="replace").splitlines()[-1:] or out.returncode)
        return parse(out.stdout.decode(), out.stderr.decode())

    baseline = run(a.ml2, 1)
    result = compare(baseline, run(a.candidate or a.ml2, a.batch, baseline[2]))
    if a.llama:
        rows = llama(a, baseline)
        result["llama"] = rows
        diffs = [i for i, (x, y) in enumerate(zip(result["candidate"], rows))
                 if x["best"] != y["best"]]
        result["llama_different_steps"] = diffs
        result["llama_max_target_delta"] = max(abs(x["target"] - y["target"])
            for x, y in zip(result["candidate"], rows))
    result.update(batch=a.batch, threads=a.threads, overrides=a.set)
    print(json.dumps(result, allow_nan=False, indent=2))
    if a.require_exact and (result["first_activation"] or result["score_mismatches"]):
        sys.exit(1)


if __name__ == "__main__":
    main()
