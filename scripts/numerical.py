"""Phase 60. Compare ML2 to independent llama.cpp greedy histories on the ARM57 memo."""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import re
import subprocess
import sys

from replay import parse

META = Path(__file__).resolve().parents[1] / "docs/measurements/arm57/run/meta.json"
STAGES = {"attn_norm": "mixer_norm", "model.layers.{}.operator_norm": "mixer_norm",
          "ffn_swiglu": "swiglu", "ffn_norm": "ffn_norm",
          "model.layers.{}.conv.in_proj": "conv_input", "ffn_inp": "mixer", "l_out": "ffn"}
FIRST = {"inp_embd": "0/input", "blk.0.attn_q.weight": "0/query",
         "blk.0.attn_k.weight": "0/key", "blk.0.attn_v.weight": "0/value"}


def fields(text):
    out = {}
    for key in ("prompt_ids", "bos", "stop_ids", "native_ids"):
        values = re.findall(rf"^{key}=(.+)$", text, re.M)
        if len(values) == 1:
            out[key] = json.loads(values[0])
        elif values or key != "native_ids":
            raise ValueError(f"missing or duplicate {key}")
    if not out["prompt_ids"] or not out["stop_ids"]:
        raise ValueError("empty prompt or stop set")
    if out["bos"] != -1 and out["prompt_ids"][0] != out["bos"]:
        raise ValueError("missing automatic BOS")
    return out


def reference(text, limit):
    info = fields(text)
    rows, layers = [], {}
    for line in text.splitlines():
        if line.startswith("tensor "):
            _, i, name, width, digest, rms = line.split()
            if int(i) != len(rows):
                raise ValueError("reference tensor outside step")
            if name in FIRST:
                key = FIRST[name]
            else:
                stage, index = name.rsplit("-", 1)
                key = index + "/" + STAGES[stage]
            # Match ML2's final prompt microbatch and subsequent decode rows.
            if key == "0/input":
                layers = {}
            if key in layers:
                raise ValueError("duplicate reference activation")
            layers[key] = dict(hash=digest.zfill(16), n=int(width), rms=float(rms))
        elif line[:1].isdigit():
            i, best, second, score, margin, forced, target, digest = line.split()
            if int(i) != len(rows) or best != forced or score != target:
                raise ValueError("invalid reference teacher")
            rows.append(dict(best=int(best), second=int(second), score=float(score),
                             margin=float(margin), hash=digest.zfill(16), layers=layers))
            layers = {}
        elif not line.startswith(("prompt_ids=", "native_ids=", "stop_ids=", "bos=")):
            raise ValueError("unknown reference record")
    stops = info["stop_ids"]
    if (layers or not 1 <= len(rows) <= limit or any(r["best"] in stops for r in rows[:-1])
            or (len(rows) < limit and rows[-1]["best"] not in stops)):
        raise ValueError("incomplete reference or teacher after EOG")
    return info, rows


def compare(info, teacher, stdout, stderr, expected):
    model, ids, candidate = parse(stdout, stderr, details=True)
    observed = fields(stderr)
    if model != expected or len(teacher) != len(candidate):
        raise ValueError("checkpoint or replay length mismatch")
    for key in observed:
        if observed[key] != info[key]:
            raise ValueError(f"{key} mismatch before numerical comparison")
    first = None
    scores, choices, steps = [], [], []
    for i, (ref, got) in enumerate(zip(teacher, candidate)):
        if ref["best"] != got["forced"]:
            raise ValueError("changed teacher history")
        a, b = ref["layers"], got["layers"]
        required = {key for key in b if key.endswith(("/input", "/mixer_norm", "/ffn",
                                                       "/conv_input", "/query", "/key", "/value"))}
        if not {"0/input", "0/mixer_norm", "0/ffn"} <= required <= a.keys() <= b.keys():
            raise ValueError("incomplete or incompatible tensor trace")
        for key in b:
            if key not in a:
                continue
            if a[key]["n"] != b[key]["n"] or not all(
                    math.isfinite(t[key]["rms"]) for t in (a, b)):
                raise ValueError("invalid activation")
            if first is None and a[key]["hash"] != b[key]["hash"]:
                first = dict(step=i, stage=key, reference=a[key], ml2=b[key])
        for r in (ref, got):
            if (r["best"] == r["second"] or r["margin"] < 0 or
                    not math.isfinite(r["margin"]) or not math.isfinite(r["score"]) or
                    not re.fullmatch("[0-9a-f]{16}", r["hash"])):
                raise ValueError("invalid prediction")
        if not math.isfinite(got["target"]) or not math.isfinite(got["head_delta"]):
            raise ValueError("invalid target or head projection")
        if ref["hash"] != got["hash"]:
            scores.append(i)
        if ref["best"] != got["best"]:
            choices.append(i)
        keys = ("best", "second", "score", "margin", "hash")
        steps.append(dict(step=i, reference={k: ref[k] for k in keys},
                          ml2={k: got[k] for k in keys}, teacher_id=got["forced"],
                          teacher_score_delta=got["target"] - ref["score"],
                          winner_packed_minus_scalar64=got["head_delta"]))
    return dict(checkpoint=model, prompt_tokens=len(ids), first_activation=first,
                first_score=scores[0] if scores else None,
                first_prediction=choices[0] if choices else None,
                score_mismatches=len(scores), prediction_mismatches=len(choices),
                exact=not (first or scores or choices), steps=steps)


def run(command, prompt, **settings):
    env = {k: v for k, v in os.environ.items() if not k.startswith("ML2_")}
    env.update(settings)
    p = subprocess.run(list(map(str, command)), env=env, capture_output=True, input=prompt,
                       timeout=1800)
    if p.returncode:
        raise RuntimeError(f"{command[0]} exited {p.returncode}: " +
                           p.stderr.decode(errors="replace")[-400:])
    return p.stdout.decode(), p.stderr.decode(errors="replace")


def fixture(args, meta, model, mode):
    path = getattr(args, model)
    expected = meta["hashes"][model + ".gguf"]
    with open(path, "rb") as f:
        if hashlib.file_digest(f, "sha256").hexdigest() != expected:
            raise ValueError(f"wrong {model} checkpoint")
    text, limit = meta["cases"]["memo"]
    prompt = text.encode()
    template = "qwen-chat" if (model, mode) == ("qwen", "chat") else mode
    cmd = [args.reference, path, meta["batch"], meta["threads"], meta["context"], template, limit]
    raw, _ = run(cmd, prompt, ML2_REFERENCE_LAYERS="1")
    info, teacher = reference(raw, limit)
    if mode == "chat" and not info.get("native_ids"):
        raise ValueError("missing native chat template")
    ids = ",".join(str(s["best"]) for s in teacher)
    results = []
    for cpu in args.cpu:
        threads, batch = map(int, cpu.split(":"))
        out, err = run([args.ml2, path, mode, "@stdin", len(teacher), threads, meta["context"]],
                       prompt, ML2_REPLAY="1", ML2_TRACE_LAYERS="1", ML2_FORCE_IDS=ids,
                       ML2_BACKEND="cpu", ML2_MEMORY_POLICY="capacity", ML2_BATCH=str(batch),
                       ML2_MULTI_TOKEN="1", ML2_SPLIT_DECODE="1")
        result = compare(info, teacher, out, err, expected)
        result.update(threads=threads, batch=batch)
        results.append(result)
    return dict(model=model, mode=mode, template=template, **info, results=results)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("ml2", "reference", "smol", "lfm", "qwen"):
        p.add_argument(key)
    p.add_argument("--cpu", nargs="+", choices=["1:1", "1:32", "4:1", "4:32"], default=["4:32"])
    p.add_argument("--mode", choices=["complete", "chat", "both"], default="both")
    args = p.parse_args()
    meta = json.loads(META.read_text(encoding="utf-8"))
    modes = ["complete", "chat"] if args.mode == "both" else [args.mode]
    report = dict(schema_version=1, prompt_sha256=hashlib.sha256(
        meta["cases"]["memo"][0].encode()).hexdigest(), context=meta["context"],
        reference_threads=meta["threads"], reference_batch=meta["batch"], cases=[])
    for model in ("smol", "lfm", "qwen"):
        for mode in modes:
            case = fixture(args, meta, model, mode)
            report["cases"].append(case)
            for r in case["results"]:
                print(model, mode, r["threads"], r["batch"], r["first_prediction"],
                      file=sys.stderr, flush=True)
    report["promotion_allowed"] = all(
        r["exact"] for case in report["cases"] for r in case["results"])
    print(json.dumps(report, indent=2, allow_nan=False))
    return 0 if report["promotion_allowed"] else 1


if __name__ == "__main__":
    sys.exit(main())
