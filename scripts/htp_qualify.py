"""Audit a pinned Phase 67 SmolLM2 evidence bundle. Never enable routing."""
import argparse
from functools import lru_cache
import hashlib
import json
import math
from pathlib import Path
import re
import struct
import sys

import htp_calibration as cal
from htp_calibration import check

LENGTHS = (127, 128, 129)
MODES = ("compare", "compare128", "decode", "decode128")
STATE_FIELDS = ("top1", "top2", "score", "second", "logits_hash", "delta_hash", "kv_hash",
                "kv_max_error", "kv_plane")
SMOL = "2e8040ceae7815abe0dcb3540b9995eaa1fa0d2ca9e797d0a635ae4433c68c2d"
VOCAB = 49152


def unique(pairs):
    obj = dict(pairs)
    check(len(obj) == len(pairs), "duplicate field")
    return obj


def load(path):
    return json.loads(path.read_bytes(), object_pairs_hook=unique)


def artifacts(root, digest):
    manifest = root / "manifest.json"
    check(cal.sha(manifest) == digest, "untrusted manifest digest")
    m = load(manifest)
    check(type(m["version"]) is int and m["version"] == 1 and all(type(m[k]) is str and m[k].strip()
          for k in ("device", "driver", "runtime", "precision")), "missing build identity")
    files = m["sha256"]
    check(files["smol.gguf"] == SMOL, "expected the verified SmolLM2 checkpoint")
    required = ["source.safetensors", "smol.gguf", "tokenizer.json", "ids.json", "ml2-htp", "ml2",
                "ar1/prefill.json", "ar1/input_list.txt"]
    required += [f"ar1/{key}-{i}.raw" for key in ("tokens", "position", "mask", "past")
                 for i in range(len(cal.POINTS))]
    for ar in ("ar1", "ar128"):
        required += [f"{ar}/{name}" for name in ("model.onnx", "model.bin", "compile.json")]
    for n in LENGTHS:
        required += [f"{n}/{mode}.{ext}" for mode in ("cpu", *MODES) for ext in ("out", "err")]
    for name in required:
        path = root/name
        check(path.stat().st_size > 0 and cal.sha(path) == files[name], f"digest mismatch {name}")
    check(m["gguf_source_sha256"] == files["source.safetensors"]
          and m["gguf_tokenizer_sha256"] == files["tokenizer.json"], "GGUF lineage mismatch")
    for name in ("model.bin", "model.onnx"):
        check(files["ar1/"+name] != files["ar128/"+name], f"duplicate graphs {name}")
    ids = cal.document(root/"ids.json")
    packed = struct.pack("<8192I", *ids)
    ids_hash = hashlib.sha256(packed).hexdigest()
    for ar in ("ar1", "ar128"):
        record = load(root/ar/"compile.json")
        check(record["source_sha256"] == files["source.safetensors"]
              and record["tokenizer_sha256"] == files["tokenizer.json"]
              and record["model_sha256"] == files[f"{ar}/model.onnx"]
              and record["context_sha256"] == files[f"{ar}/model.bin"]
              and record["ids_sha256"] == ids_hash and type(record["ar"]) is int
              and record["ar"] == int(ar[2:])
              and record["precision"] == m["precision"] and record["graph"].strip()
              and record["context"] == cal.N and record.get("snapshot_model") is None
              and record["calibration_source"] == "document", f"{ar} source or calibration mismatch")
        if ar == "ar1":
            cal.verify_compile(record)
        else:
            offsets = record["calibration_positions"]
            check(offsets and offsets == sorted(set(offsets)) and offsets[0] == 0
                  and offsets[-1] == cal.N-128 and all(type(i) is int and i % 128 == 0 for i in offsets),
                  "partial AR128 calibration")
    cal.verify_manifest(load(root/"ar1/prefill.json"), files["ar1/model.onnx"], ids)
    lines = (root/"ar1/input_list.txt").read_text().splitlines()
    for i, (pos, line) in enumerate(zip(cal.POINTS, lines, strict=True)):
        cal.check_feed(root/"ar1", i, pos, ids[pos], line)
    return m, packed


def cpu_reference(path, n, calibration):
    stderr = (path/"cpu.err").read_text(encoding="utf8")
    check(re.findall(r"^load_ms=[\d.]+ sha256=(\S+)$", stderr, re.M) == [SMOL], "CPU checkpoint")
    prompt, = re.findall(r"^prompt_ids=(.+)$", stderr, re.M)
    stops, = re.findall(r"^stop_ids=(.+)$", stderr, re.M)
    stops = json.loads(stops)
    check(isinstance(stops, list) and stops and all(type(i) is int and 0 <= i < VOCAB for i in stops),
          "missing CPU stop IDs")
    ids = json.loads(prompt)
    check(len(ids) == n and all(type(i) is int and 0 <= i < VOCAB for i in ids)
          and struct.pack(f"<{n}I", *ids) not in calibration, "bad or calibration prompt")
    scores = []
    for i, line in enumerate((path/"cpu.out").read_text().splitlines()):
        index, top, second, score, margin, forced, target, digest = line.split()
        check(int(index) == i and top == forced and float(score) == float(target)
              and abs(float(score)) <= 3.403e38 and 0 <= float(margin) < math.inf
              and 0 <= int(top) < VOCAB and 0 <= int(second) < VOCAB and int(top) != int(second)
              and int(top) not in stops
              and re.fullmatch("[0-9a-f]{16}", digest), "invalid CPU greedy replay")
        ids.append(int(top))
        scores.append(float(score))
    check(2 <= len(scores) <= 1024, "need at least two predictions to exercise decode")
    return ids, scores


@lru_cache(maxsize=2048)
def mask_hash(position, blocked):
    # FNV-1a over the little-endian dequantized AR1 mask, including the current lane.
    data = bytes(4 * position) + struct.pack("<f", blocked) * (cal.N-position-1) + bytes(4)
    h = 14695981039346656037
    for byte in data:
        h = ((h ^ byte) * 1099511628211) & 0xffffffffffffffff
    return f"{h:016x}"


def fields(line):
    return unique([item.split("=", 1) for item in line.split()])


def parse_step(line, ids, i, n, bulk, replay):
    row = fields(line)
    ar = 128 if i < bulk else 1
    wanted = dict(htp_step=i, input=ids[i], visible=i+1, ar=ar, call_position=i-i % ar)
    check(all(int(row[k]) == v for k, v in wanted.items()), f"position or token {i}")
    first, second = int(row["top1"]), int(row["top2"])
    score, runner, gap, blocked, error = (float(row[k]) for k in
                                         ("score", "second", "margin", "blocked_mask", "kv_max_error"))
    check(0 <= first < VOCAB and 0 <= second < VOCAB and first != second
          and abs(score) <= 3.403e38 and abs(runner) <= 3.403e38 and score >= runner
          and math.isclose(score-runner, gap, rel_tol=1e-6, abs_tol=1e-6), f"logits {i}")
    check(0 <= error < math.inf and 0 <= int(row["kv_plane"]) < 60
          and int(row["kv_clipped"]) == 0, f"KV clipping or transfer {i}")
    for name in ("logits_hash", "delta_hash", "kv_hash"):
        check(re.fullmatch("[0-9a-f]{16}", row[name]) and int(row[name], 16), f"missing {name} at {i}")
    if ar == 128:
        check(row["mask"] == "internal" and blocked == 0 and row["mask_hash"] == "0"*16,
              f"internal mask metadata {i}")
    else:
        check(row["mask"] == "external" and -3.4028234663852886e38 <= blocked < 0
              and struct.unpack("<f", struct.pack("<f", blocked))[0] < 0
              and row["mask_hash"] == mask_hash(i, blocked), f"causal mask {i}")
    expected = replay and i >= n-1
    keys = {"expected", "expected_score", "match", "gap"}
    check(keys.intersection(row) == (keys if expected else set()), f"teacher fields {i}")
    if expected:
        target = float(row["expected_score"])
        check(int(row["expected"]) == ids[i+1] and int(row["match"]) == int(first == ids[i+1])
              and math.isfinite(target) and target <= score
              and math.isclose(score-target, float(row["gap"]), rel_tol=1e-6, abs_tol=1e-6)
              and (first != ids[i+1] or score == target), f"teacher history {i}")
    return row


def timing(lines, n, bulk, chunked, replay, count):
    rows = [fields(s) for s in lines if s.startswith("htp_call=")]
    expected = [(pos, 128) for pos in range(0, bulk, 128)] + [(pos, 1) for pos in range(bulk, n+count-1)]
    check([(int(r["htp_call"]), int(r["ar"])) for r in rows] == expected, "graph call schedule")
    check(all(0 < int(r[k]) <= 512 << 20 for r in rows for k in ("input_bytes", "output_bytes")),
          "invalid transfer sizes")
    graph_bytes = {}
    for r in rows:
        ar = str(int(r["ar"]))
        sizes = dict(input=int(r["input_bytes"]), output=int(r["output_bytes"]))
        check(graph_bytes.setdefault(ar, sizes) == sizes, "tensor sizes changed within graph")
    sizes = [s for s in lines if s.startswith("htp_prefill128_calls=")]
    check(sizes == ([f"htp_prefill128_calls={n//128} ar1_tail={n%128}"] if chunked else []),
          "prefill chunk or tail count")
    end, = [fields(s) for s in lines if s.startswith("backend=")]
    check(end["backend"] == "QNN_HTP" and int(end["prompt_tokens"]) == n
          and int(end["generated"]) == (0 if replay else count)
          and end["ended"] == "0" and int(end["replay"]) == int(replay), "backend or output count")
    times = {k: float(end[k]) for k in
             ("setup_ms", "ttft_ms", "switch_ms", "execute_ms", "elapsed_ms", "total_ms")}
    calls = [float(r["execute_ms"]) for r in rows]
    prefill_calls = len(calls) - count + 1
    check(all(0 < v < math.inf for v in calls)
          and all(0 <= v < math.inf for v in times.values()) and times["setup_ms"] > 0
          and 0 < times["ttft_ms"] <= times["elapsed_ms"]
          and bool(times["switch_ms"]) == bool(bulk)
          and times["setup_ms"] + times["elapsed_ms"] <= times["total_ms"] + .000002
          and times["switch_ms"] + times["execute_ms"] <= times["elapsed_ms"] + .000002
          and times["switch_ms"] + math.fsum(calls[:prefill_calls]) <= times["ttft_ms"] + .000002
          and times["ttft_ms"] + math.fsum(calls[prefill_calls:]) <= times["elapsed_ms"] + .000002
          and math.isclose(math.fsum(calls), times["execute_ms"], abs_tol=.000002), "timing mismatch")
    return dict(**times, calls=len(rows), graph_bytes=graph_bytes,
                tensor_bytes=sum(int(r["input_bytes"])+int(r["output_bytes"])
                                                           for r in rows))


def analyze(path, mode, n, ids, scores, result, exclusions):
    replay, chunked = mode.startswith("compare"), mode.endswith("128")
    bulk = n//128*128 if chunked else 0
    stdout = (path/f"{mode}.out").read_text().splitlines()
    stderr = (path/f"{mode}.err").read_text(encoding="utf8").splitlines()
    check(not any(line.startswith("ml2-htp:") for line in stderr), "native execution error")
    stats = result[mode] = timing(stderr, n, bulk, chunked, replay, len(scores))
    source = stdout if replay else stderr
    lines = [line for line in source if line.startswith("htp_step=")]
    check(len(lines) == len(ids)-1, "incomplete trace")
    rows = [parse_step(line, ids, i, n, bulk, replay) for i, line in enumerate(lines)]
    masks = {struct.pack("<f", float(r["blocked_mask"])) for r in rows if r["mask"] == "external"}
    check(len(masks) == 1, "external mask encoding changed")
    mismatches = [i for i, row in enumerate(rows[n-1:]) if int(row["top1"]) != ids[n+i]]
    if replay:
        check(stdout == lines + [f"compared={len(scores)} mismatches={len(mismatches)} "
                                  f"first_mismatch={mismatches[0] if mismatches else -1}"],
              "comparison summary mismatch")
    else:
        check([int(i) for i in " ".join(stdout).split()] == [int(r["top1"]) for r in rows[n-1:]],
              "decode output mismatch")
    if mismatches:
        exclusions.append(f"{n}/{mode} CPU prediction mismatch at {mismatches[0]}")
    stats.update(cpu_mismatches=len(mismatches), max_kv_error=max(float(r["kv_max_error"]) for r in rows),
                 max_cpu_score_delta=max(abs(float(r["score"])-v) for r, v in zip(rows[n-1:], scores)))
    return rows


def audit(root, digest, result):
    m, calibration = artifacts(root, digest)
    result.update(identity={k: m[k] for k in ("device", "driver", "runtime", "precision")}, cases={})
    exclusions = result["exclusions"]
    graph_bytes = {}
    ar1_mask = None
    prefixes = {}
    result["shared_prompt_steps_checked"] = 0
    for n in LENGTHS:
        path = root/str(n)
        ids, scores = cpu_reference(path, n, calibration)
        case = result["cases"][n] = {}
        reference = None
        for mode in MODES:
            try:
                rows = analyze(path, mode, n, ids, scores, case, exclusions)
            except (KeyError, ValueError) as exc:
                exclusions.append(f"{n}/{mode} {exc}")
                continue
            # The bundle pins one context per graph across all four modes
            # and all prompt lengths. A local timing check alone misses a
            # coherent substitution of every tensor size in one capture.
            for ar, sizes in case[mode]["graph_bytes"].items():
                if graph_bytes.setdefault(ar, sizes) != sizes:
                    exclusions.append(f"{n}/{mode} AR{ar} tensor sizes differ across captures")
            # AR128 masks are internal. The pinned AR1 graph must use the
            # same effective float even at positions with unrelated histories.
            external = next(r for r in rows if r["mask"] == "external")
            blocked = struct.pack("<f", float(external["blocked_mask"]))
            if ar1_mask is None:
                ar1_mask = blocked
            elif blocked != ar1_mask:
                exclusions.append(f"{n}/{mode} AR1 mask differs across captures")
            if mode == "compare":
                reference = rows
                # Only identical prompt histories are comparable. Use the
                # AR1 baseline here, then compare each AR128 run to it below.
                parent = 0
                for i, row in enumerate(rows[:n]):
                    key = (parent, ids[i])
                    state = tuple(row[k] for k in STATE_FIELDS)
                    if key in prefixes:
                        parent, expected = prefixes[key]
                        result["shared_prompt_steps_checked"] += 1
                        if expected != state:
                            exclusions.append(f"{n}/{mode} shared prompt state differs at {i}")
                            break
                    else:
                        parent = len(prefixes) + 1
                        prefixes[key] = (parent, state)
            elif reference:
                if any(r["mask"] == "external" and r["mask_hash"] != base["mask_hash"]
                       for r, base in zip(rows, reference)):
                    exclusions.append(f"{n}/{mode} external masks differ")
                for key in STATE_FIELDS:
                    bad = next((i for i, (r, s) in enumerate(zip(reference, rows)) if r[key] != s[key]), None)
                    if bad is not None:
                        exclusions.append(f"{n}/{mode} {key} differs at {bad}")


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("bundle", type=Path)
    p.add_argument("--manifest-sha256", required=True)
    a = p.parse_args(argv)
    result = dict(manifest_sha256=a.manifest_sha256, automatic_routing=False, hardware_qualified=False,
                  exclusions=[], pending=["source conversion provenance review", "internal AR128 mask verification",
                                          "physical device and sustained performance verification"])
    try:
        audit(a.bundle, a.manifest_sha256, result)
    except (OSError, ValueError, KeyError, TypeError, AttributeError, OverflowError, struct.error) as exc:
        result["exclusions"].append(str(exc))
    result["evidence_consistent"] = not result["exclusions"]
    print(json.dumps(result, indent=2, allow_nan=False))
    return int(not result["evidence_consistent"])


if __name__ == "__main__":
    sys.exit(main())
