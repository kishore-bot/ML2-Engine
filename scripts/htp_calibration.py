#!/usr/bin/env python3
"""Generate or audit real SmolLM2 8K calibration with the existing ONNX exporter."""
import argparse
import hashlib
import json
import math
from pathlib import Path
import struct
import subprocess
import sys

N = 8192
POINTS = (0, 31, 2047, 2048, 4095, 4096, 6143, 6144, 7167, 7168, 8191)


def check(condition, message):
    if not condition:
        raise ValueError(message)


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def document(path):
    ids = json.loads(path.read_bytes())
    check(isinstance(ids, list) and len(ids) == N and
          all(type(i) is int and 0 <= i < 49152 for i in ids), "need 8192 unpadded SmolLM2 IDs")
    check(len(set(ids)) > 1, "constant token stream is not a document")
    return ids


def verify_manifest(report, model_hash, ids):
    check(report["context"] == report["tokens"] == N and report["quantized"] is False,
          "need full 8192-position floating-point prefill")
    check(report["model_sha256"] == model_hash and report["ids_sha256"] ==
          hashlib.sha256(struct.pack("<8192i", *ids)).hexdigest(), "model or document mismatch")
    check(tuple(r["position"] for r in report["checks"]) == POINTS, "missing boundary snapshots")
    for row in report["checks"]:
        check(row["top1_match"] is True and all(0 <= row[k] <= 0.001 for k in
              ("logits_max_abs", "kv_max_abs")), "incremental reference disagrees with prefill")


def verify_compile(record):
    check(record.get("calibration_source") == "document" and record.get("snapshot_model") is None
          and record["context"] == N and tuple(record["calibration_positions"]) == POINTS,
          "short-prefix or incomplete calibration cannot qualify the 8K graph")


def check_feed(path, i, pos, token, line):
    paths = {k: path / f"{k}-{i}.raw" for k in ("tokens", "position", "mask", "past")}
    check(sorted(line.split()) == sorted(f"{k}:={v.name}" for k, v in paths.items()),
          "unexpected quantizer input list")
    for name, value in (("tokens", token), ("position", pos)):
        check(paths[name].read_bytes() == struct.pack("<i", value), f"wrong {name}")
    check(paths["mask"].read_bytes() == bytes(4*pos) + struct.pack("<f", -100.) * (N-1-pos)
          + bytes(4), "wrong causal mask")
    # Spot-check the newest live row and first unused row in every K/V plane.
    # The generator checks full deltas and logits against the matching graph.
    width = 3 * 64 * 4
    check(paths["past"].stat().st_size == 60*(N-1)*width, "wrong KV tensor size")
    with paths["past"].open("rb") as f:
        for plane in range(60):
            f.seek((plane*(N-1) + max(0, pos-1))*width)
            if pos:
                row = struct.unpack("<192f", f.read(width))
                check(any(row) and all(map(math.isfinite, row)), "empty or nonfinite live KV row")
            if pos < N-1:
                check(f.read(width) == bytes(width), "future KV row is visible")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("model", type=Path)
    p.add_argument("ids", type=Path, help="public calibration document, never an evaluation prompt")
    p.add_argument("out", type=Path)
    p.add_argument("--model-sha256", required=True, help="trusted digest of self-contained ONNX")
    p.add_argument("--compiler", type=Path, help="trusted compile_kv.py, omit to audit existing outputs")
    p.add_argument("--compile", action="store_true", help="also run QAIRT and validate context manifest")
    a = p.parse_args()
    ids = document(a.ids)
    check(sha(a.model) == a.model_sha256, "unexpected ONNX digest")
    if a.compiler:
        check(not a.out.exists(), "use a new output directory")
        cmd = [sys.executable, "-B", str(a.compiler), str(a.model), str(a.ids), str(a.out),
               "--document-ids", "--skip-simplification"]
        subprocess.run(cmd if a.compile else cmd + ["--sample-only"], check=True)
    verify_manifest(json.loads((a.out / "prefill.json").read_bytes()), a.model_sha256, ids)
    lines = (a.out / "input_list.txt").read_text().splitlines()
    check(len(lines) == len(POINTS), "unexpected sample count")
    for i, pos in enumerate(POINTS):
        check_feed(a.out, i, pos, ids[pos], lines[i])
    if a.compile:
        record = json.loads((a.out / "compile.json").read_bytes())
        verify_compile(record)
        check(sha(a.out / "model.bin") == record["context_sha256"], "context digest mismatch")
    print(json.dumps(dict(positions=POINTS, compiled=a.compile, hardware_verified=False)))


if __name__ == "__main__":
    main()
