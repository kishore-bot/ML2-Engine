"""Run one isolated decoder process per Phase 65 variant and position."""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import re
import runpy
import shlex
import struct
import subprocess

VARIANTS = {
    # KV bits, explicit tiled attention, prefix replay
    "fp16": (16, 0, False),
    "tiled": (16, 1, False),
    "kv4": (4, 1, False),
    "kv2": (2, 1, False),
    "prefix": (16, 0, True),
}
DEFAULT_POSITIONS = (512, 2048, 7168)


def parse(data, variant, positions, budget):
    header, sep, raw = data.partition(b"\n")
    if not sep:
        raise ValueError("missing score header")
    fields = {}
    for entry in header.decode("ascii").split():
        k, v = entry.split("=", 1)
        if k in fields:
            raise ValueError("duplicate field")
        fields[k] = v if k == "digest" else int(v)
    f = fields
    if (not re.fullmatch("[0-9a-f]{64}", f["digest"])
            or f["positions"] != positions or f["vocab"] <= 0 or len(raw) != 4*f["vocab"]
            or not 1 <= f["batch"] <= 32
            or f["workspace_bytes"] + f["prefix_bytes"] > budget
            or f["tokens"] + f.get("reused_tokens", 0) != positions
            or f["new_rows"] + f["reused_rows"] != f["tokens"]
            or f["kv_bytes"] + f["convolution_bytes"] > f["workspace_bytes"]
            or f["peak_kib"] <= 0 or f["visits"] < 1
            or not 0 <= f["packed_visits"] <= f["visits"]):
        raise ValueError("incomplete run or inconsistent memory/position counters")
    bits, tiled, reuse = VARIANTS[variant]
    if (reuse != bool(f.get("reused_tokens")) or reuse != bool(f["prefix_bytes"])
            or (bits == 16 and f["packed_visits"])
            or (bits < 16 and positions >= (272 if bits == 2 else 48) and not f["packed_visits"])
            or (tiled and not f["tiled_unpack_worker_ns"])):
        raise ValueError("requested execution path was not observed")
    scores = struct.unpack(f"<{f['vocab']}f", raw)
    if not all(map(math.isfinite, scores)):
        raise ValueError("nonfinite score")
    f.update(variant=variant, scores_sha256=hashlib.sha256(raw).hexdigest(),
             top_id=max(range(len(scores)), key=scores.__getitem__))
    return f, scores


def compare(a, b):
    base, ref = a
    row, scores = b
    if any(row[k] != base[k] for k in ("digest", "vocab", "positions", "batch")):
        raise ValueError("model or batch mismatch between variants")
    delta = [abs(x-y) for x, y in zip(ref, scores, strict=True)]
    return dict(max_abs=max(delta), mean_abs=math.fsum(delta)/len(delta),
                same_top_id=row["top_id"] == base["top_id"],
                identical=row["scores_sha256"] == base["scores_sha256"])


def binary_digest(args):
    if not args.serial:
        return hashlib.sha256(Path(args.binary).read_bytes()).hexdigest()
    out = subprocess.check_output([args.adb, "-s", args.serial, "shell", "-T",
                                   shlex.join(["sha256sum", args.binary])], timeout=15)
    digest = out.decode().split()[0]
    if not re.fullmatch("[0-9a-f]{64}", digest):
        raise ValueError("invalid device executable digest")
    return digest


def measure(args, positions, variant, budget):
    bits, tile, reuse = VARIANTS[variant]
    settings = dict(ML2_KV_BITS=str(bits), ML2_ATTN_TILED=str(tile), ML2_ATTN_REUSE="1")
    command = [args.binary, args.model, str(positions), "reuse" if reuse else "cold", str(budget)]
    if args.serial:
        guard = runpy.run_path(str(Path(__file__).with_name("sustain-arm.py")))
        # Android's shell protocol preserves separate binary streams with -T.
        # Reserve stdout for the continuous watchdog and send scores to stderr.
        child = ["sh", "-c", 'exec "$@" >&2', "guard", "env",
                 *(f"{k}={v}" for k, v in settings.items()), *command]
        proc = guard["guarded"](args, child, 3600, b"")
        trial = {}
        guard["device_samples"](proc.stdout, trial)
        proc.check_returncode()
        row, scores = parse(proc.stderr, variant, positions, budget)
        row.update(trial)
        return row, scores
    env = {k: v for k, v in os.environ.items() if not k.startswith("ML2_")}
    env.update(settings)
    result = subprocess.run(command, env=env, stdout=subprocess.PIPE, check=True, timeout=3600)
    return parse(result.stdout, variant, positions, budget)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("binary")
    p.add_argument("model")
    p.add_argument("--serial", help="Use the Phase 63 watchdog on this device with absolute device paths")
    p.add_argument("--adb", default="adb")
    p.add_argument("--positions", nargs="+", type=int, default=DEFAULT_POSITIONS)
    p.add_argument("--variants", nargs="+", choices=VARIANTS, default=list(VARIANTS))
    p.add_argument("--workspace-mib", type=int, default=1024)
    args = p.parse_args()
    if not 1 <= args.workspace_mib <= 8192 or not all(2 <= n <= 8192 for n in args.positions):
        p.error("workspace must be 1..8192 MiB and positions 2..8192")
    if args.serial:
        if not all(s.startswith("/") for s in (args.binary, args.model)):
            p.error("expected absolute Android paths")
    else:
        args.binary = str(Path(args.binary).resolve())
    sha = binary_digest(args)
    digest = None
    requested = set(args.variants) | {"fp16"}
    if requested.intersection(("kv4", "kv2")):
        requested.add("tiled")
    for positions in args.positions:
        runs = {}
        for variant in VARIANTS:
            if variant not in requested:
                continue
            run = measure(args, positions, variant, args.workspace_mib << 20)
            if digest is None:
                digest = run[0]["digest"]
            elif digest != run[0]["digest"]:
                raise ValueError("model changed during comparison")
            if binary_digest(args) != sha:
                raise ValueError("binary changed during comparison")
            runs[variant] = run
            row = dict(run[0], binary_sha256=sha, workspace_limit_mib=args.workspace_mib)
            row["vs_fp16"] = compare(runs["fp16"], run)
            if variant in ("kv4", "kv2"):
                row["vs_tiled"] = compare(runs["tiled"], run)
            print(json.dumps(row, sort_keys=True), flush=True)
            if variant == "prefix" and not row["vs_fp16"]["identical"]:
                raise ValueError("exact prefix replay changed a score")


if __name__ == "__main__":
    try:
        main()
    except (ValueError, subprocess.SubprocessError) as exc:
        raise SystemExit(f"long-context comparison stopped: {exc}") from exc
