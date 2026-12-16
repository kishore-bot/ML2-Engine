#!/usr/bin/env python3
"""Collect four CPU profiles from a provisioned Android phone. No model uploads."""
import argparse
import hashlib
import json
from pathlib import Path
import re
import runpy
import shlex
import subprocess

GUARD = runpy.run_path(str(Path(__file__).with_name("qdc-bench.py")))["GUARD"]
CHECKPOINTS = {
    "smol": "2e8040ceae7815abe0dcb3540b9995eaa1fa0d2ca9e797d0a635ae4433c68c2d",
    "lfm": "b1b3de114215d9507409a662a501a631095a479a419584e8a2ded6304b19b4f5",
}
CASES = {
    "short": ("complete", "Project progress this morning included", 32, 2),
    # Keep the profile filename expected by android-pgo.sh.
    "document": ("chat", "Continue this sequence with the next three entries.\n" + "\n".join(
        f"On June {i}, the depot packed {9+i} boxes for the afternoon train."
        for i in range(1, 17)), 48, 4),
}


def digest(data):
    return hashlib.sha256(data).hexdigest()


def collect(out, remote, binary, models):
    expected = (out / "instrument.sha256").read_text().split()[0]
    if digest((out / "ml2-instrument").read_bytes()) != expected:
        raise ValueError("local instrumented binary changed")
    if remote("sha256sum", binary).split()[0].decode() != expected:
        raise ValueError("device binary differs from this instrumented build")
    if remote("getprop", "ro.product.cpu.abi").strip() != b"arm64-v8a":
        raise ValueError("expected Android arm64-v8a")
    report = {"binary": expected, "soc": remote("getprop", "ro.soc.model").decode().strip(),
              "firmware": remote("getprop", "ro.build.display.id").decode().strip(), "training": []}
    raw = out / "raw"
    raw.mkdir()
    root = remote("mktemp", "-d", "/data/local/tmp/ml2-pgo.XXXXXXXX").decode().strip()
    if not re.fullmatch(r"/data/local/tmp/ml2-pgo\.[a-zA-Z0-9]{8}", root):
        raise ValueError("unexpected device temporary path")
    hashes = []
    try:
        for model, path in models.items():
            for tag, (mode, text, tokens, threads) in CASES.items():
                name = f"{model}-{tag}.profraw"
                profile = root + "/" + name
                prompt = text.encode()
                try:
                    data, stderr = remote(
                        "sh", "-c", GUARD, "guard", "300", "env",
                        "LLVM_PROFILE_FILE=" + profile, "ML2_BACKEND=cpu", "ML2_BATCH=32",
                        "ML2_SPLIT_DECODE=1", "ML2_MULTI_TOKEN=1", binary, path, mode,
                        "@stdin", str(tokens), str(threads), "1024", prompt=prompt)
                    match = re.search(rb"load_ms=[\d.]+ sha256=([a-f0-9]{64})", stderr)
                    metrics = re.search(rb"prompt_tokens: (\d+), generated: (\d+)", stderr)
                    if not match or match[1].decode() != CHECKPOINTS[model]:
                        raise ValueError("training model identity mismatch")
                    if not metrics or int(metrics[2]) < 1:
                        raise ValueError("training did not produce a verified token sequence")
                    if b"LLVM Profile Error" in stderr:
                        raise ValueError("Android profile runtime failed")
                    size = int(remote("stat", "-c", "%s", profile))
                    if not 0 < size <= 64 * 1024**2:
                        raise ValueError("missing or oversized profile")
                    buf = remote("cat", profile)
                    if len(buf) != size or digest(buf) != remote("sha256sum", profile).split()[0].decode():
                        raise ValueError("incomplete profile transfer")
                    (raw / name).write_bytes(buf)
                    hashes.append(digest(buf) + "  raw/" + name + "\n")
                    report["training"].append(dict(case=name, model_sha256=match[1].decode(),
                        threads=threads, prompt_sha256=digest(prompt), output_sha256=digest(data),
                        prompt_tokens=int(metrics[1]), generated=int(metrics[2])))
                finally:
                    remote("rm", "-f", profile)
    finally:
        remote("rmdir", root)
    if len({entry["model_sha256"] for entry in report["training"]}) != 2:
        raise ValueError("training requires both distinct GGUF checkpoints")
    (out / "training.json").write_text(json.dumps(report, indent=2) + "\n")
    (out / "raw.sha256").write_text("".join(hashes))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    p.add_argument("--adb", default="adb")
    for key in ("serial", "binary", "smol", "lfm"):
        p.add_argument("--" + key, required=True)
    a = p.parse_args()
    if not all(re.fullmatch(r"/[A-Za-z0-9_./+-]+", x) for x in (a.binary, a.smol, a.lfm)):
        p.error("use absolute simple Android paths")

    def remote(*args, prompt=None):
        result = subprocess.run([a.adb, "-s", a.serial, "shell", "-T", shlex.join(args)],
            input=prompt or b"", timeout=330 if prompt else 60, capture_output=True)
        if result.returncode:
            raise RuntimeError(f"Android command failed ({result.returncode}): {result.stderr[-400:]!r}")
        return (result.stdout, result.stderr) if prompt else result.stdout

    collect(a.out, remote, a.binary, {"smol": a.smol, "lfm": a.lfm})


if __name__ == "__main__":
    main()
