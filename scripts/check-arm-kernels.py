"""Short local AArch64 QEMU dispatch checks. No device access or latency comparisons."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import runpy
import subprocess

arm = runpy.run_path(str(Path(__file__).with_name("schedule-arm.py")))
meta = arm["META"]


def trial(a, name, control):
    config = dict(control)
    if name == "combined":
        config.update(schedule="static", decode=2, isa="i8mm")
    elif name == "fallback":
        config.update(isa="i8mm")
    command = list(map(str, arm["command"](a, config, "short")))
    env = {k: v for k, v in os.environ.items() if not k.startswith("ML2_")}
    env.update(item.split("=", 1) for item in command[1:-7])
    env["QEMU_CPU"] = "cortex-a53" if name == "fallback" else "max"
    if name == "combined":
        env.update(ML2_ARM_DECODE="1", ML2_ARM_GEMM="1", ML2_ARM_Q6X4="1",
                   ML2_ARM_Q5PAIR=str(int(a.checkpoint == "smol")))
    command[-3] = "3"
    proc = subprocess.run([a.qemu, *command[-7:]], env=env, capture_output=True,
                          input=meta["cases"]["short"][0].encode(), timeout=240)
    log = proc.stderr.decode(errors="replace")
    if proc.returncode:
        raise RuntimeError(log[-400:] or f"QEMU failed with {proc.returncode}")
    row, = [json.loads(line.removeprefix("ml2_profile=")) for line in log.splitlines()
            if line.startswith("ml2_profile=")]
    prompt, = [json.loads(s) for s in re.findall(r"^prompt_ids=(.*)$", log, re.M)]
    tokens = [int(s) for s in re.findall(r"^token_id=(\d+)$", log, re.M)]
    if (row["model_sha256"] != meta["hashes"][a.checkpoint + ".gguf"] or
            len(prompt) != arm["COUNTS"][a.checkpoint]["short"] or len(tokens) != 3 or
            row["generated"] != 3 or row["ended"] or row["backend"] != "cpu" or
            not proc.stdout.endswith(b"\n") or
            row["output_sha256"] != hashlib.sha256(proc.stdout[:-1]).hexdigest()):
        raise ValueError("unexpected fixture or incomplete generation")
    head = "Q8_0" if a.checkpoint == "smol" else "Q6_K"
    reasons, kernels = [], []
    for phase in ("prefill", "decode"):
        kernels.extend(arm["validate_phase"](row[phase], phase, config, head, reasons))
    paths = sorted({k["path"] for k in kernels})
    required = {"neon": "neon", "dotprod": "dotprod_sdot", "i8mm": "i8mm_usdot",
                "combined": "i8mm_smmla", "fallback": "neon", "baseline": "i8mm_usdot"}
    fallback = "no_i8mm" if name == "fallback" else None
    if (reasons or row["arm_isa"]["fallback"] != fallback or required[name] not in paths
            or (name in ("neon", "fallback") and paths != ["neon"])
            or (name == "dotprod" and any(p.startswith("i8mm") for p in paths))):
        raise ValueError(f"unexpected {name} paths {paths}, exclusions {reasons}")
    if name == "combined":
        formats = {k["format"] for k in kernels if k["path"] == "i8mm_smmla"}
        if not {"Q4_K", "Q6_K"} <= formats:
            raise ValueError("missing paired K projection")
        if a.checkpoint == "smol" and not any(
                (k["format"], k["rows"], k["tokens"]) == ("Q5_0", 2, 4) for k in kernels):
            raise ValueError("missing paired Q5_0 projection")
    identity = dict(prompt=prompt, tokens=tokens, output=row["output_sha256"],
                    prefill=row["prefill"]["logits_hash"], decode=row["decode"]["logits_hash"])
    return identity, dict(name=name, cpu=env["QEMU_CPU"], paths=paths, fallback=fallback)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--qemu", default="qemu-aarch64")
    p.add_argument("--checkpoint", required=True, choices=arm["COUNTS"])
    p.add_argument("--model", required=True)
    p.add_argument("--ml2", required=True, help="static Linux AArch64 CLI")
    a = p.parse_args()
    controls = arm["matrix"](a.checkpoint, "all", range(8))
    names = (["neon", "dotprod", "i8mm", "combined", "fallback"]
             if a.checkpoint == "smol" else ["baseline", "combined"])
    rows = []
    baseline = None
    for name in names:
        identity, details = trial(a, name, controls.get(name, controls["baseline"]))
        if baseline is None:
            baseline = identity
        if identity != baseline:
            raise ValueError(f"token or score drift in {name}")
        rows.append(details)
    print(json.dumps(dict(checkpoint=a.checkpoint, emulated=True, identity=baseline, trials=rows)))


if __name__ == "__main__":
    main()
