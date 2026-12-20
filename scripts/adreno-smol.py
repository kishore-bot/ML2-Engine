"""Verify a complete SmolLM2 GPU request, then compare matched short outputs."""
import argparse
import json
from pathlib import Path
import re
import runpy
import shlex
import subprocess

GUARD = runpy.run_path(str(Path(__file__).with_name("sustain-arm.py")))
META = GUARD["ARM"]["META"]
PROMPT = "The capital of France is"
ENGINES = ("adreno_smol", "rust-arm64", "ref-i8mm")


def guarded(a, command, seconds, trial):
    """Run one command on the phone under the thermal and battery watchdog."""
    cmd = ["env", "ML2_CAPTURE_OUTPUT=1", "sh", "-c", GUARD["WATCH"], "guard",
           str(seconds), *command]
    proc = subprocess.run([a.adb, "-P", str(a.port), "-s", a.serial, "shell", "-T", shlex.join(cmd)],
                          input=b"", capture_output=True, timeout=seconds+20)
    lines = proc.stderr.decode("utf8", "replace").splitlines()
    sensor = [line for line in lines if line.startswith(("sample ", "abort "))]
    GUARD["device_samples"]("\n".join(sensor).encode(), trial)
    if proc.returncode:
        raise ValueError(f"exit {proc.returncode}: {lines[-5:]}")
    return proc.stdout.replace(b"\r\n", b"\n"), lines


def run(a, engine, count, verify=False):
    root = a.remote + "/"
    model = root + "smol.gguf"
    binary = root + engine
    if engine == "adreno_smol":
        cmd = [binary, model, PROMPT, str(count), "--verify" if verify else "--gpu"]
    elif engine == "rust-arm64":
        cmd = ["env", "ML2_BACKEND=cpu", "ML2_PROFILE=1", "ML2_BATCH=32",
               binary, model, "complete", PROMPT, str(count), "4", "1024"]
    else:
        cmd = [binary, "run", model, PROMPT, "--fixed", "--runs", "1", "--top-k", "1",
               "--tokens", str(count), "--threads", "4", "--batch", "32", "--context", "1024"]
    t = {}
    out, log = guarded(a, cmd, 120, t)
    result = dict(engine=engine, output=out.removesuffix(b"\n").decode("utf8"),
                  peak_status=max(s["thermal"] for s in t["samples"]),
                  max_deci_c=max(s["battery_deci_c"] for s in t["samples"]))
    if engine == "adreno_smol":
        line, = [s for s in log if s.startswith("backend=kgsl fallback=false ")]
        tokens = json.loads(re.search(r"tokens=(\[.*?\])", line)[1])
        if len(tokens) != count or "prompt_tokens=5 " not in line:
            raise ValueError("unexpected GPU token count")
        for name in ("load_ms", "device_ms", "first_forward_ms", "forward_ms", "dispatches", "arena_bytes"):
            result[name] = json.loads(re.search(rf"\b{name}=([0-9.]+)", line)[1])
        if result["dispatches"] != (4+count)*30*36 + count*27:
            raise ValueError("unexpected GPU graph")
        result["tokens"] = tokens
        if verify:
            proof, = [s for s in log if s.startswith("verified=true ")]
            if not proof.startswith(f"verified=true layer_vectors={(4+count)*30} logit_vectors={count} "):
                raise ValueError("incomplete verification")
            result["verification"] = proof
    else:
        if engine == "rust-arm64":
            profile, = [json.loads(s[12:]) for s in log if s.startswith("ml2_profile=")]
            if profile["backend"] != "cpu" or profile["fallback_reason"]:
                raise ValueError("unexpected ML2 route")
        else:
            profile, = [json.loads(s) for s in log if s.startswith("{") and '"device"' in s]
            if profile["device"] != "CPU" or profile["adaptive"]:
                raise ValueError("unexpected reference route")
        if (profile["prompt_tokens"], profile["generated"]) != (5, count):
            raise ValueError("unexpected CPU token count")
        result.update(load_ms=profile["load_ms"], first_forward_ms=profile["ttft_ms"],
                      forward_ms=profile["elapsed_ms"])
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--adb", default="adb")
    p.add_argument("--serial", required=True)
    p.add_argument("--port", type=int, default=5037)
    p.add_argument("--remote", required=True)
    a = p.parse_args()
    files = [*ENGINES, "smol.gguf"]
    raw, _ = guarded(a, ["sha256sum", *(a.remote+"/"+f for f in files)], 40, {})
    hashes = {Path(name).name: digest for digest, name in
              (line.split(maxsplit=1) for line in raw.decode().splitlines())}
    if set(hashes) != set(files) or any(hashes[f] != META["hashes"][f] for f in files[-2:]):
        raise ValueError("unexpected checkpoint or reference")
    check = run(a, "adreno_smol", 12, verify=True)
    full = run(a, "adreno_smol", 12)
    if full["tokens"] != check["tokens"] or full["output"] != check["output"]:
        raise ValueError("untraced GPU run disagrees with verified run")
    trials = [run(a, engine, 2) for i in range(3) for engine in ENGINES[i:]+ENGINES[:i]]
    if {r["output"] for r in trials} != {" Paris."}:
        raise ValueError("short output drift")
    print(json.dumps(dict(prompt=PROMPT, hashes=hashes, checked=check, gpu_only=full,
                          trials=trials), indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
