"""Compare a C23 session against the CPU CLI for completion and chat."""
import argparse
import json
import os
from pathlib import Path
import subprocess

ROOT = Path(__file__).resolve().parents[1]
MODES = ("complete", "chat")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("--cc", default="clang")
    args = parser.parse_args()
    release = Path(os.environ.get("CARGO_TARGET_DIR", ROOT / "target")).resolve() / "release"
    env = {k: v for k, v in os.environ.items() if not k.startswith("ML2_")}
    probe = release / "check-abi"
    subprocess.run([args.cc, "-std=c23", "-Wall", "-Wextra", "-Werror", "-I", ROOT / "include",
                    ROOT / "native/abi/check.c", release / "libml2_ffi.a", "-ldl", "-lpthread",
                    "-lm", "-o", probe], check=True)
    prompt = "Café opening moved from 2 May to 5 May because of repairs."
    result = subprocess.run([probe, args.model, prompt], env=env, capture_output=True, timeout=180)
    if result.returncode:
        raise RuntimeError(result.stderr.decode(errors="replace"))
    digest, *events = result.stderr.decode().splitlines()
    start = 0
    for mode, event in zip(MODES, events, strict=True):
        size, generated, tokens, ended = map(int, event.split())
        cli = subprocess.run([release / "ml2", args.model, mode, prompt, "8", "2", "512"],
                             env=dict(env, ML2_PROFILE="1", ML2_BATCH="16"), check=True,
                             capture_output=True, timeout=180)
        log = cli.stderr.decode()
        profile, = [json.loads(s.removeprefix("ml2_profile=")) for s in log.splitlines()
                    if s.startswith("ml2_profile=")]
        if (cli.stdout != result.stdout[start:start+size] + b"\n"
                or profile["model_sha256"] != digest
                or profile["generated"] != generated or profile["prompt_tokens"] != tokens
                or profile["ended"] != ended):
            raise ValueError(f"{mode} parity failure")
        print(mode, digest[:12], size, "bytes", generated, "tokens")
        start += size
    if start != len(result.stdout):
        raise ValueError("unexpected trailing ABI bytes")


if __name__ == "__main__":
    main()
