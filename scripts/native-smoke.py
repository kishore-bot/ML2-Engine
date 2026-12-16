"""WSL native path checks with a real model and a test-only HTP protocol peer.

No QNN, cloud or physical-device performance is inferred from the peer.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import tempfile


def run(exe, model, env, expect_success=True):
    base = {k: v for k, v in os.environ.items() if not k.startswith("ML2_")}
    config = dict(base, ML2_PROFILE="1", **env)
    proc = subprocess.run([exe, model, "complete", "@stdin", "8", "2", "256"],
                          input=b"The board voted to", env=config, timeout=180, capture_output=True)
    stderr = proc.stderr.decode("utf8", "replace")
    if (proc.returncode == 0) != expect_success:
        raise RuntimeError(stderr[-800:])
    return proc.stdout, stderr


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("binary", type=Path)
    parser.add_argument("smol", type=Path)
    parser.add_argument("lfm", type=Path)
    args = parser.parse_args()
    report = {}
    for path in [args.smol, args.lfm]:
        text, log = run(args.binary, path, {"ML2_BACKEND": "cpu"})
        lut, trace = run(args.binary, path, {"ML2_BACKEND": "cpu", "ML2_TMAC": "1"})
        scores = re.findall(r"logits_hash: (\d+)", log)
        if len(scores) != 2 or scores != re.findall(r"logits_hash: (\d+)", trace) or text != lut:
            raise RuntimeError("LUT result mismatch")
        report[path.name] = dict(scores=scores, output=hashlib.sha256(text).hexdigest(),
                                 matched=True)
    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        ctx = root / "test.ctx"
        ctx.write_bytes(b"protocol-fixture")
        peer = root / "peer"
        peer.write_text("""#!/usr/bin/env python3
import sys
from pathlib import Path
Path(__file__).with_suffix('.called').touch()
ids = sys.stdin.buffer.read()
assert len(ids)==16 and sys.argv[1]=='decode' and sys.argv[4]=='-'
assert sys.argv[3]=='test' and '0' in sys.argv[6:] and '4' in sys.argv[6:]
print('1234 1234 1234 1234 1234 1234 1234 1234')
""")
        peer.chmod(0o700)
        opts = dict(ML2_HTP_RUNNER=str(peer), ML2_HTP_GRAPH="test", ML2_HTP_CONTEXT=str(ctx),
                    ML2_HTP_GGUF_SHA256=hashlib.sha256(args.smol.read_bytes()).hexdigest(),
                    ML2_HTP_CONTEXT_SHA256=hashlib.sha256(ctx.read_bytes()).hexdigest())
        expected, _ = run(args.binary, args.smol, {"ML2_BACKEND": "cpu"})
        text, log = run(args.binary, args.smol, dict(opts, ML2_BACKEND="auto"))
        called = peer.with_suffix(".called")
        if text != expected or "htp_skipped=unqualified_graph" not in log or "selected=cpu" not in log or called.exists():
            raise RuntimeError("auto ran an unqualified graph: " + log[:300])
        report["unqualified_graph_skipped"] = True
        for backend, switch in [("adreno", "ML2_DISABLE_ADRENO"), ("hexagon", "ML2_DISABLE_HTP")]:
            text, log = run(args.binary, args.smol, dict(opts, ML2_BACKEND=backend, **{switch: "1"}), False)
            if text or switch not in log or called.exists():
                raise RuntimeError("backend disable switch failed")
        cache = dict(ML2_BACKEND="auto", ML2_ROUTE_CACHE=str(root/"profiles"))
        text, log = run(args.binary, args.smol, dict(cache, ML2_CALIBRATE="1"))
        if text or "calibrated=cpu" not in log:
            raise RuntimeError("offline calibration published output or failed")
        text, log = run(args.binary, args.smol, cache)
        if text != expected or "reason=profile_hit" not in log or log.count("ml2_profile=") != 1:
            raise RuntimeError("cache did not restore a single matching request")
        text, log = run(args.binary, args.smol, dict(cache, ML2_BATCH="1"))
        if text != expected or "reason=profile_miss" not in log:
            raise RuntimeError("stale shape was not invalidated")
        profile, = (root/"profiles").glob("*.json")
        for payload in [b"{", b"x"*4097]:
            profile.write_bytes(payload)
            text, log = run(args.binary, args.smol, cache)
            if text != expected or "reason=invalid_profile" not in log:
                raise RuntimeError("corrupt profile interfered with CPU fallback")
        report["cpu_profile_checks"] = True
        for key in ["ML2_HTP_GGUF_SHA256", "ML2_HTP_CONTEXT_SHA256"]:
            bad = dict(opts, ML2_BACKEND="htp")
            bad[key] = "0"*64
            text, log = run(args.binary, args.smol, bad, False)
            if text or "mismatch" not in log:
                raise RuntimeError("identity check missing")
        report["wrong_digests_rejected"] = True
        text, log = run(args.binary, args.smol, dict(opts, ML2_BACKEND="htp"))
        if not text or not called.exists() or "selected=htp" not in log:
            raise RuntimeError("explicit protocol request was not executed")
        peer.write_text("#!/usr/bin/env python3\nimport sys\nsys.stdin.buffer.read()\nprint(1234)\nsys.exit(1)\n")
        text, log = run(args.binary, args.smol, dict(opts, ML2_BACKEND="htp"), False)
        if text or "HTP process failed" not in log:
            raise RuntimeError("failed HTP generation leaked a partial answer")
        report["failed_result_withheld"] = True
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
