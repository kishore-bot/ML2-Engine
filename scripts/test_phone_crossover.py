"""Synthetic crossover windows, without a device."""
from contextlib import redirect_stdout
import io
import json
import os
from pathlib import Path
import runpy
import subprocess
import sys
import tempfile
import unittest
from types import SimpleNamespace
from unittest.mock import patch

bench = runpy.run_path(str(Path(__file__).with_name("phone-crossover.py")))


class Window(unittest.TestCase):
    def setUp(self):
        self.rows = [dict(kind="verification", hashes=bench["META"]["hashes"], seconds=1200, tokens=64)]
        for i in range(16):
            group, slot = divmod(i, 5)
            model, engines = bench["order"](group)
            sensor = dict(battery_deci_c=360, thermal=0, level=78, power_status=2)
            self.rows.append(dict(kind="trial", group=group, model=model, engine=engines[slot],
                                  start=i*75, end=(i+1)*75, load_ms=12, ttft_ms=100, elapsed_ms=3100,
                                  generated=31, ended=True, tps=10, signature=["x", "a", "b"], sha256="x",
                                  events=[], profile=dict(process_peak_rss_bytes=4096, process_peak_rss_kib=4,
                                                          prefill=dict(kernels={}), decode=dict(kernels={})),
                                  samples=[dict(sensor, uptime_s=i*75+s) for s in range(0, 76, 5)]))
        self.rows.append(dict(kind="complete", elapsed=1200))

    def report(self):
        return bench["summarize"](self.rows, io.StringIO())

    def test_final_partial_group_is_excluded_and_reference_drift_is_visible(self):
        self.rows[5]["sha256"] = "different"
        self.rows[-2]["load_ms"] = 100
        r = self.report()
        self.assertEqual((r["trials"], r["paired_trials"]), (16, 15))
        self.assertFalse(r["models"]["smol"]["matched"])
        self.assertEqual(r["models"]["smol"]["medians"]["native-arm64"]["load_ms"], 12)
        self.assertTrue(r["models"]["qwen"]["matched"])

    def test_reject_abort_short_window_order_drift_and_missing_samples(self):
        for row, key, value in [(-1, "kind", "trial"), (-1, "elapsed", 1199), (3, "group", 4),
                                (2, "signature", ["bad"]), (3, "samples", []), (2, "sha256", "bad")]:
            with self.subTest(key=key):
                old = self.rows[row][key]
                self.rows[row][key] = value
                with self.assertRaises(ValueError):
                    self.report()
                self.rows[row][key] = old

    def test_terminal_deadline_never_counts_as_a_completed_request(self):
        self.rows[-1] = dict(kind="window_end", end=1201, samples=[], error="deadline")
        self.assertEqual(self.report()["trials"], 16)
        self.rows[-1]["error"] = "thermal_severe_3"
        with self.assertRaises(ValueError):
            self.report()

    def test_q4_comparison_requires_dispatch_and_alternates_order(self):
        a = SimpleNamespace(remote="/tmp", tokens=4, q4_pairs=2)
        model = bench["META"]["hashes"]["qwen.gguf"]

        def fake_hashes(*args):
            return f"rust baseline\ncpp candidate\n{model} model\n".encode(), []

        def run_one(args, r, seconds):
            path = "cpp_q4_sdot" if r["engine"] == "q4-arm64" else "dotprod_sdot"
            profile = dict(prefill=dict(kernels={"key": dict(path=path, calls=8)}, projection_ms=12))
            r.update(signature=["x", "y", "z"], sha256="x", generated=4, ended=False,
                     load_ms=8, ttft_ms=15, samples=[dict(battery_deci_c=360, thermal=0)], profile=profile)

        output = io.StringIO()
        with patch.dict(bench["q4_pairs"].__globals__, guarded=fake_hashes, run_one=run_one):
            with redirect_stdout(output):
                bench["q4_pairs"](a)
            self.assertEqual([r["q4_calls"] for r in json.loads(output.getvalue())["trials"]], [0, 8, 8, 0])
            with patch.dict(bench["q4_pairs"].__globals__, run_one=lambda a, r, s: run_one(a, r, s)
                            or r.update(events=["throttle"])):
                with self.assertRaises(ValueError):
                    bench["q4_pairs"](a)

    @unittest.skipUnless(sys.platform.startswith("linux"), "Linux shell")
    def test_telemetry_cannot_split_child_progress(self):
        with tempfile.TemporaryDirectory() as tmp:
            fake = Path(tmp) / "dumpsys"
            fake.write_text("#!/bin/sh\nprintf 'temperature: 360\\nstatus: 2\\nlevel: 78\\nThermal Status: 0\\n'\n")
            fake.chmod(0o755)
            env = dict(os.environ, PATH=tmp+":"+os.environ["PATH"], TMPDIR=tmp, ML2_CAPTURE_OUTPUT="1")
            watch = bench["GUARD"]["WATCH"].replace("sleep 1", "sleep 0.025")
            cmd = "printf output; printf first >&2; sleep 0.18; echo second >&2"
            p = subprocess.run(["sh", "-c", watch, "watch", "10", "sh", "-c", cmd],
                               env=env, capture_output=True, timeout=5, check=True)
            self.assertEqual(p.stdout, b"output")
            self.assertEqual(p.stderr.splitlines()[0], b"firstsecond")
            bench["GUARD"]["device_samples"](p.stderr.split(b"\n", 1)[1], {})
            self.assertEqual(list(Path(tmp).iterdir()), [fake])
