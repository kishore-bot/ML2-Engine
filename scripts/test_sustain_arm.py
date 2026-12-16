"""Phase 63 regression tests. Simulated sensors and timing, no adb."""
import argparse
import contextlib
import copy
import io
import json
import os
from pathlib import Path
import runpy
import shlex
import shutil
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

driver = runpy.run_path(str(Path(__file__).with_name("sustain-arm.py")))


class Watchdog(unittest.TestCase):
    @unittest.skipUnless(sys.platform.startswith("linux") and shutil.which("timeout"), "Linux shell")
    def test_phone_guard_actually_stops_child_and_preserves_input(self):
        with tempfile.TemporaryDirectory() as tmp:
            fake = Path(tmp) / "dumpsys"
            fake.write_text("""#!/bin/sh
case "$1" in
 battery)
    temp=380
    if [ -f started ]; then temp=$TEMP; fi
    printf ' temperature: %s\\n status: 2\\n level: 70\\n' "$temp"
    ;;
 thermalservice)
    if [ -f started ]; then echo "Thermal Status: $HOT"; else echo "Thermal Status: 0"; fi
    ;;
esac
""")
            fake.chmod(0o755)
            for hot, temp, reason in [("0", "420", "battery_limit_420"), ("3", "415", "thermal_severe_3"),
                                      ("", "401", "thermal_missing"), ("0", "", "battery_missing"),
                                      ("1", "399", "")]:
                with self.subTest(hot=hot, temp=temp):
                    marker = Path(tmp) / "started"
                    marker.unlink(missing_ok=True)
                    env = dict(os.environ, PATH=tmp + os.pathsep + os.environ["PATH"], HOT=hot, TEMP=temp)
                    command = "cat >started; exec sleep " + ("10" if reason else "0.1")
                    guard = driver["WATCH"].replace("sleep 1", "sleep 0.025")
                    proc = subprocess.run(["sh", "-c", guard, "guard", "20", "sh", "-c", command],
                                          cwd=tmp, env=env, timeout=3, input=b"input", capture_output=True)
                    self.assertEqual(marker.read_bytes(), b"input")
                    self.assertEqual(proc.returncode, 42 if reason else 0, proc)
                    if reason:
                        self.assertIn(("abort " + reason).encode(), proc.stdout)
                    else:
                        driver["device_samples"](proc.stdout, {})


class Endurance(unittest.TestCase):
    def setUp(self):
        self.trial = dict(prompt_tokens=7168, tokens=4, events=[], steps=[], prompt_sha256="prompt")
        self.args = argparse.Namespace(cpu=(4, 32), mode="sustain", policy="adaptive")
        self.out = b"sample 10 385 3 70 4200 1234 0 -\nsample 11 395 3 70 - - 2 2480 7:239000\nsample 12 399 3 69 - - 1 -\n"
        self.log = """ml2_progress=1 0 0 4 32 none 0 -1 100
ml2_progress=2 0 0 4 32 none 0 -1 100
ml2_progress=1000000100 7168 1 3 16 thermal 2 1.1 100
ml2_progress=1200000000 7168 2 3 16 thermal 1 -1 100
ml2_progress=1400000000 7168 3 4 32 none 0 0.9 100
"""
        phase = dict(accelerator_calls=0, accelerator_failures=0, logits_hash="scores")
        budgets = [dict(prompt_offset=off, generated=n, threads=w, batch=b)
                   for off, n, w, b in [(0, 0, 4, 32), (7168, 1, 3, 16), (7168, 3, 4, 32)]]
        self.profile = dict(backend="cpu", model_sha256="digest", prompt_tokens=7168, fallback_reason=None,
                            resident_at_start=True, weight_bytes_read=0, process_peak_rss_kib=4096,
                            requested_threads=4, generated=4, ended=False, admitted_batch=32,
                            prefill=phase, decode=phase, final_threads=4, budgets=budgets, ttft_ms=1000,
                            elapsed_ms=1600, output_sha256="abc")

    def inspect(self, rc=0):
        log = (self.log + "ml2_profile=" + json.dumps(self.profile)).encode()
        return driver["inspect"](self.out, log, rc, self.trial, self.args, "digest")

    def test_budget_changes_and_decode_only(self):
        self.assertEqual(self.inspect(), ("abc", "scores", "scores"))
        self.assertEqual([e["kind"] for e in self.trial["events"]], ["throttle"]*2 + ["recovery"]*2)
        self.assertTrue(all(e["cause"] == "thermal" for e in self.trial["events"]))
        self.assertEqual(self.trial["tokens_each_second"], [3])
        self.assertEqual(self.trial["post_first_tps"], 5)
        self.assertEqual(self.trial["samples"][1]["frequency_khz"], {"7": 239000})

    def test_stop_keeps_partial_events(self):
        self.out += b"abort thermal_severe_3\n"
        with self.assertRaisesRegex(ValueError, "thermal_severe_3"):
            self.inspect(42)
        self.assertEqual(len(self.trial["samples"]), 3)
        self.assertEqual(len(self.trial["steps"]), 5)

    def test_fixed_budget_changes_rejected(self):
        self.args.policy = "fixed"
        with self.assertRaisesRegex(ValueError, "fixed budget"):
            self.inspect()

    def test_early_end(self):
        self.profile.update(ended=True, generated=2)
        with self.assertRaisesRegex(ValueError, "early stop"):
            self.inspect()
        self.assertEqual(self.trial["events"][-1]["kind"], "early_stop")

    def test_low_rate_and_masked_stops_cannot_pass(self):
        self.profile.update(elapsed_ms=1800)
        with self.assertRaisesRegex(ValueError, "below 4"):
            self.inspect()
        self.log += "benchmark_only=fixed_length_stop_ids_masked\n"
        self.trial.update(steps=[], events=[])
        with self.assertRaisesRegex(ValueError, "stop policy"):
            self.inspect()
        self.trial.update(steps=[], events=[])
        self.args.mode = "capacity"
        self.inspect()
        self.assertLess(self.trial["post_first_tps"], 4)

    def test_stale_or_invalid_telemetry(self):
        for invalid in (b"", self.out.replace(b"385", b"420"), self.out.replace(b" 2 2480", b" 3 2480"),
                        self.out.replace(b"sample 12", b"sample 23")):
            with self.assertRaises(ValueError):
                driver["device_samples"](invalid, {})
        self.log = self.log.replace("none 0", "none -1")
        with self.assertRaisesRegex(ValueError, "missing runtime"):
            self.inspect()

    def test_match_and_windows(self):
        self.inspect()
        self.trial.update(decode_seconds=200, token_seconds=[1, 100, 200])
        self.assertEqual(driver["aggregate"]([self.trial]*9)["first_tps"], 5/300)
        self.assertEqual(driver["aggregate"]([self.trial]*9)["last_tps"], 4/300)
        self.trial.update(tokens=1024, events=[], steps=self.trial["steps"][:2],
                          samples=[dict(self.trial["samples"][1], uptime_s=i) for i in range(202)])
        self.trial["steps"].extend([1000000001 + i * 195500000, 7168, i, 4, 32, "none", 0, -1, 100]
                                   for i in range(1, 1024))
        self.profile.update(generated=1024, elapsed_ms=201000, budgets=self.profile["budgets"][:1])
        self.trial["profile"] = self.profile
        signature = driver["assess"](self.profile, self.trial, "sustain", "fixed", (4, 32), "digest")
        rows = [self.trial] * 9
        fixed = dict(policy="fixed", mode="sustain", forced=False, sustained_pass=True, signature=signature,
                     device_id="id", model_sha256="digest", ml2_sha256="cli", trials=rows,
                     decode_seconds=1800, cpu=(4, 32))
        adaptive = dict(copy.deepcopy(fixed), policy="adaptive")
        result = driver["compare"]([fixed, adaptive])
        self.assertEqual(result["adaptive"]["decode_seconds"], 1800)
        for bad in [dict(forced=True), dict(sustained_pass=False), dict(mode="capacity"), dict(device_id="other")]:
            with self.assertRaises(ValueError):
                driver["compare"]([fixed, dict(adaptive, **bad)])
        for field, changed in [("token_seconds", [0]*1023),
                               ("profile", dict(self.profile, output_sha256="changed")),
                               ("samples", [dict(row, thermal=3) for row in self.trial["samples"]])]:
            altered = dict(self.trial, **{field: changed})
            with self.assertRaises(ValueError):
                driver["compare"]([fixed, dict(adaptive, trials=[*rows[:-1], altered])])
        adaptive["trials"][0]["samples"][0]["level"] -= 1
        with self.assertRaises(ValueError):
            driver["compare"]([fixed, adaptive])

    def test_cli_drives_guarded_shapes_and_keeps_capacity_separate(self):
        model = driver["ARM"]["META"]["hashes"]["smol.gguf"]
        history = []

        def fake(command, **kwargs):
            def done(out, err=b"", code=0):
                return subprocess.CompletedProcess(command, code, out, err)

            if command[-1] == "get-state":
                return done(b"device\n")
            if "getprop" in command[-1]:
                return done(b"abi=arm64-v8a\nsoc=SM7635\nCpus_allowed_list: 0-7\n")
            cmd = shlex.split(command[-1])
            self.assertEqual(cmd[2], driver["WATCH"])
            if "sha256sum" in cmd:
                return done(self.out, (model + " model\n" + "1"*64 + " ml2\n").encode())
            self.assertIn("ML2_QUALIFY=adaptive", cmd)
            self.assertIn("ML2_PROGRESS=1", cmd)
            n = len(kwargs["input"])//2
            limit = int(cmd[-3])
            history.append((n, limit, cmd[-5]))
            if len(history) == 5:
                return done(self.out + b"abort battery_limit_420\n", code=42)
            marker = "benchmark_only=fixed_length_stop_ids_masked\n" if cmd[-5] == "stress" else ""
            log = marker + "ml2_progress=1 0 0 4 32 none 0 -1 100\n"
            for gen in range(1, limit):
                log += f"ml2_progress={1000000000+gen*100000} {n} {gen} 4 32 none 0 -1 100\n"
            r = dict(self.profile, generated=limit, prompt_tokens=n, model_sha256=model,
                     budgets=self.profile["budgets"][:1])
            return done(self.out, (log + "ml2_profile=" + json.dumps(r)).encode())

        args = ["run", "--serial", "device", "--ml2", "/ml2", "--model", "/model", "--checkpoint",
                "smol", "--cpu", "4:32", "--policy", "adaptive", "--mode"]
        for mode in ("sweep", "capacity", "sustain"):
            stdout = io.StringIO()
            with patch.object(subprocess, "run", fake), contextlib.redirect_stdout(stdout):
                status = driver["main"]([*args, mode])
            report = json.loads(stdout.getvalue())
            self.assertFalse(report["sustained_pass"])
            if mode == "sustain":
                self.assertEqual(status, 1)
                self.assertEqual(report["abort"], "battery_limit_420")
            else:
                self.assertEqual(status, 0, report.get("abort"))
                self.assertTrue(report[mode+"_pass"])
        self.assertEqual(history, [(512, 32, "complete"), (2048, 32, "complete"), (7168, 32, "complete"),
                                   (7168, 1024, "stress"), (7168, 1024, "complete")])


if __name__ == "__main__":
    unittest.main()
