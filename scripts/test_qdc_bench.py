"""Offline only. Exercise the local parser and Android guard with synthetic workloads."""
import contextlib
import io
import json
from pathlib import Path
import runpy
import shlex
import subprocess
import sys
import unittest
from unittest.mock import patch

# MSYS lacks Linux uptime. Keep watchdog tests portable without a device.
clock = 'stamp=100'

qdc = runpy.run_path(str(Path(__file__).with_name("qdc-bench.py")))


class Driver(unittest.TestCase):
    def simulate(self, *options, corrupt=None):
        serial = "already-authorized"
        self.launches = []
        def fake(cmd, **kw):
            self.assertEqual(cmd[:3], ["adb", "-s", serial])
            if cmd[3:] == ["get-state"]:
                return subprocess.CompletedProcess(cmd, 0, b"device\n")
            self.assertEqual(cmd[3:5], ["shell", "-T"])
            if "getprop" in cmd[-1]:
                return subprocess.CompletedProcess(cmd, 0, b"abi=arm64-v8a\nsoc=SM7635\n")
            guard = shlex.split(cmd[-1])
            self.assertEqual(guard[:4], ["sh", "-c", qdc["GUARD"], "guard"])
            self.assertIn("/tmp/bench $file", guard)
            self.assertIn("@stdin", guard)
            gpu = "ML2_BACKEND=adreno" in guard
            self.launches.append("adreno" if gpu else "cpu")
            long = guard[-1] == "8192"
            self.assertEqual(kw["input"], b" a"*7168 if long else b"The board voted to")
            stats = ("jobs: 2, pinned_workers: 0, pool_threads: 2, shared_qkv_calls: 0, "
                     "logits_hash: 1, accelerator_failures: 0, accelerator_calls: ")
            log = ("battery_deci_c=310\nload_ms=100 sha256=" + "a"*64 +
                   f"\nMetrics {{ prompt_tokens: {7168 if long else 4}, generated: {guard[-3]}, "
                   "ended: false, first_token: Some(1s), elapsed: 251s, final_threads: 2, " +
                   stats+"0, "+stats+str(int(gpu))+" }\nbattery_deci_c=320\n")
            if "stress" in guard:
                log += "benchmark_only=fixed_length_stop_ids_masked\n"
            if gpu:
                log += "adreno_attached_after_request=true\n"
            if corrupt and (gpu or "stress" in guard):
                log = log.replace(*corrupt)
            return subprocess.CompletedProcess(cmd, 0, b"out\n", log.encode())

        args = ["qdc-bench.py", "--serial", serial, "--ml2", "/tmp/bench $file", "--model", "/m", *options]
        output = io.StringIO()
        with patch.object(subprocess, "run", fake), patch.object(sys, "argv", args), contextlib.redirect_stdout(output):
            rc = qdc["main"]()
        return rc, json.loads(output.getvalue())

    def test_short(self):
        rc, result = self.simulate()
        self.assertEqual(rc,0)
        self.assertTrue(result["parity"])
        self.assertFalse(result["sustained_pass"])
        self.assertEqual(self.launches, ["cpu", "adreno"])

    def test_cpu_only_requires_distinct_control(self):
        rc, result = self.simulate("--sustain", "cpu", "--cpu-only")
        self.assertEqual(rc, 0)
        self.assertIsNone(result["parity"])
        self.assertTrue(result["repeatable"])
        self.assertEqual(self.launches, ["cpu"]*9)
        self.assertEqual(result["decode_seconds"], 2000)

    def test_30_decode_minutes(self):
        for mode in ("cpu", "adreno"):
            rc, result = self.simulate("--sustain", mode)
            self.assertEqual(rc,0)
            self.assertEqual(result["decode_seconds"], 2000)
            self.assertTrue(result["sustained_pass"])
            self.assertEqual(self.launches[1:], [mode]*8)

    def test_stress_separate_from_natural_and_sustained(self):
        rc, result = self.simulate("--stress-cpu")
        self.assertEqual((rc,self.launches),(0,["cpu"]))
        self.assertTrue(result["single_request_pass"])
        self.assertFalse(result["sustained_pass"])
        self.assertIsNone(result["parity"])
        rc,_ = self.simulate("--stress-cpu",corrupt=("benchmark_only","wrong"))
        self.assertEqual(rc,1)

    def test_too_slow(self):
        rc, result = self.simulate("--sustain", "adreno", corrupt=("elapsed: 251s", "elapsed: 270s"))
        self.assertEqual(rc,1)
        self.assertFalse(result["sustained_pass"])

    def test_invalidating_telemetry(self):
        for change in [("310","420"), ("7168", "7167"), ("ended: false", "ended: true"),
                       ("logits_hash: 1", "logits_hash: 0"), ("accelerator_calls: 1","accelerator_calls: 0"),
                       ("accelerator_failures: 0","accelerator_failures: 1"), ("request=true","request=false")]:
            rc, result = self.simulate("--long", corrupt=change)
            self.assertEqual(rc,1,change)
            self.assertFalse(result["qualified"])

    def test_guard_stdin_and_cutoff(self):
        for temperature, rc in [(338,0),(420,42),("invalid",42)]:
            command = "timeout() { echo 'temperature: "+str(temperature)+"'; }\n"+qdc["GUARD"].replace("read stamp rest < /proc/uptime || return 1",clock)
            job = subprocess.run(["sh","-c",command,"guard","10","cat"], input=b" a"*7168,
                                 capture_output=True, timeout=8)
            self.assertEqual(job.returncode,rc)
            self.assertEqual(job.stdout,b"" if rc else b" a"*7168)

    def test_kills_on_rising_temperature(self):
        # The initial sensor is valid. The next sample reports 42 degrees.
        script = ('sample_index=0\n' + qdc["GUARD"].replace("read stamp rest < /proc/uptime || return 1",clock).replace('raw=$(timeout 3 dumpsys battery) || return 1',
                  'sample_index=$((sample_index+1)); raw="temperature: $((300+60*sample_index))"'))
        job = subprocess.run(["sh","-c",script,"guard","10","sleep","30"],capture_output=True,timeout=6)
        self.assertEqual(job.returncode,42)


if __name__ == "__main__":
    unittest.main()
