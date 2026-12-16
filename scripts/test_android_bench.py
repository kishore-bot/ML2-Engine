"""Offline checks. No Android device or ADB process needed."""
import argparse
import contextlib
import hashlib
import io
import json
import shlex
import subprocess
import sys
import runpy
import unittest
from pathlib import Path
from unittest.mock import patch

bench = runpy.run_path(str(Path(__file__).with_name("android-bench.py")))


class AndroidBench(unittest.TestCase):
    def setUp(self):
        self.args = argparse.Namespace(tokens=8, threads=2, cutoff=42, matrix=True, profile=False, ablate_arm=False, isolate=None,
                                       runs=5, split_decode=False, multi_token=False)
        self.log = ("battery_deci_c=330\nload_ms=51.0 sha256=" + "a"*64 +
                    "\nMetrics { prompt_tokens: 4, generated: 8, ended: false, "
                    "first_token: Some(2ms), elapsed: 9ms, final_threads: 2 }\n")

    def test_windows_adb_crlf_matches_linux_output(self):
        lf = bench["parse"]("ml2", b"hello\nthere\n", self.log.encode(), self.args)
        crlf = bench["parse"]("ml2", b"hello\r\nthere\r\n", self.log.replace("\n","\r\n").encode(), self.args)
        self.assertEqual(lf, crlf)

    def test_reference_without_internal_digest_requires_explicit_legacy_flag(self):
        self.args.batch, self.args.context = 32, 256
        data = dict(device="CPU", adaptive=False, thermal_budget_changes=0,
                    base_threads=2, batch=32, context=256, prompt_tokens=4, generated=8,
                    end_of_generation=False, load_ms=51, ttft_ms=2, elapsed_ms=9)
        def parse():
            return bench["parse"]("reference", b"ok\n",
                                  ("battery_deci_c=330\n"+json.dumps(data)).encode(), self.args)
        with self.assertRaises(ValueError):
            parse()
        self.args.legacy_reference = True
        self.assertEqual(parse()["sha256"], hashlib.sha256(b"ok").hexdigest())
        data["visible_sha256"] = "0"*64
        with self.assertRaises(ValueError):
            parse()

    def test_balanced_rotation(self):
        trials = list(bench["schedule"](self.args))
        self.assertEqual(len(trials), 25)
        for i in range(5):
            self.assertEqual(len({x[1] for x in trials[i::5]}), 5)
        for _, case, engine, trial in trials:
            if engine == "ml2":
                self.assertEqual(case, f"split{trial.split_decode}-multi{trial.multi_token}")

    def test_runtime_ablation_rejects_wrong_binary_and_streaming(self):
        self.args.matrix = False
        self.args.isolate = "qkv"
        self.args.runs = 3
        trials = list(bench["schedule"](self.args))
        self.assertEqual(len(trials), 9)
        for _, case, engine, args in trials:
            if engine != "ml2":
                continue
            expected = "none" if case == "current" else "qkv"
            self.assertEqual(args.disabled, expected)
            valid = self.log + f"ablation={expected}\nweight_bytes_read: 0,"
            bench["parse"]("ml2", b"hello\n", valid.encode(), args)
            for invalid in [self.log, valid.replace("read: 0", "read: 1"), valid.replace("ablation=", "ablation=x")]:
                with self.assertRaises(ValueError):
                    bench["parse"]("ml2", b"hello\n", invalid.encode(), args)

    def test_independent_arm_rotation(self):
        self.args.matrix = False
        self.args.ablate_arm = True
        self.args.runs = 9
        trials = list(bench["schedule"](self.args))
        self.assertEqual(len(trials), 81)
        for i in range(9):
            self.assertEqual(len({x[1] for x in trials[i::9]}), 9)
        expected = {
            "split0-multi0": "00000", "split1-multi0": "10000",
            "split0-multi1": "01000", "split1-multi1": "11000",
            "arm-decode": "11100", "arm-gemm": "11010",
            "arm-cache": "11001", "arm-all": "11111",
        }
        for _, case, engine, trial in trials:
            if engine == "ml2":
                flags = (trial.split_decode, trial.multi_token, *trial.arm_settings)
                self.assertEqual("".join(map(str, flags)), expected[case])

    def test_refuse_missing_or_ignored_arm_settings(self):
        self.args.ablate_arm = True
        self.args.arm_settings = (0, 0, 1)
        ack = "arm_config decode=0 gemm=0 cache=1 l1_bytes=0\n"
        for lines in ["", ack + ack, ack.replace("cache=1", "cache=0")]:
            with self.assertRaises(ValueError):
                bench["parse"]("ml2", b"hello\n", (self.log + lines).encode(), self.args)

    def test_missing_or_changed_l1_suppresses_cache_comparisons(self):
        for sizes in [(0, 0), (32768, 65536)]:
            rows = [dict(pair=1, case=case, engine="ml2", profile=dict(
                arm_config=dict(cache=1, l1_bytes=size)))
                for case, size in zip(("arm-cache", "arm-all"), sizes)]
            medians = {r["case"]: {} for r in rows}
            summary = bench["arm_summary"](rows, medians)
            self.assertIn("unavailable", summary["cache_measurement"])
            self.assertEqual(medians, {})
            self.assertEqual(summary["paired_effects"], {})

    def test_simulated_ablation_driver(self):
        argv = ["android-bench.py", "--serial", "fake", "--model", "/m", "--ml2", "/ml2",
                "--reference", "/ref", "--prompt", "a test", "--tokens", "8", "--ablate-arm"]
        def simulated_adb(cmd, **kwargs):
            if "ro.soc.model" in cmd[-1]:
                return subprocess.CompletedProcess(cmd, 0, b"soc=SM7635\n")
            args = shlex.split(cmd[-1])
            self.assertEqual(args[:5], ["sh", "-c", bench["GUARD"], "guard", "420"])
            if "/ref" in args:
                ref = dict(device="CPU", visible_sha256=hashlib.sha256(b"hello").hexdigest(),
                           adaptive=False, thermal_budget_changes=0, base_threads=2, batch=32,
                           context=512, prompt_tokens=4, generated=8, end_of_generation=False,
                           load_ms=20, ttft_ms=2, elapsed_ms=9)
                log = "battery_deci_c=325\n" + json.dumps(ref)
            else:
                env = dict(item.split("=", 1) for item in args if item.startswith("ML2_"))
                self.assertEqual(env["ML2_ARM_TILES"], "0")
                flags = [env["ML2_ARM_" + key] for key in ("DECODE", "GEMM", "CACHE")]
                log = self.log + "arm_config decode={} gemm={} cache={} l1_bytes=32768\n".format(*flags)
                if flags[0] == "1":
                    log = log.replace("elapsed: 9ms", "elapsed: 5.5ms")
            return subprocess.CompletedProcess(cmd, 0, b"hello\n", log.encode())

        output = io.StringIO()
        with patch.object(sys, "argv", argv), patch.object(subprocess, "run", simulated_adb), \
             contextlib.redirect_stdout(output):
            bench["main"]()
        result = json.loads(output.getvalue())
        self.assertEqual(len(result["trials"]), 81)
        self.assertTrue(result["arm"]["balanced_rotation"])
        self.assertEqual(result["arm"]["cache_measurement"], "available")
        effects = result["arm"]["paired_effects"]
        self.assertEqual(effects["arm-decode"]["control"], "split1-multi1")
        self.assertEqual(effects["arm-decode"]["decode_gain_pct"], 100)
        self.assertEqual(effects["split0-multi1"]["control"], "split0-multi0")

    def test_ablation_mode_disallows_manual_overrides(self):
        argv = ["android-bench.py", "--serial", "fake", "--model", "/m", "--ml2", "/ml2",
                "--reference", "/ref", "--prompt", "a test", "--ablate-arm"]
        with patch.object(subprocess, "run") as mock:
            for flag in ("--split-decode", "--multi-token", "--arm-tiles", "--matrix"):
                with patch.object(sys, "argv", [*argv, flag]), contextlib.redirect_stderr(io.StringIO()):
                    with self.assertRaises(SystemExit):
                        bench["main"]()
            mock.assert_not_called()

    def test_open_separate_from_first_token(self):
        out = bench["parse"]("ml2", b"hello\n", self.log.encode(), self.args)
        self.assertEqual((out["load_ms"], out["ttft_ms"], out["post_first_tokens_s"]), (51, 2, 1000))

    def test_phase_counters(self):
        self.args.profile = True
        counters = "jobs: 9, pinned_workers: 1, pool_threads: 2, shared_qkv_calls: 6, logits_hash: 15"
        log = self.log + counters + "\n" + counters
        row = bench["parse"]("ml2", b"hello\n", log.encode(), self.args)
        self.assertEqual(row["profile"]["shared_qkv_calls"]["decode"], 6)
        with self.assertRaises(ValueError):
            bench["parse"]("ml2", b"hello\n", self.log.encode(), self.args)

    def test_reject_unqualified_runs(self):
        for bad in ["420", "0", "missing"]:
            with self.assertRaises(ValueError):
                bench["parse"]("ml2", b"hello\n", self.log.replace("330", bad).encode(), self.args)


if __name__ == "__main__":
    unittest.main()
