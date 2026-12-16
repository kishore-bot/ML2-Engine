"""Offline tests of the Phase 61 scheduling and dispatch matrix."""
import argparse
import contextlib
import hashlib
import io
import json
from pathlib import Path
import runpy
import subprocess
import unittest
from unittest.mock import patch

driver = runpy.run_path(str(Path(__file__).with_name("schedule-arm.py")))
qual = driver["QUAL"]
model = driver["META"]["hashes"]["qwen.gguf"]
allowed = [0, 1, 2, 3]


def profile():
    def phase():
        workers = dict(join_ms=1, entry_wait_max_ms=1, caller_ms=1, peer_work_sum_ms=2,
                       peer_work_max_ms=1, peer_work_min_ms=0, active_peer_slots=2, wakeups=4,
                       capacity=4, static_jobs=0, jobs=2, width_changes=0, rebuilds=0, transition_ms=0)
        kernels = {op: dict(operation=op, format=fmt, path="dotprod_sdot", rows=1, tokens=1, calls=2)
                   for op, fmt in [("projection", "Q4_K"), ("head", "Q6_K")]}
        return dict(workers=workers, kernels=kernels, pool_threads=4, pinned_workers=0,
                    placement="os", placement_fallback=None, schedule="dynamic", compute_ms=10,
                    head_ms=2, logits_hash="af"*8, accelerator_calls=0, accelerator_failures=0)

    return dict(schema_version=1, lifecycle="fresh", model_sha256=model, backend="cpu",
                fallback_reason=None, allowed_cpus=allowed, prompt_tokens=4, generated=12,
                ended=False, output_sha256=hashlib.sha256(b"ok").hexdigest(),
                open=dict(bytes_read=qual["CHECKPOINT_BYTES"][model], pool_creation_ms=1), weight_bytes_read=0,
                resident_at_open=True, resident_at_end=True, requested_threads=4, final_threads=4,
                admitted_batch=4, prefill_batches=[4], ttft_ms=10, elapsed_ms=20,
                budgets=[dict(prompt_offset=0, generated=0, threads=4, batch=32)],
                arm_isa=dict(requested="auto", neon=True, dotprod=True, i8mm=False, fallback=None),
                prefill=phase(), decode=phase())


def stderr(row):
    return ("battery_deci_c=300\narm_config decode=0 gemm=0 cache=1 l1_bytes=32768\n"
            "prompt_ids=[1,2,3,4]\n" + "token_id=5\n"*12
            + "ml2_profile=" + json.dumps(row) + "\nbattery_deci_c=310\n")


class Schedule(unittest.TestCase):
    def test_selected_width_pairs_are_bounded_and_deduplicated(self):
        configs = driver["matrix"]("lfm", "threads", allowed, ["2:3", "2:3", "4:1"])
        self.assertEqual([key for key in configs if key.startswith("pair-")], ["pair-2-3"])
        for invalid in ("6:1", "0:4", "1", "1:1:1"):
            with self.assertRaises(ValueError):
                driver["matrix"]("smol", "baseline", allowed, [invalid])

    def test_independent_settings_and_format_specific_controls(self):
        for name in ("smol", "lfm", "qwen"):
            configs = driver["matrix"](name, "all", range(8))
            baseline = configs["baseline"]
            for phase in ("prefill", "decode"):
                self.assertEqual({c[phase] for c in configs.values()}, {1, 2, 3, 4, 6, 8})
            self.assertEqual("arm_q5pair" in configs, name == "smol")
            self.assertEqual("arm_q5x4" in configs, name == "smol")
            self.assertTrue({"fast", "pinned", "static", "arm_q6x4", "arm_gemm", "neon",
                             "i8mm", "dotprod", "arm_decode"} <= configs.keys())
            for key, cfg in configs.items():
                self.assertEqual(sum(cfg[k] != baseline[k] for k in cfg), int(key != "baseline"))
                args = argparse.Namespace(ml2="/cli", model="/m")
                cmd = driver["command"](args, cfg, "sequence")
                self.assertEqual(cmd[-4:], ["@stdin", 32, max(cfg["prefill"], cfg["decode"]), 1024])
                for flag in driver["SWITCHES"]:
                    self.assertIn(f"{flag}={int(flag == cfg['switch'])}", cmd)

    def test_dry_run_respects_allowed_mask_without_adb(self):
        stdout = io.StringIO()
        with patch.object(subprocess, "run", side_effect=AssertionError), contextlib.redirect_stdout(stdout):
            self.assertEqual(driver["main"](["--checkpoint", "smol", "--matrix", "threads",
                                             "--dry-run", "--allowed", "0,4-5"]), 0)
        result = json.loads(stdout.getvalue())
        self.assertEqual(result["allowed_cpus"], [0, 4, 5])
        self.assertEqual(result["configs"]["baseline"]["prefill"], 3)
        self.assertEqual(result["launches"], 30)
        for mask in ["", "0-8", "4-3", "N/A"]:
            with self.assertRaises(ValueError):
                driver["cpus"](mask)

    def test_no_silent_fallback_or_reduced_budget(self):
        args = argparse.Namespace(checkpoint="qwen")
        cfgs = driver["matrix"]("qwen", "all", allowed)

        def check(r, name="baseline"):
            return driver["validate"](args, "short", cfgs[name], allowed, b"ok\r\n", stderr(r))
        for field, wrong in [("final_threads", 2), ("weight_bytes_read", 1), ("allowed_cpus", [2]),
                             ("output_sha256", "0"*64), ("model_sha256", "1"*64)]:
            with self.subTest(field=field), self.assertRaises(ValueError):
                check({**profile(), field: wrong})
        for field, wrong in [("schedule", "static"), ("pool_threads", 3), ("kernels", {}),
                             ("logits_hash", "missing"), ("placement", "fast")]:
            row = profile()
            row["decode"][field] = wrong
            with self.subTest(field=field), self.assertRaises(ValueError):
                check(row)
        row = profile()
        for phase in ("prefill", "decode"):
            row[phase]["placement_fallback"] = "unknown_or_uniform_topology"
        self.assertTrue(check(row, "fast")[1]["excluded"])
        row = profile()
        row["arm_isa"].update(requested="i8mm", fallback="no_i8mm")
        self.assertTrue(check(row, "i8mm")[1]["excluded"])
        row["decode"]["kernels"]["head"]["path"] = "i8mm_smmla"
        with self.assertRaises(ValueError):
            check(row, "i8mm")

    def test_phase_budget_can_change_only_at_the_first_decode_step(self):
        cfg = driver["matrix"]("qwen", "threads", allowed)["prefill-2"]
        row = profile()
        row["prefill"]["pool_threads"] = 2
        row["prefill"]["workers"]["active_peer_slots"] = 1
        row["prefill"]["workers"]["width_changes"] = 1
        row["decode"]["workers"]["width_changes"] = 1
        row["budgets"][0]["threads"] = 2
        row["budgets"].append(dict(prompt_offset=4, generated=1, threads=4, batch=32))
        def check():
            driver["validate"](argparse.Namespace(checkpoint="qwen"), "short", cfg,
                               allowed, b"ok\n", stderr(row))
        check()
        row["decode"]["workers"]["rebuilds"] = 1
        with self.assertRaises(ValueError):
            check()
        row["decode"]["workers"]["rebuilds"] = 0
        row["budgets"][1]["generated"] = 2
        with self.assertRaises(ValueError):
            check()

    def test_mock_device_scores_drift_and_mirrored_order(self):
        def simulate(drift):
            trials = []

            def guard(args, command, seconds, stdin=None):
                if command[0] == "sha256sum":
                    return (model + " /model\n" + "f"*64 + " /ml2\n").encode(), ""
                self.assertEqual(stdin, b"The board voted to")
                self.assertIn("ML2_WARMUPS=0", command)
                row = profile()
                flags = dict(item.split("=") for item in command[1:-7])
                p, s = flags["ML2_PLACEMENT"], flags["ML2_SCHEDULE"]
                trials.append((p, s))
                for phase in ("prefill", "decode"):
                    row[phase].update(placement=p, schedule=s, pinned_workers=0 if p == "os" else 3)
                    row[phase]["workers"]["static_jobs"] = int(s == "static")
                if drift and s == "static":
                    row["decode"]["logits_hash"] = "ab"*8
                return b"ok\n", stderr(row)

            device = ["soc=SM7635", "abi=arm64-v8a", "Cpus_allowed_list:\t0-3"]
            stdout = io.StringIO()
            with patch.object(subprocess, "run", return_value=subprocess.CompletedProcess([], 0, b"device\n")), \
                    patch.dict(qual, guarded=guard), patch.dict(qual["bench"], hardware=lambda _: device), \
                    contextlib.redirect_stdout(stdout):
                rc = driver["main"](["--checkpoint", "qwen", "--serial", "mock", "--ml2", "/ml2",
                                    "--model", "/model", "--cases", "short", "--matrix", "placement"])
            result = json.loads(stdout.getvalue())
            self.assertEqual(len(trials), 8)
            self.assertEqual(trials[4:], trials[:4][::-1])
            self.assertEqual(rc, int(drift))
            self.assertEqual(result["parity_pass"], not drift)
            self.assertEqual("decode_median_ms" in result["summaries"][-1], not drift)

        simulate(False)
        simulate(True)


if __name__ == "__main__":
    unittest.main()
