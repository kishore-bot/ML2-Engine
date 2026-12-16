"""Offline fixtures for qualify-arm.py. Every ADB operation is mocked."""
import contextlib
import hashlib
import io
import json
from pathlib import Path
import runpy
import shlex
import subprocess
import unittest
from unittest.mock import patch

driver = runpy.run_path(str(Path(__file__).with_name("qualify-arm.py")))


class Qualification(unittest.TestCase):
    def test_profile_validates_qwen_residency_and_rejects_drift(self):
        model = next(h for h in driver["BOS"] if h.startswith("b139949c"))
        size = driver["CHECKPOINT_BYTES"][model]
        self.assertEqual(driver["BOS"][model], 0)
        for mode in ("resident", "reload", "streaming"):
            args = driver["options"](["--serial", "fixture", "--model", "/m", "--ml2", "/ml2",
                                      "--mode", "profile", "--weights", mode])
            cmd = driver["ml2_command"](args, (2, 32))
            self.assertIn("ML2_WARMUPS=2", cmd)
            self.assertIn("ML2_TRIM_AFTER_WARMUP=1", cmd)
            self.assertIn(f"ML2_DEFER_RETENTION={int(mode == 'reload')}", cmd)
            self.assertIn(f"ML2_STREAM={int(mode == 'streaming')}", cmd)
            rows = []
            for i, label in enumerate(("fresh", "reused", "after_trim")):
                reload = size if mode != "streaming" and (i == 2 or (not i and mode == "reload")) else 0
                streamed = 2*size if mode == "streaming" else 0
                phase = dict(pool_threads=2, accelerator_calls=0, accelerator_failures=0,
                             kernels={"Q4_K": {}}, logits_hash="ab"*8)
                rows.append(dict(lifecycle=label, schema_version=1, model_sha256=model, prompt_tokens=32,
                                 generated=4, ended=False, output_sha256=hashlib.sha256(b"ok").hexdigest(),
                                 backend="cpu", fallback_reason=None, requested_threads=2, final_threads=2,
                                 admitted_batch=32, prefill_batches=[32], budgets=[dict(threads=2, batch=32)],
                                 prefill=phase, decode=phase.copy(), open=None if i else dict(bytes_read=size),
                                 load_ms=0 if i else 123, ttft_ms=100, elapsed_ms=200, reload_bytes=reload,
                                 streamed_bytes=streamed, weight_bytes_read=reload+streamed,
                                 resident_at_open=mode == "resident", resident_at_end=mode != "streaming"))

            def parse(records):
                log = "".join("ml2_profile=" + json.dumps(r) + "\n" for r in records)
                return driver["lifecycle_rows"](args, (2, 32), 32, model, b"ok\r\n", log)

            self.assertEqual(parse(rows), rows)
            with self.assertRaises(ValueError):
                parse(rows[:-1])
            for key, bad in (("model_sha256", "0"*64), ("fallback_reason", "unexpected"),
                             ("reload_bytes", 999), ("prompt_tokens", 31), ("prefill_batches", [16, 16]),
                             ("decode", dict(rows[1]["decode"], logits_hash="12"*8))):
                with self.subTest(mode=mode, key=key), self.assertRaises(ValueError):
                    parse([rows[0], {**rows[1], key: bad}, rows[2]])

    def simulate(self, *args, bos=0, replace=None, stop=None, drift=False):
        model_hash = next(h for h, b in driver["BOS"].items() if b == bos)
        self.calls = []
        self.commands = []
        self.prompts = []

        def fake(cmd, **kw):
            self.assertEqual(cmd[:3], ["adb", "-s", "fixture"])
            if cmd[3:] == ["get-state"]:
                return subprocess.CompletedProcess(cmd, 0, b"device\n")
            self.assertEqual(cmd[3:5], ["shell", "-T"])
            if "getprop" in cmd[-1]:
                return subprocess.CompletedProcess(cmd, 0, b"abi=arm64-v8a\nsoc=SM7635\n")
            if cmd[-1] == "sh -s":
                guard = shlex.split(kw["input"].decode())
                self.assertEqual((guard[0], guard[-1]), ("exec", "</dev/null"))
                guard = guard[1:-1]
            else:
                guard = shlex.split(cmd[-1])
            self.assertEqual(guard[:4], ["sh", "-c", driver["qdc"]["GUARD"], "guard"])
            self.assertLessEqual(int(guard[4]), 3600)
            command = guard[5:]
            self.assertIn("/m $gguf", command)
            temps = "battery_deci_c=305\nbattery_deci_c=315\n"
            if command[0] == "sha256sum":
                return subprocess.CompletedProcess(cmd, 0, model_hash.encode(), temps.encode())
            ref = command[0] == "/ref"
            self.commands.append(command)
            self.calls.append("reference" if ref else "ml2")
            prompt = command[3].encode() if ref else kw["input"]
            self.prompts.append(prompt)
            n = len(prompt) // 2 + bos
            out = b"drift" if drift and ref else b"ok"
            if ref:
                self.assertIn("--fixed", command)
                get = lambda flag: int(command[command.index(flag) + 1])
                data = dict(device="CPU", adaptive=False, thermal_budget_changes=0,
                            base_threads=get("--threads"), batch=get("--batch"), context=get("--context"),
                            prompt_tokens=n, generated=get("--tokens"), end_of_generation=False,
                            load_ms=50, ttft_ms=20000, elapsed_ms=270000,
                            visible_sha256=hashlib.sha256(out).hexdigest())
                log = json.dumps(data) + "\n"
            else:
                self.assertIn("ML2_BACKEND=cpu", command)
                self.assertEqual(command[-4], "@stdin")
                threads = int(command[-2])
                batch = int(next(f.split("=")[1] for f in command if f.startswith("ML2_BATCH=")))
                stats = (f"pool_threads: {threads}, jobs: 1, pinned_workers: 0, shared_qkv_calls: 0, "
                         "logits_hash: 77, accelerator_calls: 0, accelerator_failures: 0, ")
                log = (f"load_ms=100 sha256={model_hash}\n"
                       "arm_config decode=0 gemm=0 cache=0 l1_bytes=0\n"
                       f"admitted_batch={min(batch, n)} governor_batch={batch} workspace_bytes=1024\n"
                       f"Metrics {{ prompt_tokens: {n}, generated: {command[-3]}, ended: false, "
                       "first_token: Some(20s), elapsed: 270s, weight_bytes_read: 0, "
                       f"final_threads: {threads}, {stats}{stats} }}\n")
                if "stress" in command:
                    log += "benchmark_only=fixed_length_stop_ids_masked\n"
            log += temps
            if replace and not ref:
                log = log.replace(*replace)
            return subprocess.CompletedProcess(cmd, stop or 0, out + b"\n", log.encode())

        argv = ["--serial", "fixture", "--model", "/m $gguf", "--ml2", "/ml2",
                "--reference", "/ref", *args]
        sink = io.StringIO()
        with patch.object(subprocess, "run", fake), contextlib.redirect_stdout(sink):
            code = driver["main"](argv)
        return code, json.loads(sink.getvalue())

    def test_sweep_balances_controls_and_counts_bos(self):
        for bos in (0, 1):
            code, report = self.simulate("--ml2-cpu", "2:32", "4:64", "--reference-cpu", "3:16", bos=bos)
            self.assertEqual(code, 0, report)
            self.assertEqual(self.calls[:6], ["ml2", "ml2", "reference", "reference", "ml2", "ml2"])
            self.assertEqual(len(report["summaries"]), 18)
            self.assertEqual(report["summaries"][2]["threads"], 3)
            self.assertEqual(report["summaries"][2]["batch"], 16)
            for length, prompt in zip(driver["LENGTHS"], self.prompts[::6], strict=True):
                self.assertEqual(prompt, b" a" * (length - bos))
            self.assertFalse(report["sustained_pass"])

    def test_kernel_switches_are_independent_and_cpu_only(self):
        for q5, q6, tile in ((False, False, 4), (True, False, 1), (False, True, 8), (True, True, 2)):
            flags = (["--q5x4"] if q5 else []) + (["--q6x4"] if q6 else [])
            code, report = self.simulate("--lengths", "128", "--query-tile", str(tile), *flags)
            self.assertEqual(code, 0, report)
            self.assertEqual((report["q5x4"], report["q6x4"], report["query_tile"]), (q5, q6, tile))
            for engine, cmd in zip(self.calls, self.commands, strict=True):
                if engine == "ml2":
                    self.assertIn(f"ML2_ARM_Q5X4={int(q5)}", cmd)
                    self.assertIn(f"ML2_ARM_Q6X4={int(q6)}", cmd)
                    self.assertIn(f"ML2_QUERY_TILE={tile}", cmd)
                else:
                    self.assertFalse(any(arg.startswith("ML2_") for arg in cmd))

    def test_parity_failure_preserves_evidence_and_suppresses_medians(self):
        code, report = self.simulate("--lengths", "189", drift=True)
        self.assertEqual(code, 1)
        self.assertEqual(len(report["trials"]), 4)
        self.assertFalse(report["sweep_pass"])
        self.assertTrue(all(s["medians"] is None for s in report["summaries"]))

    def test_stress_cannot_qualify(self):
        code, report = self.simulate("--mode", "stress")
        self.assertEqual(code, 0, report)
        self.assertEqual(len(self.calls), 1)
        self.assertTrue(report["stress_pass"])
        self.assertFalse(report["sustained_pass"])

    def test_sustain_counts_decode_only(self):
        code, report = self.simulate("--mode", "sustain")
        self.assertEqual(code, 0, report)
        self.assertEqual(len(self.calls), 8)
        self.assertTrue(report["sustained_pass"])
        self.assertEqual(report["decode_seconds"], 2000)

    def test_rejects_missing_or_changed_controls(self):
        for pair in (("prompt_tokens: 7168", "prompt_tokens: 7167"), ("ended: false", "ended: true"),
                     ("elapsed: 270s", "elapsed: 280s"), ("battery_deci_c=315", ""),
                     ("battery_deci_c=315", "battery_deci_c=420"), ("admitted_batch=32", "admitted_batch=16"),
                     ("accelerator_calls: 0", "accelerator_calls: 1"), ("weight_bytes_read: 0", "weight_bytes_read: 1"),
                     ("pool_threads: 2", "pool_threads: 1"), ("arm_config decode=0", "arm_config decode=1"),
                     ("battery_deci_c=315", "benchmark_only=fixed_length_stop_ids_masked\nbattery_deci_c=315")):
            with self.subTest(pair=pair):
                code, report = self.simulate("--mode", "sustain", replace=pair)
                self.assertEqual(code, 1)
                self.assertEqual(len(self.calls), 1)
                self.assertFalse(report["sustained_pass"])

    def test_abort_without_retry(self):
        for status in (42, 124, 125):
            code, report = self.simulate("--mode", "stress", stop=status)
            self.assertEqual(code, 1)
            self.assertEqual(len(self.calls), 1)
            self.assertFalse(report["sustained_pass"])


if __name__ == "__main__":
    unittest.main()
