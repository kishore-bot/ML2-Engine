import struct
import subprocess
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import long_context as lc


class LongContext(unittest.TestCase):
    @staticmethod
    def data(**extra):
        fields = dict(digest="0"*64, positions=512, vocab=2, batch=32, workspace_bytes=512,
                      prefix_bytes=0, tokens=512, new_rows=32, reused_rows=480, kv_bytes=320,
                      convolution_bytes=128, peak_kib=960, visits=128, packed_visits=0,
                      tiled_unpack_worker_ns=0)
        fields.update(extra)
        return (" ".join(f"{k}={v}" for k, v in fields.items()) + "\n").encode() + struct.pack("<2f", 2, 3)

    def test_rejects_dropped_bytes_and_accounting_errors(self):
        for b in (self.data()[:-1], self.data() + b"!", self.data(reused_rows=0),
                  self.data(peak_kib=0), self.data(kv_bytes=450), self.data(packed_visits=1),
                  self.data(workspace_bytes=513)):
            with self.assertRaises(ValueError):
                lc.parse(b, "fp16", 512, 512)

    def test_distinguishes_rounded_scores_from_top_token(self):
        a = lc.parse(self.data(), "fp16", 512, 512)
        b = lc.parse(self.data(tiled_unpack_worker_ns=200)[:-4] + struct.pack("<f", 3.5),
                     "tiled", 512, 512)
        self.assertEqual(lc.compare(a, b), dict(identical=False, same_top_id=True, max_abs=.5, mean_abs=.25))
        b[0]["batch"] = 16
        with self.assertRaises(ValueError):
            lc.compare(a, b)

    def test_variants_require_real_path_counters(self):
        for name in ("prefix", "tiled", "kv2", "kv4"):
            with self.assertRaises(ValueError):
                lc.parse(self.data(), name, 512, 512)
        r, _ = lc.parse(self.data(prefix_bytes=10, reused_tokens=480, new_rows=0,
                                  reused_rows=32, tokens=32), "prefix", 512, 522)
        self.assertEqual(r["reused_tokens"], 480)

    def test_device_path_uses_guard_and_separate_scores(self):
        args = SimpleNamespace(binary="/model tool", model="/file", serial="test", adb="adb")
        output = b"sample 1 330 3 70 - - 0 -\nsample 2 330 3 70 - - 0 -\n"
        proc = subprocess.CompletedProcess([], 0, stdout=output, stderr=self.data())
        with patch.object(lc.subprocess, "run", return_value=proc) as run:
            row, _ = lc.measure(args, 512, "fp16", 512)
            self.assertEqual(len(row["samples"]), 2)
            self.assertIn("dumpsys thermalservice", run.call_args.args[0][-1])
            proc.stdout = b"abort stale_telemetry\n"
            with self.assertRaisesRegex(ValueError, "stale_telemetry"):
                lc.measure(args, 512, "fp16", 512)
