import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import numpy as np

import awq


class LayerTest(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.base = Path(self.temp.name)
        rng = np.random.default_rng(7)
        self.w = rng.normal(size=(16, 19)).astype("<f4")
        self.w[:, 0] *= 0.1
        x = rng.normal(size=(96, 19)).astype("<f4")
        x[:, 0] *= 32
        self.x, self.y = x[:64], x[64:]
        self.shifted = rng.normal(size=(32, 19)).astype("<f4")

    def test_tail_and_zero(self):
        w = np.array([[0, 1, 2, 15, -15], [0, 0, 0, 0, 0]], dtype="<f4")
        packed, step, zero = awq.pack(w, np.ones(5, dtype="<f4"), 4)
        self.assertEqual(packed[0, 0].tolist(), [0x10, 0xf2])
        self.assertEqual(packed[0, 1].tolist(), [0xf0, 0xff])
        np.testing.assert_array_equal(awq.unpack(packed, step, zero, 5), w)

    def test_export_reload(self):
        scale, report = awq.search(self.w, self.x, self.y, 8, 10)
        self.assertTrue(report["accepted"])
        self.assertLess(report["heldout_selected"]["mse"], report["heldout_baseline"]["mse"])
        out = self.base / "w.npz"
        awq.export(out, self.w, scale, report)
        with np.load(out, allow_pickle=False) as f:
            self.assertEqual(json.loads(f["report"].item()), report)
            rows = awq.unpack(f["q4"], f["step"], f["zero"], self.w.shape[1])
            prediction = (self.y / f["channel_scale"]) @ rows.T
            error = np.mean((prediction.astype(np.float64) - self.y @ self.w.T) ** 2)
            self.assertAlmostEqual(error, report["heldout_selected"]["mse"])
        with self.assertRaises(FileExistsError):
            awq.export(out, self.w, scale, report)

    def test_holdout_does_not_fit_and_regression_blocks_export(self):
        scale, _ = awq.search(self.w, self.x, self.y, 8, 10)
        alt, report = awq.search(self.w, self.x, self.shifted, 8, 10)
        np.testing.assert_array_equal(alt, scale)
        out = self.base / "w.npz"
        with self.assertRaisesRegex(ValueError, "regression"):
            awq.export(out, self.w, alt, report)
        self.assertFalse(out.exists())

    def test_invalid_inputs(self):
        with self.assertRaisesRegex(ValueError, "distinct"):
            awq.search(self.w, self.x, self.x.copy(), 8, 3)
        with self.assertRaisesRegex(ValueError, "width"):
            awq.search(self.w, self.x[:, 1:], self.y, 8, 3)
        p = self.base / "invalid.raw"
        p.write_bytes(b"123")
        with self.assertRaisesRegex(ValueError, "complete rows"):
            awq.read(p, 2)
        np.array([np.nan, 1], dtype="<f4").tofile(p)
        with self.assertRaisesRegex(ValueError, "nonfinite"):
            awq.read(p, 2)

    def test_raw_cli(self):
        self.w.tofile(self.base / "weights.f32")
        self.x.tofile(self.base / "calibration.f32")
        np.save(self.base / "heldout.npy", self.y)
        args = [sys.executable, "-B", awq.__file__, "weights.f32", "calibration.f32",
                "heldout.npy", "weights.npz", "--columns", "19", "--group", "8"]
        completed = subprocess.run(args, cwd=self.base, capture_output=True, check=True)
        self.assertTrue(json.loads(completed.stdout)["accepted"])
        args[3] = "model.gguf"
        failure = subprocess.run(args, cwd=self.base, capture_output=True)
        self.assertNotEqual(failure.returncode, 0)
        self.assertIn(b"GGUF input unsupported", failure.stderr)


if __name__ == "__main__":
    unittest.main()

