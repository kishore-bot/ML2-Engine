"""Host-only contract tests for Android PGO collection."""
from pathlib import Path
import runpy
import tempfile
import unittest

train = runpy.run_path(str(Path(__file__).with_name("android-pgo-train.py")))


class Training(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.out = Path(tmp.name)
        (self.out / "ml2-instrument").write_bytes(b"android")
        self.binary_hash = train["digest"](b"android").encode()
        (self.out / "instrument.sha256").write_bytes(self.binary_hash + b"  ml2-instrument\n")
        self.created = b"/data/local/tmp/ml2-pgo.12345678"
        self.calls = []
        self.buf = bytes(range(256))
        self.checkpoints = dict(train["CHECKPOINTS"])
        self.models = {"smol": "/smol", "lfm": "/lfm"}

    def remote(self, cmd, *args, prompt=None):
        self.calls.append((cmd, args))
        if cmd == "sha256sum":
            return self.binary_hash if args[0] == "/binary" else train["digest"](self.buf).encode()
        if cmd == "getprop":
            return b"arm64-v8a"
        if cmd == "mktemp":
            return self.created
        if cmd == "sh":
            self.assertEqual(args[1], train["GUARD"])
            self.assertIn("ML2_BACKEND=cpu", args)
            self.assertTrue(prompt)
            model = args[args.index("/binary")+1].lstrip("/")
            return b"text", (f"load_ms=23 sha256={self.checkpoints[model]}\n"
                             "Metrics { prompt_tokens: 7, generated: 5 }").encode()
        if cmd == "stat":
            return b"256"
        if cmd == "cat":
            return self.buf
        self.assertIn(cmd, ("rm", "rmdir"))

    def run_training(self):
        train["collect"](self.out, self.remote, "/binary", self.models)

    def test_valid_run(self):
        self.run_training()
        self.assertEqual(len((self.out / "raw.sha256").read_text().splitlines()), 4)
        self.assertEqual(sum(cmd == "rm" for cmd, _ in self.calls), 4)
        self.assertEqual(self.calls[-1], ("rmdir", (self.created.decode(),)))
        self.assertEqual((self.out / "raw/lfm-document.profraw").read_bytes(), self.buf)

    def test_wrong_binary_rejected_before_staging(self):
        self.binary_hash = b"wrong"
        with self.assertRaises(ValueError):
            self.run_training()
        self.assertEqual(len(self.calls), 1)

    def test_wrong_model_discards_manifest(self):
        self.checkpoints["smol"] = "0" * 64
        with self.assertRaises(ValueError):
            self.run_training()
        self.assertFalse((self.out / "raw.sha256").exists())
        self.assertEqual(self.calls[-1][0], "rmdir")

    def test_partial_transfer(self):
        self.buf = b"short"
        with self.assertRaises(ValueError):
            self.run_training()
        self.assertFalse((self.out / "raw.sha256").exists())
        self.assertEqual([cmd for cmd, _ in self.calls[-2:]], ["rm", "rmdir"])

    def test_invalid_temp_path_blocks_cleanup(self):
        self.created = b"/data/local/tmp"
        with self.assertRaises(ValueError):
            self.run_training()
        self.assertFalse(any(c in ("rm", "rmdir") for c, _ in self.calls))


if __name__ == "__main__":
    unittest.main()
