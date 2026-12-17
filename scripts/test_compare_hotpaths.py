import contextlib
import importlib.util
import io
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch


spec = importlib.util.spec_from_file_location("hotpaths", Path(__file__).with_name("compare-hotpaths.py"))
bench = importlib.util.module_from_spec(spec)
spec.loader.exec_module(bench)


class Comparison(unittest.TestCase):
    def compare(self, bad=None):
        calls = []

        def run(binary, args, text, fused):
            case = binary.name, fused
            calls.append(case)
            signature = ["model", "[1]", [2, 3]]
            if bad == "output" and case == ("before", True):
                signature[2] = [2, 4]
            jobs = 9 if not fused or bad == case else 5
            return signature, dict(jobs=jobs, fused=2 if fused else 0)

        with tempfile.TemporaryDirectory() as tmp:
            paths = [Path(tmp)/name for name in ("before", "after")]
            for path in paths:
                path.write_bytes(path.name.encode())
            args = ["bench", *map(str, paths), "model", "--qkv", "--rounds", "4"]
            out = io.StringIO()
            with patch.object(sys, "argv", args), patch.object(bench, "run", run), \
                    patch.object(sys, "stdin", io.TextIOWrapper(io.BytesIO(b"test"))), \
                    contextlib.redirect_stdout(out):
                bench.main()
            return calls, json.loads(out.getvalue())

    def test_four_way_rotates_first_and_checks_both_builds(self):
        calls, result = self.compare()
        self.assertEqual(len(calls), 16)
        self.assertEqual(len(set(calls[::4])), 4)
        self.assertEqual(set(result["medians"]), {"before", "after", "before_combined", "combined"})
        for case in (("before", True), ("after", True), "output"):
            with self.subTest(case=case), self.assertRaises(ValueError):
                self.compare(case)
