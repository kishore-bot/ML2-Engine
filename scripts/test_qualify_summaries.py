"""Offline contract checks. Synthetic rows here are never qualification evidence."""
import json
from pathlib import Path
import runpy
import struct
import unittest

q = runpy.run_path(str(Path(__file__).with_name("qualify-summaries.py")))


def record(i=0):
    return dict(id=f"case{i}", document=f"A storm delayed project {i} until 17 May. Budget $1,500.",
                required=[["17 May", "May 17"], "storm"], forbidden=["3 May"])


def load(*items):
    return q["corpus"]("\n".join(map(json.dumps, items)).encode())


def report(n, last="generated", smoke=False):
    docs = load(*(record(i) for i in range(n)))
    output = b"The storm caused a delay until May 17."
    frames = (struct.pack("<I", len(output)) + output)*n
    stderr = "load_ms=3.4 sha256=" + "a"*64 + "\n"
    stderr += "summary_mode=generated\n"*(n-1) + f"summary_mode={last}\n"
    return q["evaluate"](docs, frames, stderr, smoke)


class SummaryTests(unittest.TestCase):
    def test_currency_and_minus(self):
        self.assertNotEqual(q["numbers"]("\u20b950"), q["numbers"]("$50"))
        self.assertEqual(q["numbers"]("\u22125"), {"-5"})
        self.assertEqual(q["numbers"]("why?5"), {"5"})

    def test_qualification(self):
        self.assertTrue(report(50)["model_only_lexical_pass"])
        self.assertFalse(report(49)["product_lexical_pass"])
        self.assertFalse(report(50, smoke=True)["product_lexical_pass"])

    def test_fallback_never_counts_as_generated(self):
        for mode in ("edited_generation", "source_extract"):
            r = report(50, mode)
            self.assertEqual(r["by_mode"][mode], {"count": 1, "passed": 1})
            self.assertFalse(r["model_only_lexical_pass"])
            self.assertTrue(r["product_lexical_pass"])

    def test_duplicate_input(self):
        with self.assertRaises(ValueError):
            load(record(), dict(record(), id="b", document=record()["document"].upper()+"  !!!"))
        with self.assertRaises(ValueError):
            load(record(), dict(record(1), id=" Case0 "))
        with self.assertRaises(ValueError):
            q["corpus"](b'{"id":"one","id":"two"}')

    def test_require_grounded_fact(self):
        for bad in ([], [""], [123], ["100 new jobs"], [[]]):
            with self.assertRaises(ValueError):
                load(dict(record(), required=bad))

    def test_typed_numbers(self):
        self.assertEqual(q["numbers"]("$1,500 3.14 -2 15% 12:30 2026-02-12"),
                         {"$1500", "3.14", "-2", "15%", "12:30", "2026-02-12"})
        doc = load(record())[0]
        for number in ("+17", "17.0", "1500", "17%", "1.7", "17:00", "3", "17/5"):
            r = q["score"](doc, f"The storm delayed work until 17 May, {number}.", "generated")
            self.assertFalse(r["passed"])
        self.assertTrue(q["score"](doc, "Storm delayed $1500 until May 17.", "generated")["passed"])

    def test_missing_forbidden_and_too_long(self):
        doc = load(record(3))[0]
        for answer in ("Storm on 3 May and 17 May.", "Stormy skies on 17 May.",
                       "Storm until 117 May.", "Storm on 17 May " + "very " * 64 + "late."):
            self.assertFalse(q["score"](doc, answer, "source_extract")["passed"])

    def test_broken_protocol(self):
        docs = load(record())[0:1]
        log = "load_ms=1 sha256=" + "f"*64 + "\nsummary_mode=generated\n"
        for buf in (b"", struct.pack("<I", 6)+b"hi", struct.pack("<I", 1)+b"hi"):
            with self.assertRaises(ValueError):
                q["evaluate"](docs, buf, log)
        with self.assertRaises(ValueError):
            q["evaluate"](docs, struct.pack("<I", 0), "")
        with self.assertRaises(ValueError):
            report(2, "unknown")


if __name__ == "__main__":
    unittest.main()
