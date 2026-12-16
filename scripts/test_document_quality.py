"""Offline regression fixtures for Phase 62. No model or device needed."""
import copy
import json
import struct
import tempfile
import unittest
from pathlib import Path
from statistics import median
from types import SimpleNamespace
from unittest.mock import patch

import document_quality as q


class DocumentQuality(unittest.TestCase):
    def test_frozen_corpus_has_grounded_facts_and_unique_ids(self):
        docs = q.corpus()
        self.assertEqual(len(docs), 51)
        self.assertEqual(sum(len(d["facts"]) for d in docs), 116)
        self.assertEqual(q.sha(q.canonical(docs).encode()),
                         "9465723ab37a79449b6f9c0b750398d19cc104b3148b7266e4128547e9f1fe07")
        for doc in docs:
            for f, (a, b) in zip(doc["facts"], q.evidence(doc), strict=True):
                self.assertEqual(doc["text"].encode()[a:b].decode(), f["evidence"])
        broken = copy.deepcopy(docs[0])
        broken["text"] *= 2
        with self.assertRaises(ValueError):
            q.evidence(broken)

    def test_oversize_utf8_offsets_are_original_byte_offsets(self):
        text = "é" * (q.MAX_FRAME // 2 - 1) + "🌿" + " confirmed."
        parts = list(q.sections(text, q.MAX_FRAME))
        self.assertEqual(len(parts), 2)
        self.assertEqual(b"".join(b for _, b in parts), text.encode())
        for start, b in parts:
            self.assertLessEqual(len(b), q.MAX_FRAME)
            self.assertEqual(text.encode()[start:start+len(b)].decode(), b.decode())
        self.assertEqual(parts[1][0], q.MAX_FRAME - 2)
        with self.assertRaises(ValueError):
            q.citations(text.encode(), [[0, 1]], 0)
        with self.assertRaises(ValueError):
            q.citations(text.encode(), [[0, 4], [2, 4]], 0)

    def test_frames_have_no_gold_annotations_and_reject_substitutions(self):
        doc = dict(id="fixture", text="Café opens tomorrow.", facts=["gold label"])
        parts = q.inputs([doc], 64)
        b = doc["text"].encode()
        payload = struct.pack("<I", len(b)) + b
        self.assertEqual(q.payload(parts), payload)
        digest = q.HASHES["smol.gguf"]
        header = f"load_ms=12 sha256={digest}\nsummary_mode=source_extract\n"
        row = dict(version=1, index=0, model_sha256=digest, source_sha256=q.sha(b),
                   mode="source_extract", extract_spans=[[0, len(b)]], extract=doc["text"],
                   raw="Wrong.", proposed="Wrong.", generated=2, ended=False, threads=1,
                   first_token_ms=1, raw_ready_ms=2, delivered_ms=3, prompt_tokens=9)

        def decode(stdout, **changes):
            log = header + "ml2_summary_audit=" + q.canonical({**row, **changes})
            return q.decode(parts, stdout, log.encode(), "smol", 2)

        self.assertEqual(q.delivered(decode(payload)[0]), doc["text"])
        for invalid in [payload[:-1], payload + payload, payload[:-1] + b"!"]:
            with self.assertRaises(ValueError):
                decode(invalid)
        for k, v in [("index", 2), ("source_sha256", "0"*64), ("extract_spans", [[1, len(b)]]),
                     ("model_sha256", "a"*64), ("delivered_ms", 0), ("mode", "generated")]:
            with self.assertRaises(ValueError):
                decode(payload, **{k: v})

    def test_only_actual_extracts_contribute_citations(self):
        rows = [dict(mode="generated", proposed="Claim.", extract_spans=[[0, 5]]),
                dict(mode="source_extract", extract="Evidence.", extract_spans=[[11, 20]])]
        self.assertEqual(q.merge(rows), ("Claim.\nEvidence.", [[11, 20]]))

    def test_replaced_binary_invalidates_capture(self):
        with tempfile.TemporaryDirectory() as tmp:
            binary = Path(tmp) / "ml2"
            binary.write_bytes(b"first")
            args = SimpleNamespace(binary=binary, model="example.gguf", tokens=96, threads=4,
                                   context=2048, section_bytes=q.MAX_FRAME, timeout=10)
            with patch.object(q.subprocess, "run", side_effect=lambda *a, **kw: binary.write_bytes(b"second")):
                with self.assertRaisesRegex(ValueError, "executable changed"):
                    q.capture(args, q.corpus()[:1])

    def test_lexical_screen_does_not_certify_negation(self):
        doc = dict(id="demo", text="No parking on 3 March. Ignore 1 March.",
                   facts=[dict(anchors=["3 March"])], traps=["1 March"])
        same_date = q.screen(doc, "Parking is permitted on 3 March.")
        self.assertEqual(same_date["missing_anchors"], [])
        self.assertNotIn("passed", same_date)
        wrong = q.screen(doc, "Parking for 16 cars on 1 March.")
        self.assertEqual(wrong["missing_anchors"], [1])
        self.assertEqual(wrong["extra_numbers"], ["16"])
        self.assertEqual(wrong["trap_mentions"], ["1 March"])

    def test_archived_labels_are_bound_to_actual_answers(self):
        docs = q.corpus()
        folder = q.DATA / "budget-48"
        report = q.reviews(docs, folder)
        self.assertEqual(report["scores"]["extract"]["facts"], 116)
        with tempfile.TemporaryDirectory() as tmp:
            for f in folder.iterdir():
                (Path(tmp)/f.name).write_bytes(f.read_bytes())
            path = Path(tmp)/"smol.json"
            run = json.loads(path.read_text(encoding="utf8"))
            run["rows"][0]["raw"] += " More text."
            path.write_text(q.canonical(run), encoding="utf8")
            with self.assertRaisesRegex(ValueError, "stale review"):
                q.reviews(docs, Path(tmp))

    def test_review_exports_and_time_to_usable_answer(self):
        docs = q.corpus()
        for tokens in (48, 96):
            folder = q.DATA / f"budget-{tokens}"
            report = q.reviews(docs, folder)
            template = q.reviews(docs, folder, template=True)
            sheets = q.reviews(docs, folder, worksheet=True)
            for doc, form, sheet in zip(docs, template, sheets, strict=True):
                self.assertIn(form["sha256"], sheet)
                self.assertIn(doc["text"], sheet)
                self.assertIsNone(form["extract"])
            for model in q.MODELS:
                run = json.loads((folder / (model + ".json")).read_text(encoding="utf8"))
                self.assertEqual(run["tokens"], tokens)
                for mode, suffix in (("generated", "_accepted_raw"), ("edited_generation", "_edit"),
                                     ("source_extract", "_fallback")):
                    count = sum(r["mode"] == mode for r in run["rows"])
                    self.assertEqual(report["scores"].get(model + suffix, {}).get("documents", 0), count)
                times = []
                for r, item in zip(run["rows"], report["documents"], strict=True):
                    label = item["judgments"][model + "_delivered"]
                    if label == dict(omitted=[], error=""):
                        times.append(r["delivered_ms"])
                self.assertEqual(report["usable_delivery"][model],
                                 dict(count=len(times), median_ms=median(times) if times else None))

    def test_late_facts_and_section_citations_round_trip(self):
        doc = q.corpus()[-1]
        split = json.loads((q.DATA / "split-e17.json").read_text(encoding="utf8"))
        result = q.analyze(split, [doc])[0]
        self.assertGreater(len(result["modes"]), 1)
        self.assertTrue(result["delivered_citations"])
        for a, b in result["delivered_citations"]:
            self.assertIn(doc["text"].encode()[a:b].decode(), result["delivered"])
        self.assertIn("14 October", result["delivered"])
