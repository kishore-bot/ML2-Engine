"""Synthetic format fixtures for Phase 67. No QNN execution."""
import contextlib
import hashlib
import io
import json
from pathlib import Path
import struct
import tempfile
import unittest
from unittest.mock import patch

import htp_qualify as q


def capture(root, n, mode, blocked=-100, first=9, prediction=4):
    chunked, replay = mode.endswith("128"), mode.startswith("compare")
    bulk = n//128*128 if chunked else 0
    steps, calls = [], []
    for i in range(n+1):
        ar = 128 if i < bulk else 1
        start = i-i % ar
        if start == i:
            calls.append(f"htp_call={start} ar={ar} input_bytes=100 output_bytes=50 execute_ms=1")
        mask = "internal" if ar == 128 else "external"
        digest = "0"*16 if ar == 128 else q.mask_hash(i, blocked)
        token = first if i == 0 else 9 if i < n else 4
        line = (f"htp_step={i} input={token} top1={prediction if i == 0 else 4} score=3 top2=5 second=2 margin=1 "
                f"blocked_mask={0 if ar == 128 else blocked} kv_clipped=0 kv_max_error=0 kv_plane=0 "
                f"ar={ar} call_position={start} mask={mask} visible={i+1} mask_hash={digest} "
                f"logits_hash={i+1:016x} delta_hash={i+2:016x} kv_hash={i+2:016x}")
        if replay and i >= n-1:
            line += " expected=4 expected_score=3 gap=0 match=1"
        steps.append(line)
    summary = (f"backend=QNN_HTP prompt_tokens={n} generated={0 if replay else 2} ended=0 "
               f"setup_ms=1 ttft_ms=149 elapsed_ms=150 switch_ms={int(bool(bulk))} "
               f"execute_ms={len(calls)} total_ms=152 replay={int(replay)}")
    if chunked:
        calls.append(f"htp_prefill128_calls={n//128} ar1_tail={n%128}")
    out = steps + ["compared=2 mismatches=0 first_mismatch=-1"] if replay else ["4 4"]
    err = calls + ([] if replay else steps) + [summary]
    (root/f"{n}/{mode}.out").write_text("\n".join(out))
    (root/f"{n}/{mode}.err").write_text("\n".join(err))


class HtpEvidence(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        tmp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(tmp.cleanup)
        cls.root = root = Path(tmp.name)
        for n in q.LENGTHS:
            (root/str(n)).mkdir()
            for mode in q.MODES:
                capture(root, n, mode)

    def test_synthetic_bundle_and_pinned_inputs(self):
        root = self.root
        for f in ("ml2", "ml2-htp", "smol.gguf", "source.safetensors", "tokenizer.json"):
            (root/f).write_text("fake " + f)
        ids = list(range(q.cal.N))
        (root/"ids.json").write_text(json.dumps(ids))
        digest = hashlib.sha256(struct.pack("<8192I", *ids)).hexdigest()
        source = q.cal.sha(root/"source.safetensors")
        tokenizer = q.cal.sha(root/"tokenizer.json")
        checkpoint = q.cal.sha(root/"smol.gguf")
        for n in q.LENGTHS:
            (root/f"{n}/cpu.err").write_text(
                f"load_ms=2 sha256={checkpoint}\nprompt_ids={json.dumps([9]*n)}\nstop_ids=[1,2]")
            (root/f"{n}/cpu.out").write_text("\n".join(f"{i} 4 5 3 1 4 3 0123456789abcdef" for i in range(2)))
        for ar, offsets in ((1, q.cal.POINTS), (128, [0, 8064])):
            folder = root/f"ar{ar}"
            folder.mkdir()
            for name in ("model.onnx", "model.bin"):
                (folder/name).write_text(f"fake {ar} {name}")
            record = dict(model_sha256=q.cal.sha(folder/"model.onnx"), ids_sha256=digest,
                          context_sha256=q.cal.sha(folder/"model.bin"), source_sha256=source,
                          tokenizer_sha256=tokenizer, precision="W8A16", ar=ar, context=8192, graph="model",
                          calibration_source="document", calibration_positions=offsets)
            (folder/"compile.json").write_text(json.dumps(record))
            if ar == 1:
                checks = [dict(position=p, top1_match=True, kv_max_abs=0, logits_max_abs=0) for p in offsets]
                (folder/"prefill.json").write_text(json.dumps(dict(record, checks=checks, tokens=8192,
                                                                   quantized=False)))
                (folder/"input_list.txt").write_text("row\n"*len(checks))
                for i in range(len(checks)):
                    for kind in ("tokens", "position", "past", "mask"):
                        (folder/f"{kind}-{i}.raw").write_bytes(b"placeholder")

        def run():
            files = {p.relative_to(root).as_posix(): q.cal.sha(p) for p in root.rglob("*")
                     if p.is_file() and p.name != "manifest.json"}
            manifest = root/"manifest.json"
            manifest.write_text(json.dumps(dict(version=1, device="fake", driver="fake", precision="W8A16",
                                                runtime="fake", sha256=files, gguf_source_sha256=source,
                                                gguf_tokenizer_sha256=tokenizer)))
            out = io.StringIO()
            with patch.object(q, "SMOL", checkpoint), patch.object(q.cal, "check_feed"), \
                    contextlib.redirect_stdout(out):
                rc = q.main([str(root), "--manifest-sha256", q.cal.sha(manifest)])
            report = json.loads(out.getvalue())
            self.assertFalse(report["automatic_routing"] or report["hardware_qualified"])
            return rc, report

        rc, report = run()
        self.assertEqual(rc, 0, report["exclusions"])
        self.assertEqual([r["compare128"]["calls"] for r in report["cases"].values()], [128, 2, 3])
        self.assertEqual(report["shared_prompt_steps_checked"], 127+128)
        with self.assertRaisesRegex(ValueError, "untrusted"):
            q.artifacts(root, "0"*64)
        record["ids_sha256"] = "0"*64
        (root/"ar128/compile.json").write_text(json.dumps(record))
        rc, report = run()
        self.assertEqual(rc, 1)
        self.assertIn("calibration mismatch", report["exclusions"][0])

    def test_rejects_invalid_transitions_and_timing(self):
        for mode, ext, old, new in (
            ("compare128", "out", "visible=128 ", "visible=127 "),
            ("compare128", "out", "kv_clipped=0", "kv_clipped=1"),
            ("compare128", "out", "expected=4", "expected=5"),
            ("compare128", "out", "htp_step=128 ", "htp_step=127 "),
            ("compare128", "out", "mask=internal", "mask=external"),
            ("compare", "out", q.mask_hash(128, -100.), "a"*16),
            ("compare", "out", "score=3 ", "score=nan "),
            ("decode128", "err", "htp_call=128 ", "htp_call=129 "),
            ("decode128", "err", "ar1_tail=1", "ar1_tail=0"),
            ("decode", "err", "execute_ms=1\n", "execute_ms=2\n"),
            ("decode", "err", "total_ms=152", "total_ms=150"),
            ("decode128", "err", "ttft_ms=149", "ttft_ms=1"),
            ("decode", "out", "4 4", "4 5"),
        ):
            with self.subTest(old=old), tempfile.TemporaryDirectory() as d:
                path = Path(d)
                for suffix in ("out", "err"):
                    text = (self.root/f"129/{mode}.{suffix}").read_text()
                    if suffix == ext:
                        self.assertIn(old, text)
                        text = text.replace(old, new, 1)
                    (path/f"{mode}.{suffix}").write_text(text)
                with self.assertRaises(ValueError):
                    q.analyze(path, mode, 129, [9]*129 + [4, 4], [3., 3.], {}, [])

    def test_cross_capture_tensor_and_shared_prefix_drift(self):
        # Each modified run remains internally consistent. Only comparison
        # across captures can catch these changes.
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            for n in q.LENGTHS:
                (root/str(n)).mkdir()
                for mode in q.MODES:
                    capture(root, n, mode)
                    for ext in ("out", "err"):
                        trace = root/f"{n}/{mode}.{ext}"
                        text = trace.read_text()
                        if n == 128:
                            text = text.replace("kv_hash=0000000000000002", "kv_hash=0000000000000003")
                        if n == 129 and mode == "decode128":
                            text = text.replace("ar=128 input_bytes=100", "ar=128 input_bytes=120")
                        trace.write_text(text)
            result = dict(exclusions=[])
            with patch.object(q, "artifacts", return_value=(dict.fromkeys(
                    ("device", "driver", "runtime", "precision"), "synthetic"), b"")), \
                    patch.object(q, "cpu_reference", side_effect=lambda _, n, __: ([9]*n+[4, 4], [3., 3.])):
                q.audit(root, "", result)
            self.assertEqual(result["exclusions"], [
                "128/compare shared prompt state differs at 0",
                "129/decode128 AR128 tensor sizes differ across captures"])

    def test_all_modes_can_agree_but_disagree_across_lengths(self):
        for first, blocked, prediction, expected in (
                (9, -100, 6, ["129/compare shared prompt state differs at 0"]),
                (9, -99, 4, [f"129/{mode} AR1 mask differs across captures" for mode in q.MODES]),
                (8, -100.0, 6, [])):
            with self.subTest(first=first, blocked=blocked), tempfile.TemporaryDirectory() as d:
                root = Path(d)
                for n in q.LENGTHS:
                    (root/str(n)).mkdir()
                    for mode in q.MODES:
                        if n == 129:
                            capture(root, n, mode, blocked, first, prediction)
                        else:
                            capture(root, n, mode)

                def reference(_, n, __):
                    return [first if n == 129 else 9] + [9]*(n-1) + [4, 4], [3., 3.]

                result = dict(exclusions=[])
                with patch.object(q, "artifacts", return_value=(dict.fromkeys(
                        ("device", "driver", "runtime", "precision"), "synthetic"), b"")), \
                        patch.object(q, "cpu_reference", side_effect=reference):
                    q.audit(root, "", result)
                self.assertEqual(result["exclusions"], expected)

    def test_logits_and_committed_kv_drift_excluded(self):
        trace = self.root/"129/compare128.out"
        before = trace.read_text()
        try:
            trace.write_text(before.replace("logits_hash=0000000000000001", "logits_hash=123456789abcdef0")
                             .replace("kv_hash=0000000000000002", "kv_hash=123456789abcdef0"))
            result = dict(exclusions=[])
            with patch.object(q, "artifacts", return_value=(dict.fromkeys(
                    ("device", "driver", "runtime", "precision"), "synthetic"), b"")), \
                    patch.object(q, "cpu_reference", side_effect=lambda _, n, __: ([9]*n+[4, 4], [3., 3.])):
                q.audit(self.root, "", result)
            self.assertEqual(result["exclusions"], ["129/compare128 logits_hash differs at 0",
                                                    "129/compare128 kv_hash differs at 0"])
        finally:
            trace.write_text(before)


if __name__ == "__main__":
    unittest.main()
