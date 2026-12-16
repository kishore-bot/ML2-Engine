import hashlib
import json
from pathlib import Path
import struct
import tempfile
import unittest

import htp_calibration as c


class Calibration(unittest.TestCase):
    def test_full_document(self):
        ids = list(range(c.N))
        r = dict(context=c.N, tokens=c.N, quantized=False, model_sha256="model",
                 ids_sha256=hashlib.sha256(struct.pack("<8192i", *ids)).hexdigest(),
                 checks=[dict(position=p, top1_match=True, kv_max_abs=0., logits_max_abs=.0001)
                         for p in c.POINTS])
        c.verify_manifest(r, "model", ids)
        with self.assertRaises(ValueError):
            c.verify_manifest(r, "other", ids)
        with self.assertRaises(ValueError):
            c.verify_manifest(r, "model", ids[::-1])
        r["checks"][4]["kv_max_abs"] = float("nan")
        with self.assertRaises(ValueError):
            c.verify_manifest(r, "model", ids)
        r["checks"] = r["checks"][:2]
        with self.assertRaises(ValueError):
            c.verify_manifest(r, "model", ids)

    def test_short_only_context(self):
        r = dict(context=c.N, calibration_source="document", calibration_positions=c.POINTS)
        c.verify_compile(r)
        with self.assertRaises(ValueError):
            c.verify_compile(dict(r, snapshot_model="short.onnx"))
        with self.assertRaises(ValueError):
            c.verify_compile(dict(r, calibration_positions=[0, 9, 31]))

    def test_bad_ids(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "ids"
            for row in ([1, 2], [1]*c.N, [3]*(c.N-1) + [True], [0]*(c.N-1) + [49152]):
                p.write_text(json.dumps(row))
                with self.assertRaises(ValueError):
                    c.document(p)

    def test_live_and_future_rows(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            paths = {k: out/f"{k}-1.raw" for k in ("tokens", "position", "mask", "past")}
            line = " ".join(f"{k}:={v.name}" for k, v in paths.items())
            paths["tokens"].write_bytes(struct.pack("<i", 99))
            paths["position"].write_bytes(struct.pack("<i", 31))
            paths["mask"].write_bytes(bytes(4*31) + struct.pack("<f", -100.)*(c.N-32) + bytes(4))
            with paths["past"].open("wb") as f:
                f.truncate(60*(c.N-1)*768)
                with self.assertRaises(ValueError):
                    c.check_feed(out, 1, 31, 99, line)
                for j in range(60):
                    f.seek((j*(c.N-1)+30)*768)
                    f.write(struct.pack("<f", .125))
                f.flush()
                c.check_feed(out, 1, 31, 99, line)
                f.seek(31*768)
                f.write(struct.pack("<f", 1.))
                f.flush()
                with self.assertRaises(ValueError):
                    c.check_feed(out, 1, 31, 99, line)


if __name__ == "__main__":
    unittest.main()
