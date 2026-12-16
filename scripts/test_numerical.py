"""Contract tests for independent tokenization and teacher-forced comparisons."""
import unittest

from numerical import compare, reference

MODEL = "a" * 64
INFO = "prompt_ids=[1,4]\nstop_ids=[2,7]\nbos=1\n"
TENSORS = ("tensor 0 inp_embd 8 a 0.1\n"
           "tensor 0 attn_norm-0 8 b 0.2\n"
           "tensor 0 l_out-0 8 c 0.3\n")
REF = INFO + TENSORS + "0 8 5 3.25 0.0625 8 3.25 1\n"
LOG = (INFO + "load_ms=1 sha256=" + MODEL + "\n"
       "layer=0 stage=input hash=000000000000000a n=8 rms=0.1\n"
       "layer=0 stage=mixer_norm hash=000000000000000b n=8 rms=0.2\n"
       "layer=0 stage=ffn hash=000000000000000c n=8 rms=0.3\n"
       "head_id=8 packed=3.25 scalar64=3.20 delta=0.05\n")
OUT = "0 8 5 3.25 0.0625 8 3.25 0000000000000001\n"


def evaluate(ref=REF, out=OUT, log=LOG):
    return compare(*reference(ref, 1), out, log, MODEL)


class NumericalTests(unittest.TestCase):
    def test_preceding_prompt_batches_are_discarded(self):
        ref = REF.replace(TENSORS, TENSORS.replace("8 c", "8 d") + TENSORS)
        self.assertTrue(evaluate(ref)["exact"])

    def test_identity_or_history_drift_cannot_pass(self):
        for old, new in [("1,4", "1,5"), ("2,7", "2"), ("bos=1", "bos=-1"), (MODEL, "b"*64)]:
            with self.assertRaises(ValueError):
                evaluate(log=LOG.replace(old, new))
        with self.assertRaises(ValueError):
            evaluate(out=OUT.replace("0625 8", "0625 5"))

    def test_tensor_or_score_drift_blocks_matching_predictions(self):
        r = evaluate(REF.replace("8 c", "8 d"))
        self.assertFalse(r["exact"])
        self.assertEqual(r["first_activation"]["stage"], "0/ffn")
        self.assertIsNone(r["first_prediction"])
        r = evaluate(out=OUT.replace("0001", "0002"))
        self.assertEqual(r["first_score"], 0)
        self.assertFalse(r["exact"])

    def test_teacher_history_survives_a_different_prediction(self):
        r = evaluate(out="0 5 8 3.26 0.01 8 3.25 0000000000000002",
                     log=LOG.replace("head_id=8", "head_id=5"))
        self.assertEqual(r["first_prediction"], 0)
        self.assertEqual(r["steps"][0]["teacher_id"], 8)
        self.assertEqual(r["steps"][0]["ml2"]["margin"], 0.01)
        self.assertFalse(r["exact"])

    def test_reject_incomplete_or_invalid_comparisons(self):
        with self.assertRaises(ValueError):
            reference(REF, 2)
        for ref in [REF.replace("8 b", "7 b"), REF.replace("3.25", "nan"),
                    REF.replace("0.0625", "-1"), REF.replace(TENSORS, "")]:
            with self.assertRaises(ValueError):
                evaluate(ref)


if __name__ == "__main__":
    unittest.main()
