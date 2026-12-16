"""Contract checks for the CPU replay diagnostic."""
import unittest

from replay import compare, parse


def trace(last="b", teacher=8, prompt=2):
    return parse(f"0 8 5 3.25 0.0625 {teacher} 3.25 0a0b\n",
                 "load_ms=100 sha256=" + "a"*64 + "\n"
                 f"prompt_ids=[{prompt}, 3]\n"
                 "layer=0 stage=input hash=ignored\n"
                 "layer=1 stage=ffn hash=ignored\n"
                 "layer=0 stage=input hash=a\n"
                 f"layer=1 stage=ffn hash={last}\n"
                 "head_id=8 packed=3.25 scalar64=3.20 delta=0.05\n")


class ReplayTests(unittest.TestCase):
    def test_last_row_only(self):
        self.assertEqual(trace()[2][0]["layers"], {"0/input": "a", "1/ffn": "b"})
        self.assertIsNone(compare(trace(), trace())["first_activation"])

    def test_first_divergence_precedes_different_output(self):
        result = compare(trace(), trace(last="c"))
        self.assertEqual(result["first_activation"], {"step": 0, "layer_stage": "1/ffn"})
        self.assertEqual(result["token_mismatches"], 0)

    def test_different_inputs_are_rejected(self):
        for bad in [trace(teacher=1), trace(prompt=1)]:
            with self.assertRaises(ValueError):
                compare(trace(), bad)

    def test_incomplete_trace_rejected(self):
        with self.assertRaises(ValueError):
            parse("0 8 5 3.25 0.0625 8 3.25 0a0b", "")


if __name__ == "__main__":
    unittest.main()
