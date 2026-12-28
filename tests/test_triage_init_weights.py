import json
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import check_init_weights as ciw


def tensor(dtype="torch.bfloat16", shape=(4, 8), maximum=0.1, minimum=-0.1):
    return {"type": "torch.Tensor", "dtype": dtype, "shape": list(shape),
            "Max": maximum, "Min": minimum}


def make_dump(path, params):
    doc = {"task": "statistics", "level": "L0", "data": {}}
    for name, p in params.items():
        doc["data"][name] = {"parameters": {p[0]: tensor(*p[1:])}}
    Path(path).write_text(json.dumps(doc))


class InitWeightTests(unittest.TestCase):
    def test_identical(self):
        with tempfile.TemporaryDirectory() as tmp:
            a, b = Path(tmp) / "a.json", Path(tmp) / "b.json"
            params = {"m1": ("weight", "torch.bfloat16", (4, 8), 0.1, -0.1),
                      "m2": ("dt_bias", "torch.float32", (2,), -2.25, -6.9)}
            make_dump(a, params)
            make_dump(b, params)
            with patch.object(sys, "argv", ["check_init_weights", str(a), str(b)]), \
                    redirect_stdout(StringIO()) as buf:
                self.assertEqual(ciw.main(), 0)
            r = json.loads(buf.getvalue())
            self.assertTrue(r["weights_identical"])
            self.assertEqual((r["paired"], r["identical"], r["mismatched_params"]), (2, 2, 0))
            self.assertEqual(r["target_digest"], r["golden_digest"])

    def test_mismatch_and_missing(self):
        with tempfile.TemporaryDirectory() as tmp:
            a, b = Path(tmp) / "a.json", Path(tmp) / "b.json"
            make_dump(a, {"m1": ("weight", "torch.bfloat16", (4, 8), 0.11572265625, -0.1),
                          "m2": ("weight", "torch.bfloat16", (4, 8), 0.1, -0.1)})
            make_dump(b, {"m1": ("weight", "torch.bfloat16", (4, 8), 0.1171875, -0.1),
                          "m3": ("weight", "torch.bfloat16", (4, 8), 0.1, -0.1)})
            with patch.object(sys, "argv", ["check_init_weights", str(a), str(b)]), \
                    redirect_stdout(StringIO()) as buf:
                self.assertEqual(ciw.main(), 1)
            r = json.loads(buf.getvalue())
            self.assertFalse(r["weights_identical"])
            self.assertEqual(r["mismatched_params"], 1)
            self.assertEqual(r["mismatched_examples"][0]["differing_fields"], ["max"])
            self.assertEqual(r["missing_in_golden_count"], 1)
            self.assertEqual(r["missing_in_target_count"], 1)
            self.assertNotEqual(r["target_digest"], r["golden_digest"])

    def test_ignores_grads_and_rejects_non_statistics(self):
        with tempfile.TemporaryDirectory() as tmp:
            a, b = Path(tmp) / "a.json", Path(tmp) / "b.json"
            make_dump(a, {"m1": ("weight", "torch.bfloat16", (4, 8), 0.1, -0.1)})
            doc = json.loads(a.read_text())
            doc["data"]["m1"]["parameters_grad"] = {"weight": tensor(maximum=9.0, minimum=-9.0)}
            b.write_text(json.dumps(doc))
            with patch.object(sys, "argv", ["check_init_weights", str(a), str(b)]), \
                    redirect_stdout(StringIO()) as buf:
                self.assertEqual(ciw.main(), 0)
            self.assertTrue(json.loads(buf.getvalue())["weights_identical"])
            Path(b).write_text(json.dumps({"task": "statistics", "data": {}}))
            with patch.object(sys, "argv", ["check_init_weights", str(a), str(b)]), \
                    redirect_stdout(StringIO()):
                self.assertEqual(ciw.main(), 2)


if __name__ == "__main__":
    unittest.main()
