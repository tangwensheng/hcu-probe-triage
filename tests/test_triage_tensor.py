import json
import sys
import tempfile
import unittest
from pathlib import Path
from contextlib import redirect_stdout
from io import StringIO
from unittest.mock import patch

try:
    import torch
except ImportError:
    raise unittest.SkipTest("Tensor tests require torch")

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import check_tensor
from check_tensor import inspect_pair
from trace_router import trace


class TensorTests(unittest.TestCase):
    def test_routing(self):
        a = torch.tensor([[1, 0, 1], [1, 1, 0]], dtype=torch.bool)
        b = a.flip(1)
        r = inspect_pair(a, b, 2)
        self.assertEqual((r["unequal"], r["changed_tokens"], r["assignment_overlap"]), (2, 1, .75))
        self.assertEqual(r["examples"][0]["target_only"], [0])
        b[0] = False
        self.assertNotIn("assignment_overlap", inspect_pair(a, b, 2))
        with self.assertRaises(ValueError):
            inspect_pair(a.float(), b.float(), 2)

    def test_numeric(self):
        a = torch.tensor([1., 2.], dtype=torch.bfloat16)
        b = torch.tensor([0., 1.], dtype=torch.bfloat16)
        r = inspect_pair(a, b)
        self.assertEqual((r["max_relative_nonzero"], r["golden_zero_mismatches"]), (1., 1))
        self.assertAlmostEqual(r["cosine"], 2 / 5**.5)
        self.assertFalse(inspect_pair(torch.tensor(-0.), torch.tensor(0.))["bitwise_equal"])
        self.assertTrue(inspect_pair(a, a)["bitwise_equal"])
        with self.assertRaises(ValueError):
            inspect_pair(a, b[:1])
        with self.assertRaises(ValueError):
            inspect_pair(a, b.float())
        a[0] = float("inf")
        self.assertEqual(inspect_pair(a, b)["status"], "nonfinite")

    def test_cli(self):
        with tempfile.TemporaryDirectory() as tmp:
            paths = [str(Path(tmp) / f"{i}.pt") for i in range(2)]
            for i, path in enumerate(paths):
                torch.save(torch.tensor([[i, 1-i]], dtype=torch.bool), path)
            with patch.object(sys, "argv", ["check_tensor", *paths, "--router-top-k", "1"]), redirect_stdout(StringIO()) as buf:
                self.assertEqual(check_tensor.main(), 0)
            self.assertEqual(json.loads(buf.getvalue())["assignment_overlap"], 0)

    def test_missing_source_chain(self):
        with tempfile.TemporaryDirectory() as tmp:
            for name in ("router.py", "moe_utils.py"):
                (Path(tmp) / name).write_text("# moe_router_fusion")
            self.assertIsNone(trace(Path(tmp))["conditional_bridge_override"])


if __name__ == "__main__":
    unittest.main()
