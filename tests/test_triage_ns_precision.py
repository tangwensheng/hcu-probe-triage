import json
import sys
import unittest
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
from unittest.mock import patch

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import check_ns_precision as cnp


class NsPrecisionTests(unittest.TestCase):
    def test_coefficients_cycle(self):
        self.assertEqual(len(cnp.coefficients(5)), 5)
        self.assertEqual(cnp.coefficients(5), cnp.QUINTIC)
        self.assertEqual(cnp.coefficients(7)[5], cnp.QUINTIC[0])

    def test_bf16_path_less_accurate_than_fp32(self):
        r = cnp.run((64, 64), seed=0, steps=5, device="cpu")
        hi = r["paths"]["high_fp32"]
        med = r["paths"]["medium_bf16"]
        self.assertEqual(len(med["steps"]), 5)
        for key in ("max_abs", "mean_abs", "max_rel", "md5"):
            self.assertIn(key, hi)
            self.assertIn(key, med)
        # bf16 NS must be less accurate than fp32 NS against the fp64 reference
        self.assertGreaterEqual(med["max_abs"], hi["max_abs"])
        self.assertGreater(r["medium_over_high_error_ratio"], 1.0)
        self.assertNotEqual(hi["md5"], med["md5"])
        # per-step md5s of the bf16 path must all differ (bf16 rounding each step)
        md5s = [s["md5"] for s in med["steps"]]
        self.assertEqual(len(set(md5s)), len(md5s))

    def test_non_square_and_transpose(self):
        y = cnp.newton_schulz(torch.randn(8, 4, dtype=torch.float64) * 0.02,
                              cnp.coefficients(5))
        self.assertEqual(tuple(y.shape), (8, 4))
        self.assertEqual(y.dtype, torch.float32)
        y2 = cnp.newton_schulz(torch.randn(4, 8, dtype=torch.float64) * 0.02,
                               cnp.coefficients(5))
        self.assertEqual(tuple(y2.shape), (4, 8))

    def test_cli_json_and_bad_args(self):
        with patch.object(sys, "argv", ["check_ns_precision", "--shape", "32x32",
                                        "--device", "cpu"]), redirect_stdout(StringIO()) as buf:
            self.assertEqual(cnp.main(), 0)
        r = json.loads(buf.getvalue())
        self.assertEqual(r["shape"], [32, 32])
        self.assertIn("paths", r)
        with patch.object(sys, "argv", ["check_ns_precision", "--shape", "0x32"]), \
                redirect_stdout(StringIO()) as buf:
            self.assertEqual(cnp.main(), 2)
        self.assertIn("error", json.loads(buf.getvalue()))


if __name__ == "__main__":
    unittest.main()
