import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
S = ROOT / "scripts"
sys.path.insert(0, str(S))
from check_tensor import inspect_pair
from repro_router import run
from router_config import audit
from trace_router import trace


class Tests(unittest.TestCase):
    def setUp(self):
        t = tempfile.TemporaryDirectory()
        self.addCleanup(t.cleanup)
        self.d = Path(t.name)

    def cfg(self, name, main="true", aux="true", other=8):
        p = self.d / name
        p.write_text(
            f"model:\n  transformer:\n    moe_router_fusion: {main}\n    moe_router_aux_loss_fusion: {aux}\n    topk: {other}\n"
        )
        return p

    def test_audit(self):
        a = self.cfg("a")
        b = self.cfg("b", "false")
        self.assertEqual(audit([a, b, self.cfg("c")])["status"], "config_only_matched")
        for bad in (
            self.cfg("both", "false", "false"),
            self.cfg("other", "false", "true", 7),
            self.cfg("same"),
        ):
            self.assertEqual(audit([a, bad])["status"], "review_changes")
        self.assertEqual(
            audit([a, b, self.cfg("restore", "false")])["status"], "review_changes"
        )
        with self.assertRaises(ValueError):
            audit([self.cfg("null", "true", "null")])

    def test_aba(self):
        spec = self.d / "spec"
        cfg = {
            "argv": ["bash", "launch"],
            "cwd": "/tmp/test",
            "host": "alias",
            "base": "/tmp/test",
            "devices": "0",
        }
        spec.write_text(json.dumps({"hcu": cfg, "nv": cfg, "seconds": 10}))
        a = self.cfg("a", aux="false")
        subprocess.run(
            [
                sys.executable,
                "-B",
                str(S / "aba_plan.py"),
                str(spec),
                "--runtime-a",
                str(a),
                "--change",
                "model.moe_router_fusion=false",
                "--out",
                str(self.d / "trial"),
            ],
            check=True,
        )
        for name in ("original", "variant", "restored"):
            plan = json.loads(
                (self.d / "trial" / ("trial-" + name) / "pair.json").read_text()
            )
            self.assertEqual(plan["nv"]["job"]["argv"], cfg["argv"])
            self.assertEqual(
                plan["hcu"]["job"]["argv"][-2:],
                [
                    "model.moe_router_fusion=" + str(name != "variant").lower(),
                    "model.moe_router_aux_loss_fusion=false",
                ],
            )

    def test_trace(self):
        m = self.d / "moe"
        m.mkdir()
        (m / "moe_utils.py").write_text(
            "def topk_routing_with_score_function(fused):\n if fused: return fused_topk_with_score_function()"
        )
        (self.d / "transformer_config.py").write_text(
            "if self.moe_router_aux_loss_fusion is None:\n self.moe_router_aux_loss_fusion = self.moe_router_fusion"
        )
        for value, expect in [
            ("self.config.moe_router_fusion and capable", True),
            ("self.config.moe_router_aux_loss_fusion", False),
            ("self.config.moe_router_fusion or capable", False),
            ("self.config.moe_router_fusion\n   flag=False", False),
        ]:
            (m / "router.py").write_text(
                "class TopKRouter:\n def routing(self):\n  if capable:\n   flag="
                + value
                + "\n   return topk_routing_with_score_function(fused=flag)"
            )
            r = trace(m)
            self.assertEqual(r["status"] == "static_candidate", expect)
            self.assertEqual(r["aux_inherits_main_at"], [2])

    def test_shift_and_odd_length(self):
        z = torch.eye(6)

        def f(x, b, k):
            return x[::2].repeat_interleave(2, dim=0).bool()

        rows = run(z, torch.zeros(6), 1, f)
        self.assertEqual([r["after_undo_vs_initial"] for r in rows], [0, 6, 0])
        self.assertTrue(
            all(r["odd_wrong"] == r["strict_score_violations"] == 3 for r in rows)
        )
        r = inspect_pair(f(z, None, 1)[:5], z.bool()[:5], 1)
        self.assertEqual(r["row_pattern"]["repeated_pairs"], [2, 0])

    def test_live_artifacts_if_present(self):
        root = ROOT / "result/glm53_triage_20261217"
        if not root.is_dir():
            self.skipTest("Local training evidence unavailable")
        a, b, c, d = [
            root / ("hcu10_" + name) / "runtime_config.yaml"
            for name in ("full01", "strict_off", "restore", "full_off")
        ]
        self.assertEqual(audit([a, b, c])["status"], "config_only_matched")
        self.assertTrue(audit([a, d])["comparisons"][0]["auxiliary_changed"])

        def read(side):
            (p,) = (root / side).rglob("*TopKRouter.forward.0.output.1.pt")
            return torch.load(p, map_location="cpu", weights_only=True)

        r = inspect_pair(read("hcu10_tensor02"), read("nv_tensor01"), 8)
        self.assertEqual(r["changed_tokens"], 69)
        self.assertEqual(r["row_pattern"]["repeated_pairs"][0], 64)
        print(r["row_pattern"])


if __name__ == "__main__":
    unittest.main()
