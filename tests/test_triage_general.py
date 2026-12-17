"""General diagnostics, negative controls and cross-model regression."""

import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import torch

ROOT = Path(__file__).resolve().parents[1]
S = ROOT
sys.path.insert(0, str(S / "scripts"))
import plan_capture
import workflow
from diagnose import diagnose, measure, next_step
from focus_plan import plan
from interventions import audit, eligibility
from replay_op import replay
from trace_boundary import trace

POLICY = {"default": {"atol": 1e-4, "rtol": 0}}


class General(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)

    def manifest(self, name, values):
        d = self.root / name
        d.mkdir()
        events = []
        for i, v in enumerate(values):
            role = "input" if i % 2 == 0 else "output"
            m = f"layer{i // 2}"
            events.append(
                {
                    "step": 2,
                    "rank": 3,
                    "parallel": "tp3",
                    "microbatch": 4,
                    "direction": "backward",
                    "stage": "backward",
                    "call": 1,
                    "slot": role + ".0",
                    "role": role,
                    "name": m,
                    "file": "data.pt",
                    "key": str(i),
                    "probe_call": f"Module.0.{name}.{m}.backward.1",
                }
            )
        torch.save({str(i): v for i, v in enumerate(values)}, d / "data.pt")
        p = d / "manifest.json"
        p.write_text(json.dumps({"events": events}))
        return p

    def test_boundary_order_and_plan(self):
        x = torch.tensor([1.0, 2.0, 3.0])
        t = self.manifest("target", [x + 1e-6, x.flip(0), x.flip(0), x * 20])
        g = self.manifest("golden", [x] * 4)
        r = diagnose(t, g, POLICY)
        self.assertEqual(
            [
                r[k]
                for k in ("first_difference", "first_exceeded", "largest_amplification")
            ],
            [0, 1, 3],
        )
        spec = json.loads((S / "assets/pair.example.json").read_text())
        jobs = plan(spec, r, "new")
        for side, name in (("hcu", "target"), ("nv", "golden")):
            probe = jobs[side]["job"]["probe"]
            self.assertEqual(
                probe["tensor"]["list"], [f"Module.0.{name}.layer0.backward.1"]
            )
            self.assertEqual((probe["step"], probe["rank"]), ([2], [3]))
        r["next"]["probe"]["tensor"]["scope"] = ["bad"]
        with self.assertRaises(ValueError):
            plan(spec, r, "bad")

    def test_exact_and_signature(self):
        x = torch.zeros(3)
        self.assertTrue(measure(x, x + 1e-6, POLICY["default"], True)["exceeded"])
        self.assertTrue(measure(x, x.long(), {}, False)["exceeded"])
        self.assertIsNone(measure(x + 1, x, POLICY["default"], False)["relative_l2"])
        self.assertTrue(
            measure(
                x + 1, x + 2, {"atol": 10, "rtol": 0, "max_relative_l2": 0.1}, False
            )["exceeded"]
        )
        self.assertTrue(
            measure(
                torch.tensor([1.0, -1.0]),
                torch.tensor([-1.0, 1.0]),
                {"atol": 10, "rtol": 0, "min_cosine": 0.99},
                False,
            )["exceeded"]
        )

    def test_no_pairing_by_guess(self):
        t = self.manifest("target", [torch.ones(1)])
        g = self.manifest("golden", [torch.ones(1)])
        obj = json.loads(g.read_text())
        obj["events"][0]["rank"] = 4
        g.write_text(json.dumps(obj))
        with self.assertRaises(ValueError):
            diagnose(t, g, POLICY)

    def test_source_and_api(self):
        file = self.root / "src.py"
        file.write_text(
            "raise RuntimeError()\nclass Block:\n def forward(self,x):\n  if self.cfg.fast:\n   return fast(x)\n  else:\n   return slow(x)\n"
        )
        r = trace(file, "Block.forward")
        self.assertEqual(r["calls"][1]["guards"], ["not (self.cfg.fast)"])
        e = json.loads(self.manifest("target", [torch.ones(1)]).read_text())["events"][
            0
        ]
        e.update(
            probe_call="Torch.sigmoid.1.forward",
            direction="forward",
            stage="forward",
            role="output",
        )
        self.assertEqual(next_step(e, "observed")["probe"]["level"], "L1")
        e.update(role="input")
        self.assertNotIn("probe", next_step(e, "observed"))
        e.update(producer_call="Module.0.Block.forward.3", producer_index=3)
        self.assertEqual(
            next_step(e, "observed")["probe"]["tensor"]["list"], [e["producer_call"]]
        )
        for stage in ("rollout", "reward", "optimizer", "data", "communication"):
            e.update(stage=stage)
            self.assertNotIn("probe", next_step(e, "observed"))

    def test_replay(self):
        torch.manual_seed(8)
        x = torch.randn(2, 3)
        w = torch.randn(5, 3)
        for name, args in (
            ("linear", [x, w]),
            ("matmul", [x, w.T]),
            ("rms_norm", [x, torch.ones(3)]),
            ("gelu", [x]),
            ("silu", [x]),
            ("softmax", [x]),
            ("sdpa", [x[None, None]] * 3),
        ):
            r = replay(name, args, "cpu", "float64")
            self.assertTrue(r["a_vs_restored"]["bitwise_equal"])
        r = replay(
            "linear", [x, w], "cpu", "float64", grad=torch.ones(2, 5), observed=x
        )
        self.assertEqual(r["status"], "training_output_not_reproduced")

    def test_other_model_aba(self):
        key = "model.fast_attention"
        experiment = {
            "module": "Module.0.Attention.forward.0",
            "slot": "output.0",
            "key": key,
            "runtime_key": "model.transformer.fast_attention",
            "before": True,
            "after": False,
        }
        with self.assertRaises(ValueError):
            eligibility(
                experiment,
                experiment["module"],
                {
                    "input.0": {"bitwise_equal": False},
                    "output.0": {"bitwise_equal": False},
                },
            )
        root = self.root / "experiment"
        base = root / "tensor/hcu"
        base.mkdir(parents=True)

        def yaml(value):
            return (
                "model:\n  transformer:\n    fast_attention: "
                + str(value).lower()
                + "\n"
            )

        (base / "runtime_config.yaml").write_text(yaml(True))
        spec = json.loads((S / "assets/pair.example.json").read_text())
        spec["hcu"]["argv"] = ["train", key + "=true"]

        def train(folder, cfg, stage, probe, wait, plans):
            p = root / stage
            value = stage != "variant"
            self.assertEqual(
                plans["hcu"]["job"]["argv"][-1], key + "=" + str(value).lower()
            )
            for side in ("hcu", "nv"):
                d = p / side
                d.mkdir(parents=True)
                (d / "runtime_config.yaml").write_text(yaml(value))
                loss = 2 if side == "hcu" and value else 1
                (d / "train.log").write_text(
                    f"iteration 1/1 | consumed samples: 1 | learning rate: 0.1 | global batch size: 1 | lm loss: {loss} | grad norm: 0.4 | number of skipped iterations: 0 | number of nan iterations: 0 |"
                )
            return p

        with patch.object(workflow, "train", train):
            self.assertEqual(
                workflow.regress(
                    root, {"spec": spec, "experiment": experiment, "atol": 0.01}, 5
                ),
                "descriptive_only",
            )
        b = root / "variant/hcu/runtime_config.yaml"
        b.write_text(yaml(False) + "other: 8\n")
        self.assertEqual(
            audit([base / "runtime_config.yaml", b], experiment)["status"],
            "review_changes",
        )

    def test_equal_norm_stats(self):
        p = self.root / "table.csv"
        names = "NPU Name,Bench Name,NPU Tensor Shape,Bench Tensor Shape,NPU Dtype,Bench Dtype,NPU l2norm,Bench l2norm,NPU max,Bench max,NPU min,Bench min,NPU mean,Bench mean,NormRelativeErr,Result"
        lines = [names]
        for slot in ("input", "output"):
            key = f"Module.0.Linear.forward.0.{slot}.0"
            lines.append(
                f"{key},{key},[2],[2],float,float,5,5,4,4,{3 if slot == 'input' else -3},3,{3.5 if slot == 'input' else 0.5},3.5,0,pass"
            )
        p.write_text("\n".join(lines))
        with (
            patch.object(
                sys,
                "argv",
                [
                    "plan_capture.py",
                    str(p),
                    "--out",
                    str(self.root / "out"),
                    "--dump-root",
                    "/tmp/preview",
                ],
            ),
            patch("builtins.print"),
        ):
            self.assertEqual(plan_capture.main(), 0)
        self.assertEqual(
            json.loads((self.root / "out/plan.json").read_text())["ranking_metric"],
            "moment_gain",
        )


if __name__ == "__main__":
    unittest.main()
