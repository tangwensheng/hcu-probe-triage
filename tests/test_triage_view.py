import csv
import hashlib
import json
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
from unittest.mock import patch

base = Path(__file__).resolve().parents[1]
sys.path.insert(
    0,
    str(
        base / "scripts"
        if (base / "SKILL.md").exists()
        else base / "scripts"
    ),
)
import compare_view as view
import plan_capture


class ModuleView(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.csv = self.root / "compare_result_1.csv"
        self.a, self.b, self.c = [
            "Module.0.layers.7." + x + ".forward.0"
            for x in ("a.Router", "b.Layer", "c.MLP")
        ]
        self.dep = self.root / "evidence.json"

    def make(self, tensor=False, duplicate=False):
        with self.csv.open("w", encoding="utf8", newline="") as f:
            w = csv.writer(f)
            w.writerow(
                [
                    "NPU Name",
                    "Bench Name",
                    "NPU Dtype",
                    "Bench Dtype",
                    "NPU Tensor Shape",
                    "Bench Tensor Shape",
                    "NPU l2norm",
                    "Bench l2norm",
                    "NormRelativeErr",
                    "Result",
                ]
                + (["Cosine", "EucDist"] if tensor else [])
            )
            for module, diff in [(self.b, 7), (self.c, 0), (self.a, 4)]:
                for slot in ["input", "output"] + (
                    ["input"] if duplicate and module == self.a else []
                ):
                    name = module + "." + slot + ".0"
                    d = diff if slot == "output" else 0
                    w.writerow(
                        [
                            name,
                            name,
                            "torch.float32",
                            "torch.float32",
                            "[2]",
                            "[2]",
                            10 if tensor else 10 + d,
                            10,
                            "0",
                            "pass",
                        ]
                        + ([1, d] if tensor else [])
                    )
        doc = dict(
            sha256=hashlib.sha256(self.csv.read_bytes()).hexdigest(),
            evidence="test execution",
            confirmed=[self.a],
            edges=[[self.a, self.b]],
        )
        self.dep.write_text(json.dumps(doc), encoding="utf8")

    def test_equal_norm_and_deferred(self):
        self.make(True)
        report = view.analyze(self.csv, deps=self.dep)
        self.assertEqual(report["review"], [self.a])
        self.assertEqual(report["modules"][0]["deferred_by"], [self.a])
        self.assertEqual(report["modules"][2]["gain"], 40)
        self.assertEqual(report["modules"][2]["items"][1]["delta"], 0)
        self.assertEqual(report["modules"][1]["deferred_by"], [])

    def test_stat_planner_blocks_redundant_capture(self):
        self.make()
        with (
            patch.object(sys, "argv", ["plan", str(self.csv), "--deps", str(self.dep)]),
            redirect_stdout(StringIO()) as buf,
        ):
            self.assertEqual(plan_capture.main(), 2)
        result = json.loads(buf.getvalue())
        self.assertNotIn("selected", result)
        self.assertEqual(result["focus"], [self.a])
        self.assertNotIn(self.b, [m["module"] for m in result["candidates"]])

    def test_duplicate(self):
        self.make(duplicate=True)
        self.assertIsNone(view.analyze(self.csv)["modules"][2]["gain"])

    def test_review_blocks_cached_plan(self):
        import workflow

        self.make()
        out = self.root / "comparison"
        view.export(self.csv, out)
        plan = {"source": {"sha256": hashlib.sha256(self.csv.read_bytes()).hexdigest()}}
        workflow.check_dependency_review(self.root, plan)
        (out / "dependencies.json").write_bytes(self.dep.read_bytes())
        with self.assertRaisesRegex(ValueError, "confirmed upstream"):
            workflow.check_dependency_review(self.root, plan)

    def test_chain_and_parallel_branch(self):
        self.make()
        doc = json.loads(self.dep.read_text())
        doc["edges"].append([self.b, self.c])
        self.dep.write_text(json.dumps(doc))
        self.assertEqual(
            view.analyze(self.csv, deps=self.dep)["modules"][1]["deferred_by"], [self.a]
        )

    def test_nonfinite_and_unmatched(self):
        self.make()
        text = self.csv.read_text().replace("[2],[2],10,10", "[2],[2],nan,10", 1)
        self.csv.write_text(text.replace(self.c, "Module.0.other.Layer.forward.0", 1))
        r = view.analyze(self.csv)
        self.assertEqual(r["review"][0], self.b)
        self.assertEqual(r["modules"][0]["action"], "先查非有限")
        self.assertIsNone(r["modules"][1]["gain"])

    def test_shape_and_zero(self):
        self.make()
        text = self.csv.read_text().replace("[2],[2],10,10", "[3],[2],10,10", 1)
        self.csv.write_text(text.replace("[2],[2],10,10", "[2],[2],10,0", 1))
        self.assertEqual(
            [m["gain"] for m in view.analyze(self.csv)["modules"]], [None, None, 40]
        )

    def test_cycles_and_stale(self):
        self.make()
        doc = json.loads(self.dep.read_text())
        doc["edges"].append([self.b, self.a])
        self.dep.write_text(json.dumps(doc))
        with self.assertRaises(ValueError):
            view.analyze(self.csv, deps=self.dep)
        self.make()
        self.csv.write_text(self.csv.read_text() + "\n")
        with self.assertRaises(ValueError):
            view.analyze(self.csv, deps=self.dep)

    def test_reference_is_not_a_tensor_round(self):
        self.make()
        layers = self.root / "stats.csv"
        layers.write_text(
            self.csv.read_text().replace(".b.Layer.", ".TransformerLayer.")
        )
        self.make(True)
        out = view.export(self.csv, self.root, layers_from=layers)
        data = json.loads(out.with_suffix(".json").read_text(encoding="utf8"))
        self.assertEqual(len(data["rounds"]), 1)
        self.assertIsNone(data["rounds"][0]["config"])
        self.assertFalse(data["rounds"][0]["layers"])
        self.assertEqual(list(data["reference"]["layers"]), ["7"])

    def test_recommended_config_coordinates(self):
        self.make()
        out = view.export(self.csv, self.root, rank=[2], step=3)
        cfg = json.loads(out.with_suffix(".json").read_text(encoding="utf8"))["rounds"][
            0
        ]["config"]
        self.assertEqual((cfg["rank"], cfg["step"]), ([2], [3]))
        self.assertEqual(cfg["tensor"]["list"], [self.b])

    def test_safe_html_and_automatic_view(self):
        self.make()
        output = view.export(
            self.csv, self.root, target="</script><script>alert('x')</script>"
        )
        self.assertNotIn("alert('x')</script>", output.read_text(encoding="utf8"))
        self.assertTrue(output.with_suffix(".csv").exists())
        self.assertEqual(
            json.loads(output.with_suffix(".json").read_text(encoding="utf8"))[
                "rounds"
            ][0]["review"][0],
            self.b,
        )
