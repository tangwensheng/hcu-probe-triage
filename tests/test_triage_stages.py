"""Run controller decisions and actual planning tools on local data, never SSH."""

import shutil
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
S = ROOT
E = ROOT / "result/glm53_triage_20261217"
sys.path.insert(0, str(S / "scripts"))
import workflow as w


@unittest.skipUnless(E.exists(), "Local GLM data required")
class Controller(unittest.TestCase):
    def test_all_stages(self):
        cfg = {
            "spec": w.load(S / "assets/pair.example.json"),
            "step": 0,
            "rank": 0,
            "coord": "probe/step0/rank0",
            "probe": w.load(S / "assets/l0.example.json"),
            "k": 8,
            "min_pp": 0.1,
            "atol": 0.01,
        }
        history = []

        def local_train(folder, plans, sides, wait):
            history.append(folder.name)
            for side in sides:
                source = (
                    E
                    / {
                        "hcu": [
                            "hcu10_full01",
                            "hcu10_mix01",
                            "hcu10_tensor02",
                            "hcu10_full01",
                            "hcu10_strict_off",
                            "hcu10_restore",
                        ],
                        "nv": ["nv_full02", "nv_mix02", "nv_tensor01", "nv_full02"],
                    }[side][w.STAGES.index(folder.name)]
                )
                dst = folder / side
                dst.mkdir()
                shutil.copyfile(source / "pretrain.log", dst / "train.log")
                shutil.copyfile(
                    source / "runtime_config.yaml", dst / "runtime_config.yaml"
                )
                probe = plans[side]["job"]["probe"]
                if probe:
                    w.write(dst / "probe.json", probe)
                    shutil.copytree(
                        source / "probe",
                        dst / "probe",
                        ignore=shutil.ignore_patterns("*.kwargs.*.pt"),
                    )

        original = w.tool

        def local_tool(name, *args, **kw):
            if name == "pair":
                self.assertEqual(args[0], "fetch")
                return 0
            if name == "compare_round":
                directory = args[args.index("--out") + 1]
                source = (
                    E
                    / (
                        "hcu10_full01"
                        if directory.parent.name == "l0"
                        else "hcu10_mix01"
                    )
                    / "compare.csv"
                )
                result = original(name, "--csv", source, *args[3:], **kw)
                shutil.copyfile(source, directory / "compare_result_fixture.csv")
                return result
            return original(name, *args, **kw)

        with (
            tempfile.TemporaryDirectory() as tmp,
            patch.object(w, "submit", local_train),
            patch.object(w, "tool", local_tool),
        ):
            root = Path(tmp) / "experiment"
            root.mkdir()
            self.assertEqual(w.execute(root, cfg, "aba", 5), 2)
            self.assertEqual(history, list(w.STAGES))
            self.assertEqual(
                w.load(root / "aba-summary.json")["verdict"], "descriptive_only"
            )
            self.assertEqual(
                w.load(root / "variant/config-audit.json")["status"],
                "config_only_matched",
            )
            self.assertAlmostEqual(
                w.load(root / "regression/report.json")["metrics"]["B"]["mae"], 0.001375
            )
            self.assertEqual(w.execute(root, cfg, "aba", 5), 2)
            self.assertEqual(history, list(w.STAGES))


if __name__ == "__main__":
    unittest.main()
