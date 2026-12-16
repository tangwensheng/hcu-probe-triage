"""Linux integration tests. No network, GPUs, training checkout or probe install needed."""

import hashlib
import json
import os
import subprocess as sp
import sys
import tempfile
import time
import unittest
from pathlib import Path

S = Path(__file__).resolve().parents[1] / "scripts"


@unittest.skipUnless(sys.platform.startswith("linux"), "Linux process groups")
class PairTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        # The fake transport accepts only the exact command used by pair.py.
        self.stub(
            "ssh",
            """case "$9" in
  "python3 -"|"docker exec -i train python3 -") exec python3 - ;;
  *) exit 40 ;;
esac""",
        )
        self.env = dict(
            os.environ, PATH=str(self.root) + os.pathsep + os.environ["PATH"]
        )
        self.log = "iteration 1/1 | consumed samples: 1 | learning rate: 0.1 | global batch size: 1 | lm loss: 1 | grad norm: 0.4 | number of skipped iterations: 0 | number of nan iterations: 0 |"

    def stub(self, name, script):
        path = self.root / name
        path.write_text("#!/bin/sh\n" + script + "\n")
        path.chmod(0o700)

    def invoke(self, script, *args, ok=0):
        p = sp.run(
            [sys.executable, "-B", str(S / (script + ".py")), *args],
            check=False,
            cwd=self.root,
            env=self.env,
            text=True,
            capture_output=True,
            timeout=25,
        )
        self.assertEqual(p.returncode, ok, p.stdout + p.stderr)
        return p.stdout

    def start(self, code, seconds=10):
        cfg = {
            "host": "fake",
            "cwd": str(self.root),
            "base": str(self.root),
            "devices": "0",
            "argv": ["python3", "-c", code],
        }
        (self.root / "spec").write_text(
            json.dumps(
                {"seconds": seconds, "hcu": cfg, "nv": dict(cfg, container="train")}
            )
        )
        (self.root / "probe").write_text(
            json.dumps(
                {
                    "task": "statistics",
                    "level": "L0",
                    "statistics": {},
                    "rank": [0],
                    "step": [0],
                }
            )
        )
        self.invoke("pair", "plan", "demo", "--spec", "spec", "--probe", "probe")
        self.assertFalse((self.root / "demo-hcu").exists())
        self.invoke("pair", "check", "demo")
        self.invoke("pair", "start", "demo")

    def test_pair(self):
        self.start(
            "import os,json,pathlib;d=pathlib.Path(json.load(open(os.environ['HCU_BRIDGE_DUMP_CONFIG']))['dump_path']);print(d);p=d/'step0/rank0';p.mkdir(parents=True);(p/'dump.json').write_text('{}');print("
            + repr(self.log)
            + ")"
        )
        self.invoke("pair", "watch", "demo", "--wait", "2")
        self.invoke("pair", "collect", "demo")
        self.invoke("pair", "fetch", "demo", "--coordinate", "0", "0")
        self.assertEqual(
            (self.root / "demo/nv/probe/step0/rank0/dump.json").read_text(), "{}"
        )
        self.invoke("pair", "fetch", "demo", "--coordinate", "1", "0", ok=1)
        self.invoke("pair", "collect", "demo")
        for side in ("hcu", "nv"):
            self.assertIn(
                "demo-" + side + "/probe",
                (self.root / "demo" / side / "train.log").read_text(),
            )
        self.invoke("pair", "start", "demo", ok=1)
        self.invoke(
            "regression", "demo/nv/train.log", "demo/hcu/train.log", "--out", "analysis"
        )

    def test_timeout(self):
        self.start("import time;time.sleep(20)", seconds=1)
        time.sleep(5)
        self.assertEqual(
            self.invoke("pair", "collect", "demo", ok=2).count("'status': 'timeout'"), 2
        )

    def test_aba(self):
        cfg = {
            "host": "fake",
            "cwd": str(self.root),
            "base": str(self.root),
            "devices": "0",
            "argv": ["bash", "launch", "model.fusion=true"],
        }
        (self.root / "spec").write_text(
            json.dumps({"seconds": 10, "hcu": cfg, "nv": cfg})
        )
        self.invoke(
            "aba_plan", "spec", "--change", "model.fusion=false", "--out", "trial"
        )
        for name in ["original", "variant", "restored"]:
            run = json.loads(
                (self.root / "trial" / ("trial-" + name) / "pair.json").read_text()
            )
            self.assertEqual(
                run["hcu"]["job"]["argv"][-1],
                "model.fusion=" + str(name != "variant").lower(),
            )
            self.assertEqual(run["nv"]["job"]["argv"][-1], "model.fusion=true")
        self.invoke(
            "aba_plan", "spec", "--change", "model.absent=false", "--out", "bad", ok=2
        )
        for label, loss in zip("gabr", [1, 2, 1, 2]):
            data = self.log.replace("loss: 1", "loss: " + str(loss))
            (self.root / label).write_text(data)
            obj = {
                k + "_sha256": "a" * 64
                for k in ("inputs", "state", "weights", "contract")
            }
            obj.update(
                run_id=label,
                log_sha256=hashlib.sha256(data.encode()).hexdigest(),
                settings={"fusion": loss == 2},
            )
            (self.root / (label + ".json")).write_text(json.dumps(obj))
        args = ["g", "a", "--aba", "b", "r", "--atol", "0.1", "--key", "fusion"]
        self.assertIn(
            "descriptive_only", self.invoke("regression", *args, "--out", "one", ok=2)
        )
        args += ["--evidence", *[i + ".json" for i in "gabr"]]
        self.assertIn(
            "loss_path_signal", self.invoke("regression", *args, "--out", "two")
        )
        f = self.root / "b.json"
        f.write_text(f.read_text().replace("a" * 64, "b" * 64, 1))
        self.assertIn(
            "check_inputs", self.invoke("regression", *args, "--out", "three", ok=2)
        )
        for i, data in enumerate(
            (
                self.log.replace("1/1", "1/2"),
                self.log.replace("loss: 1", "loss: inf"),
                self.log + "\n" + self.log,
            )
        ):
            (self.root / "b").write_text(data)
            self.invoke("regression", "g", "b", "--out", "bad" + str(i), ok=1)

    def test_compare(self):
        for side in ("a", "b"):
            (self.root / side).mkdir()
            (self.root / side / "dump.json").write_text("{}")
        self.stub(
            "hcuprobe",
            '''test "$1" = compare && test "$2" = -tp && test "$4" = -gp && test "$6" = -o || exit 4
cp source.csv "$7/compare_result_test.csv"''',
        )
        (self.root / "source.csv").write_text(
            "NPU Name,Bench Name,NPU Tensor Shape,Bench Tensor Shape,NPU Dtype,Bench Dtype,Result,Cosine,MaxAbsErr,EucDist\n"
            "x,x,[2],[2],torch.float32,torch.float32,pass,1,0,0\n"
        )
        self.invoke(
            "compare_round", "--dumps", "a/dump.json", "b/dump.json", "--out", "comp"
        )
        self.assertTrue((self.root / "comp/screen.json").is_file())


if __name__ == "__main__":
    unittest.main()
