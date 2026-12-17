"""Linux controller integration with fake SSH/accelerators and archived statistics."""

import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
W = ROOT / "scripts/workflow.py"
E = ROOT / "result/glm53_triage_20261217"


@unittest.skipUnless(sys.platform.startswith("linux"), "Linux SSH stub")
class Workflow(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.d = Path(temp.name)
        self.env = dict(
            os.environ, PATH=str(self.d) + ":" + os.environ["PATH"], ARCHIVE=str(E)
        )
        self.stub("ssh", 'test "$9" = "python3 -" || exit 93; exec python3 -')
        self.stub("hy-smi", 'echo "VRAM% HCU%";echo "0 x x x x 0% 0%"')
        self.stub("nvidia-smi", 'echo "0, 0, 0"')
        self.stub(
            "hcuprobe",
            '''test "$1" = compare || exit 99
test "$2" = -h && exit 0
case "$3" in
 */l0/hcu/*) src=hcu10_full01;;
 */mix/hcu/*) src=hcu10_mix01;;
 *) exit 3;;
esac
cp "$ARCHIVE/$src/compare.csv" "$7/compare_result_1.csv"''',
        )
        self.stub(
            "train",
            '''echo "$RUN_DIR" >>submitted
echo 'iteration 1/1 | consumed samples: 1 | learning rate: 0.1 | global batch size: 1 | lm loss: 1 | grad norm: 0.4 | number of skipped iterations: 0 | number of nan iterations: 0 |'
echo 'model: {}' > "$RUN_DIR/runtime_config.yaml"
case "$RUN_DIR" in
 *-l0-hcu) src=hcu10_full01;;
 *-l0-nv) src=nv_full02;;
 *-mix-hcu) src=hcu10_mix01;;
 *-mix-nv) src=nv_mix02;;
 *) exit 42;;
esac
cp -r "$ARCHIVE/$src/probe" "$RUN_DIR/"''',
        )
        job = {
            "host": "fake",
            "base": str(self.d),
            "cwd": str(self.d),
            "devices": "0",
            "argv": ["train"],
        }
        (self.d / "spec").write_text(json.dumps({"hcu": job, "nv": job, "seconds": 20}))
        self.call("plan", "test", "--spec", "spec", "--min-pp", "0.1", "--k", "8")

    def stub(self, name, script):
        path = self.d / name
        path.write_text("#!/bin/sh\nset -e\n" + script + "\n")
        path.chmod(0o700)

    def call(self, *args, code=0):
        p = subprocess.run(
            [sys.executable, "-B", str(W), *args],
            env=self.env,
            cwd=self.d,
            capture_output=True,
            check=False,
            text=True,
            timeout=65,
        )
        self.assertEqual(p.returncode, code, p.stdout + p.stderr)
        return p.stdout + p.stderr

    def test_busy(self):
        self.stub("nvidia-smi", 'echo "0, 90, 0"')
        self.assertIn("Busy device", self.call("run", "test", "--until", "l0", code=2))
        self.assertFalse((self.d / "submitted").exists())

    def test_missing_after_attempt(self):
        (self.d / "test/l0").mkdir()
        (self.d / "test/l0/hcu.intent").touch()
        self.assertIn(
            "absent after submission", self.call("run", "test", "--until", "l0", code=2)
        )
        self.assertFalse((self.d / "submitted").exists())

    @unittest.skipUnless(E.is_dir(), "Local archive unavailable")
    def test_resume(self):
        self.call("run", "test", "--until", "l0")
        self.call("run", "test", "--until", "mix")
        self.assertIn("TopKRouter", self.call("run", "test", "--until", "mix"))
        self.assertEqual(len((self.d / "submitted").read_text().splitlines()), 4)
        (self.d / "test/mix/hcu/train.log").write_text("changed")
        self.assertIn(
            "Changed local artifacts",
            self.call("run", "test", "--until", "mix", code=2),
        )
        self.assertEqual(len((self.d / "submitted").read_text().splitlines()), 4)


if __name__ == "__main__":
    unittest.main()
