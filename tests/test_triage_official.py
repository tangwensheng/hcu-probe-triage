import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

base = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(base / "scripts" if (base / "SKILL.md").exists()
                       else base / "docs/skills/hcu-probe-triage/scripts"))
from official_skills import discover


class OfficialSkills(unittest.TestCase):
    def test_read_only_discovery(self):
        with tempfile.TemporaryDirectory() as t:
            root = Path(t)
            for name in ("hcu_probe-future-integration", "hcu-probe-triage", "other"):
                path = root / ".claude/skills" / name / "SKILL.md"
                path.parent.mkdir(parents=True)
                path.write_text(f"---\nname: {name}\ndescription: a: b\n---\n",
                                encoding="utf-8")
            with patch.dict(os.environ, {"HCU_PROBE_REPO": t}):
                result = discover()
                self.assertFalse(result["runtime_verified"])
                self.assertEqual([x["name"] for x in result["candidates"]],
                                 ["hcu_probe-future-integration"])
                self.assertEqual(result["candidates"][0]["description"], "a: b")
                self.assertFalse(discover(root / "missing")["candidates"])

    def test_official_first_references(self):
        skill = base if (base / "SKILL.md").exists() else base / "docs/skills/hcu-probe-triage"
        guide = (skill / "references/official-integration.md").read_text(encoding="utf8")
        for name in ("megatron-integration", "pytorch-dump", "pytorch-integration",
                     "verl-fsdp-v08-integration", "verl-megatron-v08-integration"):
            self.assertIn("hcu_probe-" + name, guide)
        for name in ("SKILL.md","references/native-first.md","references/bridge-probe.md"):
            self.assertIn("official-integration.md",(skill / name).read_text(encoding="utf8"))
