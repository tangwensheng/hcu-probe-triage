"""List local hcu_probe handbooks without importing or executing repository code."""

import argparse
import json
import os
from pathlib import Path


def discover(repo=None):
    root = repo or os.environ.get("HCU_PROBE_REPO")
    if root:
        repos = [Path(root).expanduser().resolve()]
    else:
        cwd = Path.cwd()
        repos = [cwd, cwd / "hcu_probe-das"]
        for parent in Path(__file__).resolve().parents:
            if (parent / "hcu_probe-das/.claude/skills").is_dir():
                repos.append(parent / "hcu_probe-das")
                break
    result = {"searched": [], "candidates": [], "runtime_verified": False}
    seen = set()
    for repo_path in dict.fromkeys(repos):
        folder = repo_path / ".claude/skills"
        result["searched"].append(str(folder))
        for path in sorted(folder.glob("*/SKILL.md")):
            resolved = path.resolve()
            if not resolved.is_relative_to(repo_path) or resolved in seen or not path.is_file():
                continue
            with path.open(encoding="utf-8-sig", errors="replace") as f:
                header = f.read(8192).splitlines()
            if not header or header[0].strip() != "---":
                continue
            fields = {}
            for line in header[1:]:
                if line.strip() == "---":
                    break
                key, _, value = line.partition(":")
                if key in ("name", "version", "description"):
                    fields[key] = value.strip().strip("'\"")
            name = fields.get("name", "").lower().replace("_", "-")
            if name.startswith(("hcu-probe-", "hcuprobe-")) and name != "hcu-probe-triage":
                seen.add(resolved)
                result["candidates"].append(dict(path=str(resolved), **fields))
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", type=Path, help="Root of an authorized hcu_probe checkout")
    result = discover(parser.parse_args().repo)
    if not result["candidates"]:
        result["next"] = "Check registered official skills or specify --repo. No code changed."
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0 if result["candidates"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
