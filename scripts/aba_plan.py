"""Prepare independent HCU A/B/A runs by varying one existing Bridge override."""

import argparse
import copy
import json
import re
from pathlib import Path

from pair import build, write


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("spec", type=Path)
    p.add_argument("--change", required=True, metavar="model.option=false")
    p.add_argument("--out", required=True, type=Path)
    p.add_argument(
        "--runtime-a", type=Path, help="Resolved baseline YAML for main Router fusion"
    )
    a = p.parse_args()
    spec = json.loads(a.spec.read_text(encoding="utf-8-sig"))
    key, sep, value = a.change.partition("=")
    if not sep or not re.fullmatch(r"[a-zA-Z_]\w*(\.\w+)+", key) or not value:
        p.error("Supply one dotted Bridge override")
    cmd = spec["hcu"]["argv"]
    if key == "model.moe_router_fusion":
        if not a.runtime_a or value != "false":
            p.error(
                "For main Router isolation supply --runtime-a and toggle true to false"
            )
        from router_config import audit

        try:
            isolation = audit([a.runtime_a])
        except (TypeError, ValueError, OSError) as exc:
            p.error(str(exc))
        for expected in isolation["original"]:
            field = expected.split("=")[0]
            existing = [v for v in cmd if v.lstrip("+~").partition("=")[0] == field]
            if existing and existing != [expected]:
                p.error(f"Conflicting or duplicate override for {field}")
            if not existing:
                cmd.append(expected)
    elif a.runtime_a:
        p.error("--runtime-a applies only to model.moe_router_fusion")
    indexes = [i for i, v in enumerate(cmd) if v.lstrip("+").partition("=")[0] == key]
    if (
        len(indexes) != 1
        or not cmd[indexes[0]].startswith(key + "=")
        or cmd[indexes[0]] == a.change
    ):
        p.error("Expected one existing explicit HCU setting with a different value")
    variant = copy.deepcopy(spec)
    variant["hcu"]["argv"][indexes[0]] = a.change
    plans = {}
    for name, cfg in [("original", spec), ("variant", variant), ("restored", spec)]:
        folder = a.out / (a.out.name + "-" + name)
        plans[folder] = build(cfg, folder.name, None)
    a.out.mkdir(parents=True)
    if a.runtime_a:
        write(a.out / "router_isolation.json", isolation)
    write(a.out / "variable.json", {"before": cmd[indexes[0]], "after": a.change})
    for folder, pair in plans.items():
        folder.mkdir()
        write(folder / "pair.json", pair)
        print(folder)


if __name__ == "__main__":
    main()
