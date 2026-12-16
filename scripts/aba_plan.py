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
    a = p.parse_args()
    spec = json.loads(a.spec.read_text(encoding="utf-8-sig"))
    key, sep, value = a.change.partition("=")
    if not sep or not re.fullmatch(r"[a-zA-Z_]\w*(\.\w+)+", key) or not value:
        p.error("Supply one dotted Bridge override")
    cmd = spec["hcu"]["argv"]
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
    write(a.out / "variable.json", {"before": cmd[indexes[0]], "after": a.change})
    for folder, pair in plans.items():
        folder.mkdir()
        write(folder / "pair.json", pair)
        print(folder)


if __name__ == "__main__":
    main()
