"""Make a local pair plan from two verified names in a diagnosis. Never submit."""

import argparse
import json
import re
from pathlib import Path

from pair import SIDES, build, require, write


def plan(spec, diagnosis, run):
    step = diagnosis["next"]
    boundary = step["boundary"]
    require(not diagnosis["unstable"], "Review repeatability first")
    result = {}
    for side, key in zip(SIDES, ("probe", "golden_probe")):
        cfg = step[key]
        level = cfg["level"]
        task = cfg["task"]
        require(
            (level, task)
            in (("mix", "statistics"), ("L0", "tensor"), ("L1", "tensor")),
            "Unsupported mode",
        )
        direction = boundary["direction"]
        require(direction in ("forward", "backward"), "Check direction")
        require(
            all(
                type(boundary[k]) is int and boundary[k] >= 0
                for k in ("call", "rank", "step")
            ),
            "Check coordinates",
        )
        (name,) = cfg[task]["list"]
        call = step.get("capture_call", boundary["call"])
        require(type(call) is int and call >= 0, "Invalid capture call")
        pattern = (
            rf"(Torch|Tensor|Functional)\.\w+\.{call}\.{direction}"
            if level == "L1"
            else rf"Module\.[\w.]+\.{direction}\.{call}"
        )
        require(
            re.fullmatch(pattern, name) and ".." not in name, "Unsupported capture name"
        )
        expected = {
            "level": level,
            "task": task,
            "rank": [boundary["rank"]],
            "step": [boundary["step"]],
            "async_dump": False,
            "extra_info": True,
            task: {"scope": [], "list": [name], "data_mode": [direction]},
        }
        require(cfg == expected, "Review capture scope")
        result[side] = build(spec, run, expected)[side]
        result[side]["job"]["require_idle"] = True
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("diagnosis", type=Path)
    parser.add_argument("--spec", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    report = json.loads(args.diagnosis.read_text(encoding="utf-8"))
    if not all(k in report["next"] for k in ("probe", "golden_probe")):
        parser.error("No verified paired scope; inspect diagnosis")
    jobs = plan(
        json.loads(args.spec.read_text(encoding="utf-8-sig")), report, args.out.name
    )
    args.out.mkdir(parents=True, mode=0o700)
    write(args.out / "pair.json", jobs)
