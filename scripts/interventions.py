"""Explicit Bridge experiments and the optional legacy Router adapter."""

import json
import math
import re

ROUTER_KEY = "model.moe_router_fusion"


def router(module):
    return module.endswith(".TopKRouter.forward.0")


def slots(module, experiment=None):
    if experiment and module == experiment["module"]:
        return ["input.0", experiment["slot"]]
    return ["input.0", "output.0"] + (
        ["parameters.weight", "output.1"] if router(module) else []
    )


def validate(exp):
    if set(exp) != {"module", "slot", "key", "runtime_key", "before", "after"}:
        raise ValueError("Specify module, slot, key, runtime_key, before and after")
    for field in ("key", "runtime_key"):
        if not re.fullmatch(r"[a-zA-Z_]\w*(?:\.[a-zA-Z_]\w*)+", exp[field]):
            raise ValueError("Use a dotted setting")
    if exp["key"] == ROUTER_KEY:
        raise ValueError("Use the linked Router adapter")
    if not re.fullmatch(
        r"Module\.[\w.]+\.forward\.0", exp["module"]
    ) or not re.fullmatch(r"output\.\d+", exp["slot"]):
        raise ValueError("Expected a specific captured output")
    a, b = exp["before"], exp["after"]
    if (
        type(a) != type(b)
        or a == b
        or not all(type(x) in (int, float, bool) and math.isfinite(x) for x in (a, b))
    ):
        raise ValueError("Require distinct finite scalar settings of the same type")
    return exp


def eligibility(exp, module, metrics):
    if exp:
        if module != validate(exp)["module"] or metrics[exp["slot"]]["bitwise_equal"]:
            raise ValueError("No difference at the specified experiment boundary")
        if not metrics["input.0"]["bitwise_equal"]:
            raise ValueError(
                "Align or replay the boundary inputs before generic intervention"
            )
    elif (
        not router(module)
        or not metrics["parameters.weight"]["bitwise_equal"]
        or not metrics["output.1"].get("changed_tokens")
    ):
        raise ValueError(
            "No eligible experiment. Review tensors and specify a matched intervention"
        )


def audit(paths, exp=None):
    if not exp:
        from router_config import audit as router_audit

        return router_audit(paths)
    from router_config import OUTPUTS, read

    validate(exp)
    if not 1 <= len(paths) <= 3 or len({p.resolve() for p in paths}) != len(paths):
        raise ValueError("Need distinct A, B and restored configurations")
    configs, hashes = zip(*(read(p) for p in paths))
    field = exp["runtime_key"]
    if (
        field in OUTPUTS
        or configs[0].get(field) != exp["before"]
        or type(configs[0].get(field)) != type(exp["before"])
    ):
        raise ValueError("Check original resolved setting and type")
    checks = []
    for i, other in enumerate(configs[1:]):
        base = configs[0]
        changed = {
            k
            for k in base.keys() | other.keys()
            if k not in base
            or k not in other
            or type(base[k]) != type(other[k])
            or base[k] != other[k]
        } - OUTPUTS
        value = exp["after"] if i == 0 else exp["before"]
        ok = (
            changed == ({field} if i == 0 else set())
            and type(other.get(field)) == type(value)
            and other.get(field) == value
        )
        checks.append({"changed": sorted(changed), "expected": ok})
    return {
        "original": [exp["key"] + "=" + json.dumps(exp["before"])],
        "variant": [exp["key"] + "=" + json.dumps(exp["after"])],
        "status": (
            "config_only_matched"
            if all(c["expected"] for c in checks)
            else "review_changes"
        )
        if checks
        else "plan_only",
        "comparisons": checks,
        "sha256": list(hashes),
    }
