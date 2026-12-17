"""Plan a pinned Router toggle and check the effective A, B and restored YAML files."""

import argparse
import hashlib
import json
from pathlib import Path

import yaml

MAIN = "moe_router_fusion"
AUX = "moe_router_aux_loss_fusion"
OUTPUTS = {"logger.tensorboard_dir", "logger.save_config_filepath"}


class UniqueLoader(yaml.SafeLoader):
    def construct_mapping(self, node, deep=False):
        result = super().construct_mapping(node, deep)
        if len(result) != len(node.value):
            raise ValueError(
                "Duplicate or merged mapping; supply resolved runtime YAML"
            )
        return result


def read(path):
    raw = path.read_bytes()
    try:
        tree = yaml.load(raw, Loader=UniqueLoader)
    except yaml.YAMLError as exc:
        raise ValueError("Invalid or unresolved YAML") from exc
    if not isinstance(tree, dict):
        raise TypeError("Expected a resolved runtime mapping")

    def flat(obj, prefix=""):
        for key, v in obj.items():
            name = prefix + str(key)
            if isinstance(v, dict) and v:
                yield from flat(v, name + ".")
            else:
                yield name, v

    items = list(flat(tree))
    cfg = dict(items)
    if len(items) != len(cfg):
        raise ValueError("Ambiguous dotted paths")
    return cfg, hashlib.sha256(raw).hexdigest()


def audit(paths):
    if not 1 <= len(paths) <= 3 or len({p.resolve() for p in paths}) != len(paths):
        raise ValueError("Supply distinct A, optional B, then optional restored A")
    configs, hashes = zip(*(read(path) for path in paths))
    a = configs[0]
    keys = [prefix for prefix in ("model.", "model.transformer.") if prefix + MAIN in a]
    if len(keys) != 1:
        raise ValueError("Ambiguous or missing main switch")
    main, aux = (keys[0] + k for k in (MAIN, AUX))
    if a[main] is not True or type(a.get(aux)) is not bool:
        raise ValueError(
            "Expected active main and resolved boolean auxiliary fusion; review this version manually"
        )
    pin = f"model.{AUX}={str(a[aux]).lower()}"
    report = {
        "sha256": hashes,
        "original": [f"model.{MAIN}=true", pin],
        "variant": [f"model.{MAIN}=false", pin],
        "status": "plan_only",
        "comparisons": [],
    }
    ok = True
    for n, b in enumerate(configs[1:]):
        changes = {
            key
            for key in a.keys() | b.keys()
            if key not in a
            or key not in b
            or type(a[key]) != type(b[key])
            or a[key] != b[key]
        }
        effective = changes - OUTPUTS
        valid = effective == ({main} if n == 0 else set()) and b.get(main) is bool(n)
        ok &= valid
        report["comparisons"].append(
            {
                "run": "B" if n == 0 else "restored",
                "changed": sorted(effective),
                "auxiliary_changed": aux in changes,
                "ignored_outputs": sorted(changes & OUTPUTS),
                "expected": valid,
            }
        )
    if len(paths) > 1:
        report["status"] = "config_only_matched" if ok else "review_changes"
    return report


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("yaml", type=Path, nargs="+")
    try:
        result = audit(p.parse_args().yaml)
    except (TypeError, ValueError, OSError) as exc:
        p.error(str(exc))
    print(json.dumps(result, indent=2))
    raise SystemExit(2 if result["status"] == "review_changes" else 0)
