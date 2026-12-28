"""Compare parameter fingerprints recorded in two hcu_probe statistics dumps.

Same seed does not prove identical initial weights: on different device types
(SM count) or torch builds the CUDA RNG stream for normal_/randn can differ.
This script pairs every ``parameters`` tensor summary of two dump.json files by
module call name and parameter name, and reports dtype/shape/Max/Min
mismatches plus a canonical digest per side. Max/Min are the exact stored
values, so an all-identical result is a strong fingerprint check (not a
bitwise element comparison); to guarantee identical weights use CPU
initialization or a shared checkpoint.
"""
import argparse
import hashlib
import json
import math
from pathlib import Path


def load_records(path):
    doc = json.loads(Path(path).read_text())
    data = doc.get("data")
    if not isinstance(data, dict) or not data:
        raise ValueError(f"no statistics data in {path}")
    recs = {}
    for name, entry in data.items():
        params = entry.get("parameters") if isinstance(entry, dict) else None
        if not isinstance(params, dict):
            continue
        for pname, t in params.items():
            if not isinstance(t, dict) or t.get("type") != "torch.Tensor":
                continue
            recs[(name, pname)] = {
                "dtype": t.get("dtype"),
                "shape": t.get("shape"),
                "max": t.get("Max"),
                "min": t.get("Min"),
            }
    return recs


def _same(x, y):
    if isinstance(x, float) and isinstance(y, float) and math.isnan(x) and math.isnan(y):
        return True
    return x == y


def digest(recs):
    items = [
        [key[0], key[1], v["dtype"], v["shape"], v["max"], v["min"]]
        for key, v in sorted(recs.items())
    ]
    return hashlib.md5(json.dumps(items, sort_keys=True).encode()).hexdigest()


def compare(target, golden, limit=20):
    t_keys, g_keys = set(target), set(golden)
    paired = sorted(t_keys & g_keys)
    mismatched, identical = [], 0
    for key in paired:
        a, b = target[key], golden[key]
        fields = [f for f in ("dtype", "shape", "max", "min") if not _same(a[f], b[f])]
        if fields:
            if len(mismatched) < limit:
                mismatched.append({
                    "module": key[0], "parameter": key[1],
                    "differing_fields": fields,
                    "target": {f: a[f] for f in fields},
                    "golden": {f: b[f] for f in fields},
                })
        else:
            identical += 1
    mismatch_count = len(paired) - identical
    missing_t = sorted(f"{m} [{p}]" for m, p in t_keys - g_keys)
    missing_g = sorted(f"{m} [{p}]" for m, p in g_keys - t_keys)
    return {
        "target_params": len(target),
        "golden_params": len(golden),
        "paired": len(paired),
        "identical": identical,
        "mismatched_params": mismatch_count,
        "mismatched_examples": mismatched,
        "missing_in_target": missing_t[:limit],
        "missing_in_golden": missing_g[:limit],
        "missing_in_target_count": len(missing_t),
        "missing_in_golden_count": len(missing_g),
        "target_digest": digest(target),
        "golden_digest": digest(golden),
        "weights_identical": bool(
            paired and mismatch_count == 0 and not missing_t and not missing_g
        ),
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("target", type=Path, help="target (HCU) step0/rankN/dump.json")
    p.add_argument("golden", type=Path, help="golden (NV) step0/rankN/dump.json")
    p.add_argument("--limit", type=int, default=20, help="max examples/missing listed")
    args = p.parse_args()
    try:
        result = compare(load_records(args.target), load_records(args.golden), args.limit)
    except (OSError, ValueError, json.JSONDecodeError) as exc:
        print(json.dumps({"error": str(exc)}))
        return 2
    print(json.dumps(result))
    return 0 if result["weights_identical"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
