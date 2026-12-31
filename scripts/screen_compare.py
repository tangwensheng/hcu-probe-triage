"""Read hcuprobe compare CSV and summarize evidence without rerunning compare."""
import argparse
import ast
import csv
import json
import math
from collections import Counter
from pathlib import Path


def number(value):
    try:
        x = float(value)
        return x if math.isfinite(x) else None
    except (ValueError, TypeError):
        return None


def nonfinite_stats(row):
    """Raw summary fields only; a ratio alone can be infinite for zero reference."""
    bad = {}
    for side in ('NPU', 'Bench'):
        for stat in ('l2norm', 'max', 'min', 'mean'):
            key = f'{side} {stat}'
            value = row.get(key)
            if not value:
                continue
            try:
                if not math.isfinite(float(value)):
                    bad[key] = value
            except (TypeError, ValueError):
                continue
    return bad


def boolean_counts(shape, distance, top_k):
    # For binary data each mismatch contributes exactly 1 to squared distance.
    if distance is None or distance < 0:
        return {}
    try:
        dims = ast.literal_eval(shape)
    except (ValueError, SyntaxError):
        return {}
    if not isinstance(dims, (list, tuple)) or not all(type(d) is int and d > 0 for d in dims):
        return {}
    diff = distance ** 2
    n = round(diff)
    if abs(diff - n) > 0.01 or n > math.prod(dims):
        return {}
    counts = {"different_positions": n}
    if top_k and len(dims) == 2 and 0 < top_k <= dims[1] and n % 2 == 0:
        total = dims[0] * top_k
        if n <= 2 * dims[0] * min(top_k, dims[1] - top_k):
            counts["assuming_exact_k_per_row_both_sides"] = {
                "k": top_k, "shared_assignments": total - n // 2,
                "overlap": (total - n // 2) / total}
    return counts


def screen(path, match, top_k, limit):
    counts = Counter()
    flags = Counter()
    examples = {}
    candidates = []
    alerts = []
    csv.field_size_limit(16 * 1024 * 1024)
    with path.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        required = {"NPU Name", "Bench Name", "NPU Tensor Shape", "Bench Tensor Shape",
                    "NPU Dtype", "Bench Dtype", "Result"}
        fields = set(reader.fieldnames or [])
        missing = required - fields
        if missing:
            raise ValueError(f"Missing columns: {sorted(missing)}")
        tensor = {"Cosine", "MaxAbsErr", "EucDist"} <= fields
        if not tensor and "NormRelativeErr" not in fields:
            raise ValueError("Expected tensor or statistics CSV")
        for index, row in enumerate(reader, 2):
            a, b = row["NPU Name"], row["Bench Name"]
            if match and match not in a and match not in b:
                continue
            flags[row["Result"]] += 1
            x, y = row["NPU Tensor Shape"], row["Bench Tensor Shape"]
            dtype = row["NPU Dtype"]
            if a in ("", "N/A") or b in ("", "N/A"):
                kind = "unpaired"
            elif a != b:
                kind = "verify_mapping"
            elif x != y or dtype != row["Bench Dtype"]:
                kind = "shape_or_dtype"
            elif x in ("", "N/A", "[]") or dtype in ("", "N/A"):
                kind = "scalar_or_metadata"
            else:
                kind = "same_signature"
            counts[kind] += 1
            if kind != "same_signature":
                examples.setdefault(kind, [index, a, b, x, y])
                continue
            item = {"record": index, "name": a, "shape": x, "result": row["Result"]}
            bad = nonfinite_stats(row)
            if bad:
                alerts.append(dict(**item, fields=bad))
            if tensor:
                item.update({k: number(row[k]) for k in ("Cosine", "MaxAbsErr", "EucDist")})
                if dtype in ("torch.bool", "bool"):
                    item.update(boolean_counts(x, item["EucDist"], top_k))
                score = 1 - item["Cosine"] if item["Cosine"] is not None else -1
            else:
                norm = row["NormRelativeErr"].strip()
                item["NormRelativeErr"] = norm
                score = number(norm.rstrip("%"))
                score = abs(score) if score is not None else -1
            candidates.append((score, index, item))
    return {"file": str(path), "rows": sum(counts.values()), "signature_counts": counts,
            "probe_results": flags, "review_examples": examples,
            "nonfinite_summary_rows": len(alerts), "nonfinite_examples": alerts[:limit],
            "sort_by": "lowest cosine" if tensor else "largest displayed relative norm difference",
            "candidates": [x[2] for x in sorted(candidates, key=lambda x: -x[0])[:limit]]}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("csv_file", type=Path)
    parser.add_argument("--match", default="", help="Substring of either tensor name")
    parser.add_argument("--limit", type=int, default=12)
    parser.add_argument("--router-top-k", type=int, help="Only for filtered bool routing maps with fixed K")
    args = parser.parse_args()
    if args.limit < 1 or (args.router_top_k is not None and (args.router_top_k < 1 or not args.match)):
        parser.error("Use positive limits and supply --match for fixed top-k routing")
    print(json.dumps(screen(args.csv_file, args.match, args.router_top_k, args.limit),
                     ensure_ascii=False, indent=2))
