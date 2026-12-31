"""Rank forward module boundaries in a probe statistics CSV and plan one capture."""

import argparse
import csv
import hashlib
import json
import math
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path, PurePosixPath

from screen_compare import nonfinite_stats

PAIR = re.compile(r"(Module\..+\.forward\.(\d+))\.(input|output)\.0$")
PARAM = re.compile(r"(Module\..+\.forward\.(\d+))\.parameters\..+$")
REQUIRED = {"Result"} | {
    f"{side} {key}"
    for side in ("NPU", "Bench")
    for key in ("Name", "Tensor Shape", "Dtype", "l2norm")
}


def moments(row):
    """Use the reference range as scale, never divide by a near-zero mean."""
    try:
        vals = [
            (float(row["NPU " + k]), float(row["Bench " + k]))
            for k in ("max", "min", "mean")
        ]
    except (TypeError, ValueError, KeyError):
        return None
    if not all(math.isfinite(v) for pair in vals for v in pair):
        return None
    scale = max(abs(b) for _, b in vals)
    if not scale:
        return None
    gap = 100 * max(abs(a - b) for a, b in vals) / scale
    return gap if math.isfinite(gap) else None


def read_table(path, call):
    csv.field_size_limit(16 * 1024 * 1024)
    pairs = defaultdict(dict)
    counts = Counter()
    examples = {}
    invalid = set()
    nonfinite = []
    parameter_alerts = []
    seen = set()
    with path.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        fields = set(reader.fieldnames or ())
        if (
            "Cosine" in fields
            or not REQUIRED <= fields
            or "NormRelativeErr" not in fields
        ):
            raise ValueError(
                f"{path}: need statistics CSV; use screen_compare.py for tensor"
            )
        for i, r in enumerate(reader, 2):
            if any(r[k] is None for k in REQUIRED):
                raise ValueError(f"{path}: incomplete record {i}")
            name = r["NPU Name"]
            sig = (r["NPU Tensor Shape"], r["NPU Dtype"])
            match = PAIR.fullmatch(name)
            param = PARAM.fullmatch(name)
            if match:
                seen.add(match[1])
            if r["Bench Name"] in ("", "N/A") or name in ("", "N/A"):
                reason = "unpaired"
            elif name != r["Bench Name"]:
                reason = "mapping"
            elif sig != (r["Bench Tensor Shape"], r["Bench Dtype"]):
                reason = "shape_or_dtype"
            elif (param and int(param[2]) == call and "float" in sig[1]
                  and sig[0] not in ("", "[]", "N/A") and (bad := nonfinite_stats(r))):
                nonfinite.append(i)
                parameter_alerts.append(dict(record=i, name=name, fields=bad))
                reason = "nonfinite_parameter_summary"
            elif not match or int(match[2]) != call:
                reason = "outside_primary_slots"
            elif "float" not in sig[1] or sig[0] in ("", "[]", "N/A"):
                reason = "non_float_or_scalar"
            else:
                key, _, slot = match.groups()
                if slot in pairs[key]:
                    invalid.add(key)
                    reason = "duplicate"
                else:
                    try:
                        a, b = float(r["NPU l2norm"]), float(r["Bench l2norm"])
                    except ValueError:
                        reason = "missing_norm"
                    else:
                        if not math.isfinite(a) or not math.isfinite(b):
                            nonfinite.append(i)
                            reason = "nonfinite"
                        elif a < 0 or b <= 0 or not math.isfinite(100 * abs(a - b) / b):
                            reason = "invalid_or_zero_reference"
                        elif r["Result"].lower() == "error":
                            reason = "probe_error"
                        else:
                            pairs[key][slot] = {
                                "record": i,
                                "signature": sig,
                                "target": a,
                                "golden": b,
                                "moment_gap_pct": moments(r),
                                "gap_pct": 100 * abs(a - b) / b,
                            }
                            reason = "usable"
            counts[reason] += 1
            examples.setdefault(reason, i)
    valid = {k: v for k, v in pairs.items() if len(v) == 2 and k not in invalid}
    with path.open("rb") as f:
        h = hashlib.sha256()
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    meta = {
        "file": str(path),
        "sha256": h.hexdigest(),
        "rows": sum(counts.values()),
        "row_counts": counts,
        "example_records": examples,
        "complete_pairs": len(valid),
        "nonfinite_records": nonfinite[:10],
        "parameter_alerts": parameter_alerts[:10],
    }
    return valid, meta, seen


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("csv", type=Path)
    p.add_argument(
        "--baseline", type=Path, help="Normal compare CSV, same workload and signature"
    )
    p.add_argument("--inside", help="Exact module call expanded by the current mix run")
    p.add_argument("--call", type=int, default=0)
    p.add_argument("--rank", nargs="+", type=int, default=[0])
    p.add_argument("--step", type=int, default=0)
    p.add_argument(
        "--min-pp",
        type=float,
        default=0,
        help="Strict lower bound in percentage points",
    )
    p.add_argument("--capture", choices=["mix", "tensor"])
    p.add_argument("--deps", type=Path, help="Verified call dependencies bound to this CSV")
    p.add_argument("--out", type=Path, help="New directory for report and configs")
    p.add_argument("--dump-root", help="Fresh absolute Linux training output path")
    args = p.parse_args()
    if (
        min(args.call, args.step, *args.rank) < 0
        or not math.isfinite(args.min_pp)
        or args.min_pp < 0
    ):
        p.error("Indices and finite threshold must be nonnegative")
    if args.out and args.out.exists():
        p.error("Choose a new --out directory")
    if bool(args.out) != bool(args.dump_root):
        p.error("Supply --out and --dump-root together or omit both to preview")
    if args.dump_root:
        root = PurePosixPath(args.dump_root)
        if not root.is_absolute() or ".." in root.parts or len(root.parts) < 2:
            p.error("Use an absolute non-root Linux dump path without ..")
    pairs, meta, seen = read_table(args.csv, args.call)
    from compare_view import dependencies
    deferred, confirmed, evidence = dependencies(args.deps, meta["sha256"], seen)
    mode = args.capture or ("tensor" if args.inside else "mix")
    report = {
        "source": meta,
        "dependency_evidence": evidence,
        "deferred": deferred,
        "inside": args.inside,
        "call": args.call,
        "rank": args.rank,
        "step": args.step,
        "min_pp": args.min_pp,
        "capture": mode,
    }
    if args.inside:
        if args.inside not in seen:
            p.error("--inside must be a full module key found in this CSV")
        # The class name is the last component before .forward.N, not a path segment.
        prefix = args.inside.rsplit(".", 3)[0] + "."
        if prefix == "Module.":
            p.error("Parent path is ambiguous")
        pairs = {
            k: v for k, v in pairs.items() if k.startswith(prefix) and k != args.inside
        }
        report["path_prefix_to_verify"] = prefix
    if args.baseline:
        baseline, control, _ = read_table(args.baseline, args.call)
        report["baseline"] = control
    ranked = []
    secondary = []
    unmatched = 0
    for key, pair in pairs.items():
        if key in deferred:
            continue
        gain = pair["output"]["gap_pct"] - pair["input"]["gap_pct"]
        control_gain = None
        if args.baseline:
            ref = baseline.get(key)
            if not ref or any(
                ref[s]["signature"] != pair[s]["signature"] for s in pair
            ):
                unmatched += 1
                continue
            control_gain = ref["output"]["gap_pct"] - ref["input"]["gap_pct"]
        score = gain - max(0, control_gain or 0)

        def moment_gain(boundary):
            x, y = (boundary[s]["moment_gap_pct"] for s in ("input", "output"))
            return None if x is None or y is None else y - x

        mg = moment_gain(pair)
        bg = moment_gain(ref) if args.baseline else 0
        if mg is not None and bg is not None and mg - max(0, bg) > args.min_pp:
            secondary.append(dict(module=key, score_pp=mg - max(0, bg), **pair))
        if score > args.min_pp:
            ranked.append(
                dict(
                    module=key,
                    gain_pp=gain,
                    baseline_gain_pp=control_gain,
                    score_pp=score,
                    **pair,
                )
            )
    secondary.sort(key=lambda x: -x["score_pp"])
    report["moment_candidates"] = secondary[:10]
    report["ranking_metric"] = (
        "norm_gain" if ranked else "moment_gain" if secondary else None
    )
    if not ranked and secondary:
        ranked = secondary
    ranked.sort(key=lambda x: -x["score_pp"])
    report.update(
        excluded_baseline_pairs=unmatched, eligible=len(ranked), candidates=ranked[:10]
    )
    if meta["nonfinite_records"] or (args.baseline and control["nonfinite_records"]):
        report["status"] = "inspect_nonfinite_first"
    elif confirmed - deferred.keys():
        # Confirmed boundaries need upstream analysis or replay, not automatic re-dumping.
        report["status"] = "inspect_confirmed_upstream"
        report["focus"] = sorted(confirmed - deferred.keys())
    elif not ranked:
        report["status"] = "no_candidate_check_coverage"
    elif len(ranked) > 1 and math.isclose(ranked[0]["score_pp"], ranked[1]["score_pp"]):
        report["status"] = "tie_review_boundaries"
    else:
        chosen = ranked[0]["module"]
        report["selected"] = chosen
        report["status"] = "review_signature_and_inputs"
        task, level = ("statistics", "mix") if mode == "mix" else ("tensor", "L0")
        if args.out:
            report["configs"] = {}
            for side in ("target", "golden"):
                report["configs"][side] = dict(
                    task=task,
                    level=level,
                    dump_path=str(root / side),
                    rank=args.rank,
                    step=[args.step],
                    async_dump=False,
                    extra_info=True,
                    **{task: {"scope": [], "list": [chosen], "data_mode": ["forward"]}},
                )
    result = json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False)
    if args.out:
        args.out.mkdir(parents=True)
        (args.out / "plan.json").write_text(result + "\n", encoding="utf-8")
        for side, cfg in report.get("configs", {}).items():
            (args.out / f"{side}.json").write_text(
                json.dumps(cfg, indent=2) + "\n", encoding="utf-8"
            )
    print(result)
    return 0 if "selected" in report else 2


if __name__ == "__main__":
    try:
        sys.exit(main())
    except (ValueError, OSError, csv.Error) as exc:
        sys.exit(str(exc))
