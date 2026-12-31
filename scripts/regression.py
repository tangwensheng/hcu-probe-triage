"""Summarize complete Megatron logs. Optional A/B/A with a fixed golden run."""

import argparse
import csv
import hashlib
import json
import math
import re
import sys
from pathlib import Path


def inspect_log(path):
    data = path.read_bytes()
    rows = {}
    keys = [
        "lm loss",
        "grad norm",
        "learning rate",
        "consumed samples",
        "global batch size",
        "number of skipped iterations",
        "number of nan iterations",
    ]
    cfg = {}
    total = None
    issues = []
    for line_no, line in enumerate(data.decode(errors="replace").splitlines(), 1):
        setting = re.fullmatch(r"\s+(\w+):\s*([^ ()]+)\s*", line)
        if setting:
            cfg.setdefault(setting[1], set()).add(setting[2])
        m = re.search(r"\biteration\s+(\d+)\s*/\s*(\d+)\s*\|", line)
        if not m:
            continue
        step, end = map(int, m.groups())
        if step != len(rows) + 1 or total not in (None, end):
            raise ValueError(f"{path} ambiguous or missing iteration before {step}")
        total = end
        fields = {
            k.strip(): v.strip()
            for k, v in re.findall(r"\|\s*([^|:]+):\s*([^|]*)", line)
        }
        row = []
        problems = {}
        for key in keys:
            value = fields.get(key, "")
            try:
                number = float(value)
            except ValueError:
                problems[key] = "invalid" if value else "missing"
                number = None
            else:
                if not math.isfinite(number):
                    problems[key] = "nonfinite"
                elif key in keys[-2:] and number:
                    problems[key] = "nonzero_counter"
            row.append(number)
        if problems:
            issues.append(dict(step=step, line=line_no, problems=problems,
                               values={k: fields.get(k) for k in keys}))
        rows[step] = row
    if not issues and (not rows or len(rows) != total):
        raise ValueError(f"{path} incomplete training window {len(rows)}/{total}")
    result = (
        rows,
        hashlib.sha256(data).hexdigest(),
        {k: sorted(v) for k, v in cfg.items()},
    )
    return result, dict(file=str(path), sha256=result[1], expected=total,
                        observed=len(rows), issues=issues)


def read(path):
    """Automation must never advance on incomplete or nonfinite metrics."""
    result, audit = inspect_log(path)
    if audit['issues']:
        first = audit['issues'][0]
        raise ValueError(f"{path} step {first['step']} invalid metrics: {first['problems']}")
    return result


def evidence(paths, hashes, key):
    items = [json.loads(p.read_text(encoding="utf-8-sig")) for p in paths]
    if (
        not all(o.get("run_id") for o in items)
        or len({o["run_id"] for o in items}) != 4
    ):
        return "check_distinct_runs"
    for obj, digest in zip(items, hashes):
        if obj["log_sha256"] != digest:
            return "log_hash_mismatch"
        for field in (
            "inputs_sha256",
            "weights_sha256",
            "contract_sha256",
            "state_sha256",
        ):
            if (
                not re.fullmatch("[0-9a-f]{64}", obj[field])
                or obj[field] != items[0][field]
            ):
                return "check_" + field
    g, a, b, r = [o["settings"] for o in items]
    if (
        not key
        or not all(key in x for x in (g, a, b, r))
        or a != r
        or set(a) != set(b)
        or {k for k in a if a[k] != b[k]} != {key}
    ):
        return "check_single_variable"
    return "declared_contract_matched"


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("golden", type=Path)
    p.add_argument("target", type=Path)
    p.add_argument("--aba", type=Path, nargs=2, metavar=("B", "RESTORED_A"))
    p.add_argument("--atol", type=float)
    p.add_argument("--key")
    p.add_argument("--evidence", nargs=4, type=Path)
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    if a.atol is not None and (a.atol < 0 or not math.isfinite(a.atol)):
        p.error("Use a finite nonnegative loss tolerance")
    paths = [a.golden, a.target] + (a.aba or [])
    names = ["golden", "A", "B", "restored"][: len(paths)]
    parsed = []
    audits = {}
    for name, path in zip(names, paths):
        result, audit = inspect_log(path)
        parsed.append(result)
        if audit['issues']:
            first = audit['issues'][0]['step']
            audit['first_issue_step'] = first
            audit['last_clean_step_before_issue'] = first - 1 if first > 1 else None
            audits[name] = audit
    if audits:
        # Separate artifact: not a successful regression/report.json for downstream tools.
        a.out.mkdir(parents=True)
        dest = a.out / 'metric_issues.json'
        dest.write_text(json.dumps(audits, ensure_ascii=False, indent=2, allow_nan=False),
                        encoding='utf-8')
        for name, audit in audits.items():
            first = audit['issues'][0]
            print(f"{name} step {first['step']}: {first['problems']}; see {dest}", file=sys.stderr)
        return 1
    rows, hashes, configs = zip(*parsed)
    if any(list(t) != list(rows[0]) for t in rows):
        p.error("Different step ranges")
    if a.evidence and not a.aba:
        p.error("Evidence order is golden A B restored")
    checks = evidence(a.evidence, hashes, a.key) if a.evidence else "unverified"
    if a.aba and len({p.resolve() for p in paths}) != 4:
        checks = "check_distinct_logs"
    issues = [i for i in rows[0] if any(t[i][2:5] != rows[0][i][2:5] for t in rows)]
    if issues:
        checks = "schedule_or_batch_mismatch"
    changes = {
        k: [c.get(k) for c in configs]
        for k in sorted(set.union(*(set(c) for c in configs)))
        if any(c.get(k) != configs[0].get(k) for c in configs)
    }
    metrics = {}
    for label, t in zip(names[1:], rows[1:]):
        gaps = [abs(t[i][0] - rows[0][i][0]) for i in t]
        metrics[label] = {
            "mae": sum(gaps) / len(gaps),
            "peak": max(gaps),
            "peak_step": gaps.index(max(gaps)) + 1,
            "first_over": next(
                (i for i, v in enumerate(gaps, 1) if a.atol is not None and v > a.atol),
                None,
            ),
            "grad_max_abs": max(abs(t[i][1] - rows[0][i][1]) for i in t),
        }
    verdict = "descriptive_only"
    if a.aba and checks == "declared_contract_matched" and a.atol is not None:
        hits = [v["first_over"] is not None for v in metrics.values()]
        repeat = max(abs(rows[1][i][0] - rows[3][i][0]) for i in rows[0])
        verdict = (
            "loss_path_signal"
            if hits == [True, False, True] and repeat <= a.atol
            else "inconclusive"
        )
    out = a.out
    out.mkdir(parents=True)
    info = {
        "logs": [{"file": str(f), "sha256": h} for f, h in zip(paths, hashes)],
        "steps": len(rows[0]),
        "metrics": metrics,
        "loss_atol": a.atol,
        "variable": a.key,
        "contract": checks,
        "schedule_mismatch": issues,
        "verdict": verdict,
        "scalar_log_differences": changes,
    }
    (out / "report.json").write_text(
        json.dumps(info, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    with (out / "steps.csv").open("w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(
            ["step"]
            + [
                n + "_" + k
                for n in names
                for k in ("loss", "grad", "loss_minus_golden")
            ]
        )
        for i in rows[0]:
            w.writerow(
                [i]
                + [v for t in rows for v in (t[i][0], t[i][1], t[i][0] - rows[0][i][0])]
            )
    lines = [
        "# 训练对比",
        "",
        f"共 {len(rows[0])} 步。证据状态 {checks}。判定 {verdict}。",
        "",
        "| 组别 | Loss 平均绝对差 | 最大绝对差 | 峰值步 | 首次超限步 | Grad norm 最大绝对差 |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for n, m in metrics.items():
        lines.append(
            f"| {n} | {m['mae']:.7g} | {m['peak']:.7g} | {m['peak_step']} | {m['first_over'] or '—'} | {m['grad_max_abs']:.7g} |"
        )
    lines += [
        "",
        f"Loss 绝对容差 {a.atol if a.atol is not None else '未设定'}。参考组为 golden。详见 [逐步结果](steps.csv) 和 [日志哈希及配置线索](report.json)。",
        "",
        "配置线索按同名标量汇总，可能跨配置层级。复核实际输入、权重、运行分支和同端波动后再归因。路径信号仍需同输入最小复现。",
    ]
    (out / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(checks, verdict, metrics)
    return 2 if issues or (a.aba and verdict != "loss_path_signal") else 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except (OSError, KeyError, ValueError) as e:
        sys.exit(str(e))
