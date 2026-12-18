"""Compare ordered [step, label, fingerprint_tree] records from paired rank logs."""
import argparse
import json
import re
from collections import Counter
from pathlib import Path


def records(path, flat=False):
    rows = []
    calls = Counter()
    for line in path.read_text(encoding="utf-8-sig").splitlines():
        entry = json.loads(line)
        if flat and isinstance(entry, list):
            if len(entry) == 5:
                step, name, shape, dtype, digest = entry
                if not (isinstance(shape, list) and all(type(n) is int and n >= 0 for n in shape)
                        and isinstance(dtype, str) and dtype and isinstance(digest, str)
                        and re.fullmatch(r"[0-9a-fA-F]{64}", digest)):
                    raise ValueError("invalid shape, dtype or SHA-256")
                entry = [step, name, [shape, dtype, digest.lower()]]
            elif len(entry) == 3 and entry[2] is None:
                entry = [entry[0], entry[1], {"explicit_none": True}]
            else:
                raise ValueError("expected flat tensor fingerprint or explicit null")
        if not isinstance(entry, list) or len(entry) != 3:
            raise ValueError("expected [step, label, fingerprint_tree]")
        step, name, payload = entry
        if type(step) is int and step < 0:
            raise ValueError("negative step; check pre-hook registration and step accounting")
        if type(step) is not int or step < 0 or not isinstance(name, str) or not name:
            raise ValueError("invalid event key")
        if payload is None or payload in ([], {}, ""):
            raise ValueError("missing event payload")
        key = step, name
        rows.append(((step, name, calls[key]), payload))
        calls[key] += 1
    if not rows:
        raise ValueError("empty trace")
    if flat and not any(isinstance(v, list) for _, v in rows):
        raise ValueError("no tensor fingerprints")
    return rows


def compare(target, golden, ranks, flat=False, require_first=None):
    result = []
    for rank in range(ranks):
        try:
            name = f"{rank}.jsonl" if flat else f"r{rank}.jsonl"
            a, b = (records(root / name, flat) for root in (target, golden))
            if require_first and any(rows[0][0] != (0, require_first, 0) for rows in (a, b)):
                raise ValueError("missing expected step 0 entry; check pre-hook registration")
        except (OSError, ValueError) as exc:
            result.append(dict(rank=rank, status="missing_or_invalid", reason=str(exc)))
            continue
        if [k for k, _ in a] != [k for k, _ in b]:
            result.append(dict(rank=rank, status="unaligned", counts=[len(a), len(b)]))
            continue
        diff = [i for i, (x, y) in enumerate(zip(a, b)) if x[1] != y[1]]
        info = dict(rank=rank, count=len(a), differences=len(diff), status="observed_equal")
        if diff:
            i = diff[0]
            info.update(status="diverged", index=i, first=a[i][0],
                        previous=a[i-1][0] if i else None,
                        differences_by_step=dict(Counter(a[j][0][0] for j in diff)),
                        changed_events=[a[j][0] for j in diff])
        result.append(info)
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("target", type=Path)
    p.add_argument("golden", type=Path)
    p.add_argument("--ranks", type=int, required=True)
    p.add_argument("--flat", action="store_true", help="N.jsonl: [step,name,shape,dtype,sha256] or [step,name,null]")
    p.add_argument("--require-first", help="expected first recorded label at step zero")
    args = p.parse_args()
    if args.ranks < 1 or args.target.resolve() == args.golden.resolve():
        p.error("supply positive rank count and separate runs")
    rows = compare(args.target, args.golden, args.ranks, args.flat, args.require_first)
    incomplete = any(r["status"] in ("missing_or_invalid", "unaligned") for r in rows)
    print(json.dumps(dict(incomplete=incomplete, ranks=rows), indent=2))
    return 2 if incomplete else int(any(r["differences"] for r in rows))


if __name__ == "__main__":
    raise SystemExit(main())
