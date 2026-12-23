"""Run installed hcuprobe on co-located dumps or reuse one existing result CSV."""

import argparse
import csv
import hashlib
import json
import subprocess
import sys
from pathlib import Path

from screen_compare import screen


def main():
    p = argparse.ArgumentParser(description=__doc__)
    src = p.add_mutually_exclusive_group(required=True)
    src.add_argument("--csv", type=Path)
    src.add_argument("--dumps", nargs=2, type=Path, metavar=("TARGET", "GOLDEN"))
    p.add_argument("--out", required=True, type=Path)
    p.add_argument("--inside")
    p.add_argument("--baseline", type=Path)
    p.add_argument("--deps", type=Path)
    p.add_argument("--step", type=int, default=0)
    p.add_argument("--rank", type=int, nargs="+", default=[0])
    p.add_argument("--call", type=int, default=0)
    p.add_argument("--min-pp", type=float, default=0)
    p.add_argument("--timeout", type=int, default=1800)
    a = p.parse_args()
    out = a.out.resolve()
    if a.dumps and (
        a.dumps[0].samefile(a.dumps[1]) or any(f.name != "dump.json" for f in a.dumps)
    ):
        p.error("Point to two distinct dump.json files")
    if a.timeout <= 0:
        p.error("Set positive timeout")
    out.mkdir(parents=True)
    if a.dumps:
        for f in a.dumps:
            if not f.is_file() or not f.stat().st_size:
                p.error("Missing or empty dump")
        cmd = [
            "hcuprobe",
            "compare",
            "-tp",
            str(a.dumps[0].resolve()),
            "-gp",
            str(a.dumps[1].resolve()),
            "-o",
            str(out),
        ]
        (out / "command.json").write_text(json.dumps(cmd), encoding="utf-8")
        with (out / "compare.log").open("wb") as log:
            subprocess.run(
                cmd, stdout=log, stderr=subprocess.STDOUT, check=True, timeout=a.timeout
            )
        tables = list(out.rglob("compare_result_*.csv"))
        if len(tables) != 1:
            p.error("Inspect compare.log and choose one table via --csv")
        table = tables[0]
    else:
        table = a.csv
    summary = screen(table, "", None, 12)
    summary["sha256"] = hashlib.sha256(table.read_bytes()).hexdigest()
    (out / "screen.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    if not summary["signature_counts"].get("same_signature"):
        p.error("No matched rows. Review screen.json")
    from compare_view import optional_view
    optional_view(table, out, a.deps, rank=a.rank, step=a.step)
    with table.open(encoding="utf-8-sig", newline="") as f:
        if "Cosine" in next(csv.reader(f)):
            print("Tensor table. Verify matched files, then use check_tensor.py")
            return 0
    cmd = [
        sys.executable,
        str(Path(__file__).with_name("plan_capture.py")),
        str(table),
        "--out",
        str(out / "next"),
        "--dump-root",
        "/tmp/triage_preview/" + out.name,
        "--step",
        str(a.step),
        "--call",
        str(a.call),
        "--min-pp",
        str(a.min_pp),
        "--rank",
        *map(str, a.rank),
    ]
    if a.baseline:
        cmd += ["--baseline", str(a.baseline)]
    if a.deps:
        cmd += ["--deps", str(a.deps)]
    if a.inside:
        cmd += ["--inside", a.inside]
    return subprocess.run(cmd, check=False).returncode


if __name__ == "__main__":
    try:
        sys.exit(main())
    except (ValueError, OSError, subprocess.SubprocessError) as e:
        sys.exit(str(e))
