"""Run the installed hcuprobe CLI first. Audit paired coverage, never submit a job."""
import argparse
import csv
import hashlib
import json
import math
from pathlib import Path
import re
import subprocess
import sys

from screen_compare import screen


def require(ok, why):
    if not ok:
        raise ValueError(why)


def save(path, obj):
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2), encoding="utf8")


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def tensor_files(node):
    if isinstance(node, dict):
        for k, v in node.items():
            if k == "data_name" and isinstance(v, str) and v:
                yield v
            else:
                yield from tensor_files(v)
    elif isinstance(node, list):
        for v in node:
            yield from tensor_files(v)


def prepare(path):
    path = path.resolve(strict=True)
    require(path.name == "dump.json", "Use a rank dump.json")
    coord = re.search(r"/step(\d+)/rank(\d+)/dump\.json$", path.as_posix())
    require(coord, "Keep stepN/rankM/dump.json layout")
    d = json.loads(path.read_text(encoding="utf-8-sig"))
    require(isinstance(d, dict) and isinstance(d.get("data"), dict) and d["data"], "Empty dump")
    require(d.get("task") in ("statistics", "tensor") and d.get("framework") == "pytorch",
            "Use a PyTorch statistics or tensor dump")
    meta = dict(source=str(path), sha256=sha(path), coordinate=coord.groups(),
                task=d["task"], level=d.get("level"), calls=len(d["data"]))
    if d["task"] == "tensor":
        base = path.parent / "dump_tensor_data"
        files = set(tensor_files(d["data"]))
        require(files, "No tensor data_name. Review capture config")
        for name in files:
            p = base / name
            require(p.name == name and not p.is_symlink() and p.is_file() and p.stat().st_size,
                    "Missing or unsafe tensor file: " + name)
        meta["tensor_files"] = len(files)
        meta["local_tensor_dir"] = str(base.resolve())
    return path, meta


def usable(table, focus, tensor):
    with table.open(encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        cols = set(reader.fieldnames or [])
        require(("MaxAbsErr" in cols) == tensor, "Unexpected CSV kind for dump task")
        hits = 0
        for row in reader:
            a = row["NPU Name"]
            if not a or a == "N/A" or a != row["Bench Name"] or focus not in a:
                continue
            if any(row["NPU "+k] in ("", "N/A", "[]") or
                   row["NPU "+k] != row["Bench "+k] for k in ("Tensor Shape", "Dtype")):
                continue
            fields = ("MaxAbsErr", "EucDist") if tensor else ("NormRelativeErr", "Max diff", "Min diff")
            for field in fields:
                try:
                    if math.isfinite(float(row.get(field, "").strip().rstrip("%"))):
                        hits += 1
                        break
                except ValueError:
                    continue
        return hits


def run(a, report):
    require(not a.target.samefile(a.golden), "Same file on both sides")
    pairs = [prepare(path) for path in (a.target, a.golden)]
    (t, left), (g, right) = pairs
    report.update(target=left, golden=right, focus=a.focus)
    for key in ("coordinate", "task", "level"):
        require(left[key] == right[key], "Mismatch: "+key)
    cmd = ([sys.executable, "-c", "from hcuprobe.cli import main; main()"]
           if a.wheel_entry else ["hcuprobe"])
    raw = a.out / "official"
    raw.mkdir()
    cmd += ["compare", "-tp", str(t), "-gp", str(g), "-o", str(raw)]
    report["command"] = cmd
    with (a.out / "compare.log").open("wb") as log:
        p = subprocess.run(cmd, stdout=log, stderr=subprocess.STDOUT, timeout=a.timeout)
    report["returncode"] = p.returncode
    require(not p.returncode, "Official compare failed; inspect compare.log")
    tables = list(raw.rglob("compare_result_*.csv"))
    require(len(tables) == 1, "Expected one CSV. Inspect compare.log and review individual tables")
    table = tables[0]
    report.update(csv=str(table.resolve()), csv_sha256=sha(table))
    summary = screen(table, a.focus, None, 12)
    save(a.out / "screen.json", summary)
    tensor = left["task"] == "tensor"
    report["usable_rows"] = usable(table, a.focus, tensor)
    report["signatures"] = summary["signature_counts"]
    require(report["usable_rows"], "No comparable metrics for requested boundary; verify coverage")
    from compare_view import optional_view
    step, rank = map(int, left["coordinate"])
    report["module_view"] = optional_view(table, a.out, rank=[rank], step=step)
    report.update(status="review_native", next="Inspect matched inputs and outputs, weights and controls. "
                  + ("Reuse saved tensors for exact checks and replay." if tensor else
                     "Use compare_round.py --csv for planning. Target real calls with L0 tensor or mix."))
    return 0


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("target", type=Path)
    p.add_argument("golden", type=Path)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--focus", default="", help="Literal name substring required in paired rows")
    p.add_argument("--wheel-entry", action="store_true", help="Use hcuprobe.cli:main in this interpreter")
    p.add_argument("--timeout", type=int, default=1800)
    a = p.parse_args()
    if a.timeout < 1 or a.out.exists():
        p.error("Use a positive timeout and a new output directory")
    a.out.mkdir(parents=True)
    report = {"status":"blocked", "root_cause_confirmed":False}
    try:
        return run(a, report)
    except (OSError, ValueError, KeyError, TypeError, csv.Error, subprocess.SubprocessError) as e:
        report["reason"] = str(e)
        return 2
    finally:
        save(a.out / "native.json", report)
        print(json.dumps(report, ensure_ascii=False))


if __name__ == "__main__":
    sys.exit(main())
