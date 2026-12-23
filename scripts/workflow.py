"""Bounded Megatron capture workflow. Only 'run' connects to the approved hosts."""

import argparse
import hashlib
import importlib.util
import json
import math
import os
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path

from interventions import ROUTER_KEY, audit, eligibility, slots, validate
from pair import SIDES, build, require, rpc, write
from regression import read

HERE = Path(__file__).resolve().parent
STAGES = ("l0", "mix", "tensor", "original", "variant", "restored")


def load(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def save(path, data):
    if path.exists():
        require(
            load(path) == json.loads(json.dumps(data, allow_nan=False)),
            f"Conflicting artifact {path}",
        )
    else:
        write(path, data)


def tool(name, *args, allowed=(0,)):
    result = subprocess.run(
        [sys.executable, "-B", str(HERE / (name + ".py")), *map(str, args)],
        check=False,
        stdout=subprocess.DEVNULL,
    )
    require(result.returncode in allowed, f"Review {name} exit {result.returncode}")
    return result.returncode


def submit(folder, plans, sides, wait):
    # Mark intent before SSH. A lost acknowledgement must never cause a second launch.
    states = {s: rpc(plans[s], "status")["status"] for s in sides}
    for side, status in states.items():
        if status in ("failed", "timeout"):
            tool("pair", "collect", folder, "--side", side, allowed=(0, 2))
            raise ValueError(f"{side} {status}, see {folder}")
        require(
            status in ("done", "running", "starting", "absent"), "Unknown remote state"
        )
        intent = folder / (side + ".intent")
        if status == "absent":
            require(
                not intent.exists(),
                f"{side} absent after submission attempt; reconcile manually",
            )
            write(
                folder / f"{side}-preflight-{time.time_ns()}.json",
                rpc(plans[side], "check"),
            )
        else:
            require(intent.exists(), f"{side} directory already in use")
    for side in sides:
        if states[side] == "absent":
            write(folder / (side + ".intent"), {"time": time.time()})
            require(
                rpc(plans[side], "start")["status"] == "submitted",
                "Unconfirmed submission",
            )
    deadline = time.monotonic() + wait
    completed = set()
    while True:
        pending = []
        for side in sides:
            if side in completed:
                continue
            status = rpc(plans[side], "status")["status"]
            if status in ("starting", "running"):
                pending.append(side)
                continue
            if status in ("done", "failed", "timeout"):
                tool("pair", "collect", folder, "--side", side, allowed=(0, 2))
            require(status == "done", f"{side}: {status}; inspect {folder}")
            completed.add(side)
        if not pending:
            return
        left = deadline - time.monotonic()
        require(left > 0, f"Still running {pending}; resume with run")
        time.sleep(min(5, left))


def train(root, cfg, stage, probe, wait, plans=None):
    folder = root / stage
    folder.mkdir(exist_ok=True)
    sides = SIDES if probe or stage == "original" else ("hcu",)
    if plans is None:
        plans = build(cfg["spec"], root.name + "-" + stage, probe)
    for endpoint in plans.values():
        endpoint["job"]["require_idle"] = True
    save(folder / "pair.json", plans)
    receipt = folder / "complete.json"
    if receipt.exists():
        files = load(receipt)
        require(
            files and all(digest(folder / p) == h for p, h in files.items()),
            "Changed local artifacts",
        )
        return folder
    print("Training", stage, flush=True)
    submit(folder, plans, sides, wait)
    logs = []
    for side in sides:
        out = folder / side
        log = out / "train.log"
        logs.append(read(log)[0])
        require(
            (out / "runtime_config.yaml").stat().st_size > 0, "Missing runtime YAML"
        )
        if probe:
            require(
                load(out / "probe.json") == plans[side]["job"]["probe"],
                "Probe config mismatch",
            )
            tool(
                "pair",
                "fetch",
                folder,
                "--side",
                side,
                "--coordinate",
                cfg["step"],
                cfg["rank"],
            )
            data = load(out / cfg["coord"] / "dump.json")
            require(
                data.get("data")
                and all(data.get(k) == probe[k] for k in ("task", "level")),
                "Empty or wrong capture",
            )
    if len(logs) == 2:
        require(
            schedule(logs[0]) == schedule(logs[1]),
            "Unequal step ranges, LR, GBS or samples",
        )
    if stage != "l0":
        require(
            schedule(logs[0]) == schedule(read(root / "l0/hcu/train.log")[0]),
            "Schedule changed across rounds",
        )
    save(
        receipt,
        {
            p.relative_to(folder).as_posix(): digest(p)
            for p in folder.rglob("*")
            if p.is_file()
        },
    )
    return folder


def schedule(rows):
    return [r[2:5] for r in rows.values()]


def choose(folder, cfg, parent, archive=None):
    out = folder / "comparison"
    plan = out / "next/plan.json"
    if not plan.exists():
        require(not out.exists(), f"Partial comparison; inspect {out}")
        dumps = [folder / s / cfg["coord"] / "dump.json" for s in SIDES]
        source = (
            ["--csv", archive["hcu"] / "compare.csv"]
            if archive
            else ["--dumps", *dumps]
        )
        args = ["--inside", parent] if parent else []
        tool(
            "compare_round",
            *source,
            "--out",
            out,
            "--rank",
            cfg["rank"],
            "--step",
            cfg["step"],
            "--min-pp",
            cfg["min_pp"],
            *args,
            allowed=(0, 2),
        )
    result = load(plan)
    check_dependency_review(folder, result)
    require(result.get("selected"), f"Review {plan}: {result.get('status')}")
    module = result["selected"]
    require(
        re.fullmatch(r"Module\.[\w.]+\.forward\.0", module) and ".." not in module,
        "Unexpected module identifier",
    )
    for side in SIDES:
        base = archive[side] if archive else folder / side
        require(
            module in load(base / cfg["coord"] / "dump.json")["data"],
            "Selected module missing on one side",
        )
    if archive:
        table = archive["hcu"] / "compare.csv"
    else:
        (table,) = (p for p in out.rglob("compare_result_*.csv")
                    if not p.name.endswith("_modules.csv"))
    require(digest(table) == result["source"]["sha256"], "CSV changed")
    probe = result["configs"]["target"]
    task = "tensor" if parent else "statistics"
    require(
        probe["task"] == task
        and probe["level"] == ("L0" if parent else "mix")
        and probe["step"] == [cfg["step"]]
        and probe["rank"] == [cfg["rank"]]
        and probe[task] == {"list": [module], "scope": [], "data_mode": ["forward"]},
        "Unexpected capture range",
    )
    save(folder / "decision.json", {"plan_sha256": digest(plan), "module": module})
    print("Selected", module, flush=True)
    return module, probe


def check_dependency_review(folder, result):
    """Recheck operator evidence even when resuming a cached decision."""
    evidence = folder / "comparison" / "dependencies.json"
    if not evidence.exists():
        return
    from compare_view import dependencies
    report = next((p for p in evidence.parent.glob("*_modules.json")
                   if load(p)["rounds"][0]["sha256"] == result["source"]["sha256"]), None)
    require(report is not None, "Recreate the view for the original table before resuming")
    calls = {m["call"] for m in load(report)["rounds"][0]["modules"]}
    deferred, confirmed, _ = dependencies(evidence, result["source"]["sha256"], calls)
    focus = sorted(confirmed - deferred.keys())
    require(not focus, f"Inspect confirmed upstream boundaries before resuming: {focus}")


def tensors(folder, cfg, module, archive=None):
    import torch
    from check_tensor import inspect_pair

    keys = slots(module, cfg.get("experiment"))
    records = {}
    for key in keys:
        paths = [
            (archive[s] if archive else folder / s)
            / cfg["coord"]
            / "dump_tensor_data"
            / (module + "." + key + ".pt")
            for s in SIDES
        ]
        pair = [torch.load(p, map_location="cpu", weights_only=True) for p in paths]
        item = inspect_pair(
            *pair,
            k=cfg.get("k") if key == "output.1" and not cfg.get("experiment") else None,
        )
        item["sha256"] = [digest(p) for p in paths]
        records[key] = item
    save(folder / "metrics.json", records)
    require(
        all(v["status"] == "observed" for v in records.values()),
        "Inspect tensor signatures, nonfinite values and K",
    )
    return records


def regress(root, cfg, wait):

    base = root / "tensor/hcu/runtime_config.yaml"
    exp = cfg.get("experiment")
    key = exp["key"] if exp else ROUTER_KEY
    initial = audit([base], exp)
    dest = root / "aba"
    if not dest.exists():
        save(root / "site.json", cfg["spec"])
        # Unique remote run names, independent of the fixed local stage names.
        tool(
            "aba_plan",
            root / "site.json",
            *([] if exp else ["--runtime-a", base]),
            "--change",
            initial["variant"][0],
            "--out",
            root / (root.name + "-aba"),
        )
        (root / (root.name + "-aba")).rename(dest)
    configs = []
    runs = []
    for stage in STAGES[3:]:
        plans = load(dest / (root.name + "-aba-" + stage) / "pair.json")
        expected = build(cfg["spec"], root.name + "-aba-" + stage, None)
        flags = initial["variant" if stage == "variant" else "original"]
        argv = expected["hcu"]["job"]["argv"]
        for flag in flags:
            match = [
                i
                for i, v in enumerate(argv)
                if v.partition("=")[0] == flag.partition("=")[0]
            ]
            if match:
                argv[match[0]] = flag
            else:
                argv.append(flag)
        require(plans == expected, "Unexpected regression plan")
        folder = train(root, cfg, stage, None, wait, plans)
        configs.append(folder / "hcu/runtime_config.yaml")
        check = audit(configs, exp)
        save(folder / "config-audit.json", check)
        require(
            check["original"] == initial["original"]
            and check["status"] != "review_changes",
            "Review linked overrides",
        )
        if not runs:
            runs.append(folder / "nv")
        runs.append(folder / "hcu")
        require(
            schedule(read(runs[-1] / "train.log")[0])
            == schedule(read(runs[0] / "train.log")[0]),
            "Regression training schedules differ",
        )
    logs = [p / "train.log" for p in runs]
    evidence = [p / "evidence.json" for p in runs]
    options = ["--evidence", *evidence] if all(p.is_file() for p in evidence) else []
    out = root / "regression"
    if not out.exists():
        tool(
            "regression",
            *logs[:2],
            "--aba",
            *logs[2:],
            "--key",
            key,
            "--atol",
            cfg["atol"],
            *options,
            "--out",
            out,
            allowed=(0, 2),
        )
    report = load(out / "report.json")
    require(
        (out / "report.md").is_file()
        and [v["sha256"] for v in report["logs"]] == [digest(p) for p in logs],
        "Incomplete regression",
    )
    return report["verdict"]


def execute(root, cfg, until, wait):
    module = None
    probe = cfg["probe"]
    summary = {}
    for stage in STAGES[:3]:
        folder = train(root, cfg, stage, probe, wait)
        if stage != "tensor":
            module, probe = choose(folder, cfg, module)
            summary[stage] = module
            if stage == until:
                print("Next capture planned", flush=True)
                return 0
        else:
            metrics = tensors(folder, cfg, module)
            summary["same_input"] = metrics["input.0"]["bitwise_equal"]
            summary["verdict"] = "review_tensors"
    if until == "aba":
        eligibility(cfg.get("experiment"), module, metrics)
        summary["verdict"] = regress(root, cfg, wait)
    save(root / (until + "-summary.json"), summary)
    print(json.dumps(summary, indent=2))
    return 2 if until == "aba" and summary["verdict"] != "loss_path_signal" else 0


def replay(root, manifest):

    source = load(manifest)
    cfg = source["settings"]
    cfg["coord"] = f"probe/step{int(cfg['step'])}/rank{int(cfg['rank'])}"
    root.mkdir(parents=True)
    write(root / "archive.json", source)
    module = None
    summary = {"mode": "archive_only"}
    for stage in STAGES[:3]:
        folder = root / stage
        folder.mkdir()
        dirs = {
            side: (manifest.parent / source[stage][side]).resolve() for side in SIDES
        }
        require(not dirs["hcu"].samefile(dirs["nv"]), "Need distinct runs")
        schedules = []
        for directory in dirs.values():
            require(
                (directory / "pretrain.rc").read_text().strip() == "0",
                "Failed archive run",
            )
            schedules.append(schedule(read(directory / "pretrain.log")[0]))
            probe = load(directory / "probe.json")
            task = "tensor" if stage == "tensor" else "statistics"
            require(
                probe["task"] == task
                and probe["level"] == ("mix" if stage == "mix" else "L0")
                and probe[task]["list"] == ([module] if module else [])
                and cfg["step"] in probe["step"]
                and cfg["rank"] in probe["rank"],
                "Archive does not match selected capture",
            )
        require(schedules[0] == schedules[1], "Archive schedules differ")
        if stage != "tensor":
            module, _ = choose(folder, cfg, module, dirs)
            summary[stage] = module
        else:
            metrics = tensors(folder, cfg, module, dirs)
            summary["same_input"] = metrics["input.0"]["bitwise_equal"]
    if "aba" in source:
        exp = cfg.get("experiment")
        eligibility(exp, module, metrics)
        key = exp["key"] if exp else ROUTER_KEY
        runs = [
            manifest.parent / source["aba"][k]
            for k in ("golden", "original", "variant", "restored")
        ]
        require(
            len({p.resolve() for p in runs}) == 4
            and all((p / "pretrain.rc").read_text().strip() == "0" for p in runs),
            "Check distinct successful regression runs",
        )
        result = audit([p / "runtime_config.yaml" for p in runs[1:]], exp)
        write(root / "config-audit.json", result)
        require(result["status"] == "config_only_matched", "Review linked overrides")
        logs = [p / "pretrain.log" for p in runs]
        tool(
            "regression",
            *logs[:2],
            "--aba",
            *logs[2:],
            "--key",
            key,
            "--out",
            root / "regression",
            allowed=(0, 2),
        )
        report = load(root / "regression/report.json")
        require(not report["schedule_mismatch"], "Regression schedules differ")
        summary["verdict"] = report["verdict"]
    write(root / "replay.json", summary)
    print(json.dumps(summary, indent=2))
    return 0


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="action", required=True)
    p = sub.add_parser("plan")
    p.add_argument("--spec", required=True, type=Path)
    p.add_argument("--step", type=int, default=0)
    p.add_argument("--rank", type=int, default=0)
    p.add_argument("--min-pp", type=float, required=True)
    p.add_argument("--k", type=int)
    p.add_argument("--experiment", type=Path)
    p.add_argument("--aba-atol", type=float)
    r = sub.add_parser("run")
    rep = sub.add_parser("replay")
    rep.add_argument("--archive", required=True, type=Path)
    r.add_argument("--until", required=True, choices=("l0", "mix", "tensor", "aba"))
    r.add_argument("--wait", type=int, default=1800)
    for command in (p, r, rep, sub.add_parser("status")):
        command.add_argument("root", type=Path)
    a = parser.parse_args()
    root = a.root.resolve()
    os.umask(0o077)
    if a.action == "replay":
        return replay(root, a.archive)
    if a.action == "plan":
        require(
            min(a.rank, a.step) >= 0 and (a.k is None or a.k > 0),
            "Invalid coordinate or K",
        )
        require(
            all(math.isfinite(v) and v >= 0 for v in (a.min_pp, a.aba_atol or 0)),
            "Invalid thresholds",
        )
        exp = validate(load(a.experiment)) if a.experiment else None
        require(a.aba_atol is None or a.k or exp, "Specify an experiment or Router K")
        probe = load(HERE.parent / "assets/l0.example.json")
        probe.update(rank=[a.rank], step=[a.step])
        cfg = {
            "spec": load(a.spec),
            "experiment": exp,
            "probe": probe,
            "step": a.step,
            "rank": a.rank,
            "min_pp": a.min_pp,
            "k": a.k,
            "atol": a.aba_atol,
            "coord": f"probe/step{a.step}/rank{a.rank}",
        }
        preview = build(cfg["spec"], root.name + "-l0", probe)
        for endpoint in preview.values():
            endpoint["job"]["require_idle"] = True
        root.mkdir(parents=True)
        write(root / "workflow.json", cfg)
        write(root / "preview.json", preview)
        print(root / "preview.json")
        return 0
    cfg = load(root / "workflow.json")
    if a.action == "status":
        for stage in STAGES:
            p = root / stage
            print(
                stage,
                "collected"
                if (p / "complete.json").exists()
                else "inspect"
                if p.exists()
                else "pending",
            )
        return 0
    require(
        a.wait >= 0 and (a.until != "aba" or cfg["atol"] is not None),
        "Check wait budget and planned regression",
    )
    preview = build(cfg["spec"], root.name + "-l0", cfg["probe"])
    for endpoint in preview.values():
        endpoint["job"]["require_idle"] = True
    require(
        load(root / "preview.json") == preview, "Plan changed, inspect before starting"
    )
    import fcntl

    with (root / "workflow.json").open("rb") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if any(
            not (root / stage / "decision.json").exists()
            for stage in (("l0",) if a.until == "l0" else ("l0", "mix"))
        ):
            require(
                shutil.which("hcuprobe"), "Controller needs hcuprobe compare on PATH"
            )
        if a.until in ("tensor", "aba"):
            require(
                importlib.util.find_spec("torch"),
                "Controller needs torch for trusted tensors",
            )
        if a.until == "aba":
            require(
                importlib.util.find_spec("yaml"),
                "Controller needs PyYAML for runtime audits",
            )
        save(root / "started.json", {"sha256": digest(root / "workflow.json")})
        return execute(root, cfg, a.until, a.wait)


if __name__ == "__main__":
    try:
        sys.exit(main())
    except (
        ValueError,
        KeyError,
        OSError,
        ImportError,
        RuntimeError,
        subprocess.SubprocessError,
    ) as exc:
        print("Paused:", exc, file=sys.stderr)
        sys.exit(2)
