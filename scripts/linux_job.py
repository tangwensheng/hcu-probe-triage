"""Sent to a trusted Linux Python interpreter over SSH. No persistent service."""

import base64
import hashlib
import json
import os
import re
import shutil
import subprocess as sp
import sys
from pathlib import Path

SUPERVISOR = """
import json, os, signal, subprocess, sys, time
from pathlib import Path
root = Path(sys.argv[1])
job = json.loads((root/'job.json').read_text())
def save(**state):
    tmp = root/'progress.tmp'
    tmp.write_text(json.dumps(dict(state, updated=time.time())))
    tmp.replace(root/'status.json')
try:
    p = subprocess.Popen(job['argv'], cwd=job['cwd'], start_new_session=True)
    save(status='running', pid=p.pid)
    try:
        code = p.wait(timeout=job['seconds'])
        save(status='done' if code == 0 else 'failed', code=code)
    except subprocess.TimeoutExpired:
        for sig in (signal.SIGTERM, signal.SIGKILL):
            try:
                os.killpg(p.pid, sig)
            except ProcessLookupError:
                break
            if sig == signal.SIGTERM:
                time.sleep(3)
        p.wait()
        save(status='timeout')
except Exception as e:
    save(status='failed', error=str(e))
    raise
"""


def idle(job):
    nv = job["side"] == "nv"
    cmd = (
        [
            "nvidia-smi",
            "--query-gpu=index,memory.used,utilization.gpu",
            "--format=csv,noheader,nounits",
        ]
        if nv
        else ["hy-smi"]
    )
    output = sp.check_output(cmd, text=True, timeout=15)
    wanted = job["env"]["CUDA_VISIBLE_DEVICES"].split(",")
    seen = {}
    if not nv and not re.search(r"VRAM%\s+HCU%", output):
        raise ValueError("Unknown HCU telemetry format")
    for row in output.splitlines():
        fields = row.replace(",", " ").split()
        if not fields or fields[0] not in wanted:
            continue
        values = fields[1:3] if nv else fields[5:7]
        if (
            fields[0] in seen
            or len(values) != 2
            or not all(
                re.fullmatch(r"0+(?:\.0+)?" + ("" if nv else "%"), v) for v in values
            )
        ):
            raise ValueError("Busy device or ambiguous telemetry")
        seen[fields[0]] = values
    if len(seen) != len(wanted):
        raise ValueError("Missing or duplicate device")
    return seen


def remote(request):
    os.umask(0o077)
    action, job = request["action"], request["job"]
    root = Path(job["directory"])
    cwd = Path(job["cwd"])
    if action == "check":
        if not cwd.is_dir() or not os.access(root.parent, os.W_OK | os.X_OK):
            raise ValueError("Check project and existing writable output base")
        env = dict(os.environ, **job["env"])
        exe = shutil.which(job["argv"][0], path=env.get("PATH"))
        if not exe or not Path(exe).is_absolute() or root.exists():
            raise ValueError("Executable unavailable or run directory taken")
        info = {"idle": idle(job)} if job.get("require_idle") else {}
        for name, cmd in [
            ("git", ["git", "rev-parse", "HEAD"]),
            ("probe", ["hcuprobe", "compare", "-h"]),
            ("gpu", ["nvidia-smi", "-L"] if job["side"] == "nv" else ["hy-smi"]),
        ]:
            if shutil.which(cmd[0], path=env.get("PATH")):
                proc = sp.run(
                    cmd,
                    cwd=cwd,
                    env=env,
                    stdout=sp.PIPE,
                    stderr=sp.STDOUT,
                    timeout=15,
                    check=False,
                )
                info[name] = [
                    proc.returncode,
                    proc.stdout.decode(errors="replace")[:1500],
                ]
        return {
            "host": os.uname().nodename,
            "python": sys.version,
            "executable": exe,
            "free_bytes": shutil.disk_usage(root.parent).free,
            "checks": info,
        }
    if action == "start":
        if job.get("require_idle"):
            idle(job)
        root.mkdir()
        (root / "job.json").write_text(json.dumps(job))
        env = dict(os.environ, **job["env"])
        for key in (
            "HCU_BRIDGE_DUMP_CONFIG",
            "HCU_BRIDGE_MONITOR_CONFIG",
            "HCU_PROBE_CONFIG",
            "HCU_PROBE_MONITOR_CONFIG",
        ):
            env.pop(key, None)
        if job["probe"]:
            cfg = root / "probe.json"
            cfg.write_text(json.dumps(job["probe"], indent=2))
            env["HCU_BRIDGE_DUMP_CONFIG"] = str(cfg)
        (root / "status.json").write_text('{"status":"starting"}')
        with (root / "train.log").open("xb") as log:
            sp.Popen(
                [sys.executable, "-c", SUPERVISOR, str(root)],
                stdin=sp.DEVNULL,
                stdout=log,
                stderr=sp.STDOUT,
                env=env,
                start_new_session=True,
            )
        return {"status": "submitted", "directory": str(root)}
    if not root.exists():
        return {"status": "absent"}
    if json.loads((root / "job.json").read_text()) != job:
        raise ValueError("Run specification changed")
    state = json.loads((root / "status.json").read_text())
    if action == "fetch":
        step, rank = request["coordinate"]
        if (
            state["status"] != "done"
            or not job["probe"]
            or step not in job["probe"]["step"]
            or rank not in job["probe"]["rank"]
        ):
            raise ValueError("Check terminal state and planned step/rank")
        folder = root / "probe" / f"step{step}" / f"rank{rank}"
        if (
            folder.resolve() != root.resolve() / folder.relative_to(root)
            or not (folder / "dump.json").is_file()
        ):
            raise ValueError("Missing or linked dump directory")
        files = {}
        total = 0
        for path in folder.rglob("*"):
            if path.is_symlink():
                raise ValueError("Linked dump entry")
            if not path.is_file() or path.suffix not in (".json", ".pt", ".npy"):
                continue
            total += path.stat().st_size
            if total > 64 * 1024**2:
                raise ValueError(
                    "Above 64 MiB, use approved shared storage for full rank"
                )
            raw = path.read_bytes()
            files[str(path.relative_to(folder))] = [
                hashlib.sha256(raw).hexdigest(),
                base64.b64encode(raw).decode(),
            ]
        return dict(state, files=files)
    with (root / "train.log").open("rb") as f:
        f.seek(max(0, os.fstat(f.fileno()).st_size - 1500))
        state["tail"] = f.read().decode(errors="replace")
    if action == "collect" and state["status"] in ("done", "timeout", "failed"):
        state["files"] = {}
        for name in ("train.log", "runtime_config.yaml", "probe.json", "evidence.json"):
            path = root / name
            if not path.is_file():
                continue
            if path.is_symlink() or path.stat().st_size > 32 * 1024**2:
                raise ValueError("Check symlink or file exceeds 32 MiB: " + name)
            raw = path.read_bytes()
            state["files"][name] = [
                hashlib.sha256(raw).hexdigest(),
                base64.b64encode(raw).decode(),
            ]
        state["dumps"] = [
            str(p) for p in (root / "probe").glob("step*/rank*/dump.json")
        ]
    return state
