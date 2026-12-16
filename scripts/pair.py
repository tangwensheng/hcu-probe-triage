"""Offline plan, then explicit SSH operations. Linux hosts, optional docker exec."""

import argparse
import base64
import hashlib
import json
import re
import shlex
import subprocess
import sys
import time
from pathlib import Path, PurePosixPath

HERE = Path(__file__).resolve().parent
SIDES = ("hcu", "nv")


def require(ok, msg):
    if not ok:
        raise ValueError(msg)


def token(s):
    return isinstance(s, str) and re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_.-]*", s)


def build(spec, run, probe):
    require(token(run), "Use a simple run id")
    secs = spec["seconds"]
    require(type(secs) is int and secs > 0, "Set positive timeout")
    result = {}
    for side in SIDES:
        cfg = spec[side]
        require(
            token(cfg["host"])
            and (not cfg.get("container") or token(cfg["container"])),
            "Use SSH alias and container name",
        )
        for key in ("cwd", "base"):
            path = PurePosixPath(cfg[key])
            require(
                path.is_absolute() and len(path.parts) > 1 and ".." not in path.parts,
                "Check Linux paths",
            )
        root = str(PurePosixPath(cfg["base"]) / (run + "-" + side))

        def expand(s, root=root):
            return s.replace("{run}", root)

        argv = cfg["argv"]
        require(
            isinstance(argv, list) and argv and all(isinstance(x, str) for x in argv),
            "argv must be an array",
        )
        env = {k: expand(v) for k, v in cfg.get("env", {}).items()}
        require(
            not any("PROBE" in k and "CONFIG" in k for k in env),
            "Use --probe for capture",
        )
        require(re.fullmatch(r"\d+(,\d+)*", cfg["devices"]), "Specify assigned devices")
        env.update(
            CUDA_VISIBLE_DEVICES=cfg["devices"],
            OUTPUT_DIR=root,
            RUN_DIR=root,
            CHECKPOINT_PATH=root + "/checkpoints",
        )
        if side == "hcu":
            env["HIP_VISIBLE_DEVICES"] = cfg["devices"]
        result[side] = {
            "host": cfg["host"],
            "container": cfg.get("container"),
            "job": {
                "side": side,
                "seconds": secs,
                "cwd": cfg["cwd"],
                "directory": root,
                "env": env,
                "argv": list(map(expand, argv)),
                "probe": dict(probe, dump_path=root + "/probe") if probe else None,
            },
        }
    return result


def rpc(endpoint, action, coordinate=None):
    require(
        token(endpoint["host"])
        and (not endpoint["container"] or token(endpoint["container"])),
        "Invalid endpoint",
    )
    cmd = [
        "ssh",
        "-T",
        "-o",
        "BatchMode=yes",
        "-o",
        "StrictHostKeyChecking=yes",
        "-o",
        "ConnectTimeout=10",
        endpoint["host"],
    ]
    prefix = (
        ["docker", "exec", "-i", endpoint["container"]] if endpoint["container"] else []
    )
    cmd.append(shlex.join(prefix + ["python3", "-"]))
    payload = json.dumps(
        {"action": action, "job": endpoint["job"], "coordinate": coordinate}
    )
    code = (
        (HERE / "linux_job.py").read_text(encoding="utf-8")
        + "\nprint(json.dumps(remote(json.loads("
        + repr(payload)
        + "))))\n"
    )
    proc = subprocess.run(
        cmd, input=code.encode(), capture_output=True, timeout=100, check=False
    )
    if proc.returncode:
        raise RuntimeError(proc.stderr.decode(errors="replace")[-1500:])
    return json.loads(proc.stdout)


def write(path, data):
    with path.open("x", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "action",
        choices=["plan", "check", "start", "status", "watch", "collect", "fetch"],
    )
    p.add_argument("folder", type=Path)
    p.add_argument("--spec", type=Path)
    p.add_argument("--probe", type=Path)
    p.add_argument("--side", choices=SIDES)
    p.add_argument("--wait", type=int, default=600)
    p.add_argument("--coordinate", nargs=2, type=int, metavar=("STEP", "RANK"))
    a = p.parse_args()
    root = a.folder.resolve()
    file = root / "pair.json"
    if a.action == "plan":
        require(a.spec and not a.side, "Supply --spec for both endpoints")
        probe = json.loads(a.probe.read_text(encoding="utf-8-sig")) if a.probe else None
        if a.probe:
            require(
                isinstance(probe, dict)
                and probe.get("task") in ("statistics", "tensor")
                and probe.get("level") in ("L0", "L1", "mix")
                and probe["task"] in probe
                and all(
                    isinstance(probe.get(k), list)
                    and probe[k]
                    and all(type(i) is int and i >= 0 for i in probe[k])
                    for k in ("step", "rank")
                ),
                "Require explicit probe task, level, ranks and steps",
            )
        pair = build(
            json.loads(a.spec.read_text(encoding="utf-8-sig")), root.name, probe
        )
        root.mkdir(parents=True)
        write(file, pair)
        print(file)
        return 0
    require(not a.spec and not a.probe, "Only plan accepts input configuration")
    require(
        (a.action == "fetch") == bool(a.coordinate),
        "Only fetch requires --coordinate STEP RANK",
    )
    pair = json.loads(file.read_text(encoding="utf-8"))
    sides = [a.side] if a.side else SIDES
    if a.action in ("start", "check"):
        for side in sides:
            info = rpc(pair[side], "check")
            print(side, info, flush=True)
            write(root / (side + "-check-" + str(time.time_ns()) + ".json"), info)
        if a.action == "check":
            return 0
    deadline = time.monotonic() + a.wait
    while True:
        states = []
        for side in sides:
            response = rpc(
                pair[side], "status" if a.action == "watch" else a.action, a.coordinate
            )
            files = response.pop("files", {})
            if files:
                dst = root / side
                if a.coordinate:
                    dst = (
                        dst
                        / "probe"
                        / f"step{a.coordinate[0]}"
                        / f"rank{a.coordinate[1]}"
                    )
                dst.mkdir(exist_ok=True, parents=True)
                for name, (digest, encoded) in files.items():
                    if a.coordinate:
                        require(
                            all(
                                re.fullmatch(r"[A-Za-z0-9_.-]+", part)
                                and part not in (".", "..")
                                for part in name.split("/")
                            )
                            and name.endswith((".json", ".pt", ".npy")),
                            "Unexpected dump filename",
                        )
                    else:
                        require(
                            name
                            in (
                                "train.log",
                                "runtime_config.yaml",
                                "probe.json",
                                "evidence.json",
                            ),
                            "Unexpected filename",
                        )
                    data = base64.b64decode(encoded, validate=True)
                    require(
                        hashlib.sha256(data).hexdigest() == digest, "Transfer mismatch"
                    )
                    path = dst / name
                    require(
                        dst.resolve() in path.resolve().parents
                        and root in dst.resolve().parents,
                        "Unexpected path",
                    )
                    path.parent.mkdir(exist_ok=True, parents=True)
                    if path.exists():
                        require(path.read_bytes() == data, "Conflicting local artifact")
                    else:
                        with path.open("xb") as f:
                            f.write(data)
                write(
                    dst / ("receipt-" + str(time.time_ns()) + ".json"),
                    dict(response, sha256={k: v[0] for k, v in files.items()}),
                )
            states.append(response["status"])
            print(side, response, flush=True)
        if a.action != "watch" or not {"running", "starting"}.intersection(states):
            return 0 if all(s in ("submitted", "done") for s in states) else 2
        if time.monotonic() >= deadline:
            return 2
        time.sleep(min(15, max(0, deadline - time.monotonic())))


if __name__ == "__main__":
    try:
        sys.exit(main())
    except (
        OSError,
        ValueError,
        KeyError,
        RuntimeError,
        subprocess.TimeoutExpired,
    ) as e:
        sys.exit(str(e))
