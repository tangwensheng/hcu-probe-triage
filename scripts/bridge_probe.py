"""Inspect a Bridge runner, or instrument a separate disposable copy after native patches."""
import argparse
import ast
import difflib
import hashlib
import json
import os
from pathlib import Path
import stat
import tempfile

RUNNER = Path("scripts/training/recipe_runner.py")
TEMPLATE = Path(__file__).resolve().parents[1] / "assets/bridge_callback.txt"
CALL = "train_func(config=config, forward_step_func=step_func)"


def sha(data):
    return hashlib.sha256(data).hexdigest()


def compatible(root):
    package = root / "src/megatron/bridge/training"
    try:
        train, callbacks = [ast.parse((package / f).read_text(encoding="utf-8"))
                            for f in ("pretrain.py", "callbacks.py")]
    except FileNotFoundError:
        return False
    accepts = any(isinstance(fn, ast.FunctionDef) and fn.name == "pretrain"
                  and any(arg.arg == "callbacks" for arg in fn.args.args + fn.args.kwonlyargs)
                  for fn in train.body)
    hooks = {"on_train_start", "on_train_step_start", "on_train_step_end", "on_train_end"}
    return accepts and any(isinstance(cls, ast.ClassDef) and cls.name == "Callback"
                           and hooks <= {fn.name for fn in cls.body if isinstance(fn, ast.FunctionDef)}
                           for cls in callbacks.body)


def inspect(data):
    source = data.decode("utf-8")
    tree = ast.parse(source)
    code = ast.unparse(tree)
    markers = [k for k in ("HCU_BRIDGE_DUMP_CONFIG", "HCU_BRIDGE_MONITOR_CONFIG",
                            "HCU_PROBE_CONFIG", "HCU_PROBE_MONITOR_CONFIG",
                            "hcuprobe", "PrecisionDebugger", "TrainerMonitorV2",
                            "--probe-config", "--probe-monitor-config") if k in code]
    base = dict(sha256=sha(data), markers=markers, runtime_verified=False)
    funcs = [f for f in tree.body if isinstance(f, ast.FunctionDef) and f.name == "run_config"]
    if markers:
        body = ast.unparse(funcs[0]) if len(funcs) == 1 else ""
        complete = all(k in body for k in ("HCU_BRIDGE_DUMP_CONFIG", "PrecisionDebugger(",
                       "on_train_step_start", "on_train_step_end", ".start(", ".stop(",
                       ".step(", "callbacks="))
        return dict(base, action="reuse_candidate" if complete else "review_existing"), None
    if len(funcs) != 1:
        return dict(base, action="review_entry"), None
    f = funcs[0]
    nodes = [n for n in ast.walk(f) if isinstance(n, ast.Call)
             and isinstance(n.func, ast.Name) and n.func.id == "train_func"]
    if len(nodes) != 1 or ast.unparse(nodes[0]) != CALL:
        return dict(base, action="review_call"), None
    n = nodes[0]
    lines = source.splitlines(keepends=True)
    i = n.lineno - 1
    if (lines[i].strip() != CALL or lines[i-1].strip() != "train_func = _load_train_function(mode)"
            or n.col_offset != 4 or n.end_lineno != n.lineno):
        return dict(base, action="review_anchor"), None
    nl = "\r\n" if lines[i].endswith("\r\n") else "\n"
    added = TEMPLATE.read_text(encoding="utf-8").replace("\n", nl)
    lines[i] = added.rstrip() + nl
    updated = "".join(lines).encode()
    compile(updated, str(RUNNER), "exec")
    return dict(base, action="insert_candidate", line=n.lineno, after=sha(updated)), updated


def write(path, original, data):
    if path.is_symlink() or path.stat().st_nlink != 1:
        raise ValueError("refuse linked runner")
    fd, name = tempfile.mkstemp(dir=path.parent)
    try:
        with os.fdopen(fd, "wb") as out:
            out.write(data)
        os.chmod(name, stat.S_IMODE(path.stat().st_mode))
        if path.read_bytes() != original:
            raise ValueError("runner changed during inspection")
        os.replace(name, path)
    finally:
        Path(name).unlink(missing_ok=True)


def plan(root, copy=None, restore=False):
    original = (root / RUNNER).resolve(strict=True)
    path = original if copy is None else copy.resolve() / RUNNER
    if copy is not None and (path.resolve(strict=True) != path or path.samefile(original)
                             or path.stat().st_nlink != 1 or root.resolve() in path.parents):
        raise ValueError("supply a separate, unlinked working copy outside the original tree")
    data = path.read_bytes()
    backup = path.with_name(".probe_original")
    if restore:
        if not copy or backup.is_symlink() or not backup.is_file():
            raise ValueError("missing backup")
        old = backup.read_bytes()
        _, expected = inspect(old)
        if data != expected:
            raise ValueError("runner changed since insertion; preserve local edits")
        write(path, data, old)
        backup.unlink()
        return dict(action="restored", sha256=sha(old))
    report, updated = inspect(data)
    report["runner"] = str(path)
    report["callback_api_detected"] = compatible(copy or root)
    if updated is not None and not report["callback_api_detected"]:
        return dict(report, action="review_callback_api")
    if updated is None or copy is None:
        return report
    if inspect(original.read_bytes())[0]["markers"]:
        raise ValueError("original has integration markers; reconcile copies first")
    patch = "".join(difflib.unified_diff(data.decode().splitlines(True),
                    updated.decode().splitlines(True), "a/"+RUNNER.as_posix(), "b/"+RUNNER.as_posix()))
    with backup.open("xb") as out:
        out.write(data)
    write(path, data, updated)
    return dict(report, action="inserted", patch_sha256=sha(patch.encode()), patch=patch)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--apply-copy", type=Path)
    parser.add_argument("--restore", action="store_true")
    args = parser.parse_args()
    try:
        result = plan(args.root, args.apply_copy, args.restore)
    except (OSError, ValueError, SyntaxError) as exc:
        parser.error(str(exc))
    print(json.dumps(result, indent=2))
    return 2 if result["action"].startswith("review_") else 0


if __name__ == "__main__":
    raise SystemExit(main())
