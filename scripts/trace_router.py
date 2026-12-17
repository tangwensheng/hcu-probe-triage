"""Conservatively trace TopKRouter fusion in Megatron source, without importing it."""

import argparse
import ast
import hashlib
import json
from pathlib import Path

MAIN = "self.config.moe_router_fusion"
AUX = "self.config.moe_router_aux_loss_fusion"


def switch(expr):
    if isinstance(expr, ast.BoolOp) and isinstance(expr.op, ast.And):
        expr = expr.values[0]
    return ast.unparse(expr) in (MAIN, AUX) and ast.unparse(expr)


def sites(block):
    # Follow only assignments dominating a call in the same straight-line suite.
    bindings = {}
    for stmt in block:
        if isinstance(stmt, ast.If):
            yield from sites(stmt.body)
            yield from sites(stmt.orelse)
            bindings.clear()
            continue
        if not isinstance(stmt, (ast.Assign, ast.AnnAssign, ast.Return, ast.Expr)):
            bindings.clear()
            continue
        if stmt.value is None:
            continue
        for call in ast.walk(stmt.value):
            if not isinstance(call, ast.Call):
                continue
            for kw in call.keywords:
                if kw.arg != "fused":
                    continue
                value, line = bindings.get(ast.unparse(kw.value), (kw.value, kw.lineno))
                flag = switch(value)
                if flag:
                    yield {
                        "call": ast.unparse(call.func),
                        "line": kw.lineno,
                        "switch": flag,
                        "expression": ast.unparse(value),
                        "defined_at": line,
                    }
        for node in ast.walk(stmt):
            if isinstance(node, ast.Name) and isinstance(node.ctx, ast.Store):
                bindings.pop(node.id, None)
        if (
            isinstance(stmt, ast.Assign)
            and len(stmt.targets) == 1
            and isinstance(stmt.targets[0], ast.Name)
        ):
            bindings[stmt.targets[0].id] = (stmt.value, stmt.lineno)


def trace(folder):
    hashes, calls, branches, linkage = {}, [], [], []

    def parse(path):
        raw = path.read_bytes()
        hashes[path.name] = hashlib.sha256(raw).hexdigest()
        return ast.parse(raw, filename=str(path))

    for cls in parse(folder / "router.py").body:
        if isinstance(cls, ast.ClassDef) and cls.name == "TopKRouter":
            for fn in cls.body:
                if isinstance(fn, ast.FunctionDef):
                    calls.extend(dict(method=fn.name, **s) for s in sites(fn.body))
    for fn in parse(folder / "moe_utils.py").body:
        if (
            isinstance(fn, ast.FunctionDef)
            and fn.name == "topk_routing_with_score_function"
        ):
            for node in fn.body:
                if isinstance(node, ast.If) and ast.unparse(node.test) == "fused":
                    for ret in node.body:
                        if isinstance(ret, ast.Return) and isinstance(
                            ret.value, ast.Call
                        ):
                            branches.append(
                                {
                                    "line": ret.lineno,
                                    "call": ast.unparse(ret.value.func),
                                }
                            )
    cfg = folder.parent / "transformer_config.py"
    if cfg.is_file():
        for node in ast.walk(parse(cfg)):
            if (
                isinstance(node, ast.If)
                and ast.unparse(node.test) == "self.moe_router_aux_loss_fusion is None"
            ):
                for stmt in node.body:
                    if (
                        ast.unparse(stmt)
                        == "self.moe_router_aux_loss_fusion = self.moe_router_fusion"
                    ):
                        linkage.append(stmt.lineno)
    found = any(
        s["method"] == "routing"
        and s["call"] == "topk_routing_with_score_function"
        and s["switch"] == MAIN
        for s in calls
    ) and any(b["call"] == "fused_topk_with_score_function" for b in branches)
    return {
        "directory": str(folder.resolve()),
        "sha256": hashes,
        "router_sites": calls,
        "fused_returns": branches,
        "aux_inherits_main_at": linkage,
        "status": "static_candidate" if found else "manual_review",
        "conditional_bridge_override": "model.moe_router_fusion=false"
        if found
        else None,
        "next_check": "Verify effective main and auxiliary flags before and after override; inspect runtime guards.",
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("moe_directory", type=Path)
    try:
        report = trace(parser.parse_args().moe_directory)
    except (OSError, SyntaxError) as exc:
        parser.error(str(exc))
    print(json.dumps(report, indent=2))
    raise SystemExit(0 if report["status"] == "static_candidate" else 2)
