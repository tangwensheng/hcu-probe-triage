"""Find direct Megatron TopKRouter fusion call sites without importing training code."""
import argparse
import ast
import hashlib
import json
from pathlib import Path


def trace(folder):
    hashes, sites, branches = {}, [], []
    for name in ("router.py", "moe_utils.py"):
        raw = (folder / name).read_bytes()
        hashes[name] = hashlib.sha256(raw).hexdigest()
        tree = ast.parse(raw, filename=name)
        if name == "router.py":
            for cls in tree.body:
                if not isinstance(cls, ast.ClassDef) or cls.name != "TopKRouter":
                    continue
                for method in cls.body:
                    if not isinstance(method, ast.FunctionDef):
                        continue
                    for call in ast.walk(method):
                        if isinstance(call, ast.Call):
                            for kw in call.keywords:
                                if kw.arg == "fused" and ast.unparse(kw.value) == "self.config.moe_router_fusion":
                                    sites.append(dict(method=method.name, call=ast.unparse(call.func),
                                                      line=kw.lineno))
        else:
            for fn in tree.body:
                if not isinstance(fn, ast.FunctionDef) or fn.name != "topk_routing_with_score_function":
                    continue
                for node in fn.body:
                    if isinstance(node, ast.If) and ast.unparse(node.test) == "fused":
                        for ret in node.body:
                            if isinstance(ret, ast.Return) and isinstance(ret.value, ast.Call):
                                branches.append(dict(line=ret.lineno, call=ast.unparse(ret.value.func)))
    found = any(s["method"] == "routing" and s["call"] == "topk_routing_with_score_function"
                for s in sites) and any(b["call"] == "fused_topk_with_score_function" for b in branches)
    return dict(directory=str(folder.resolve()), sha256=hashes, router_sites=sites,
                fused_returns=branches, status="static_candidate" if found else "manual_review",
                conditional_bridge_override="model.moe_router_fusion=false" if found else None)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("moe_directory", type=Path)
    args = parser.parse_args()
    report = trace(args.moe_directory)
    print(json.dumps(report, indent=2))
    raise SystemExit(0 if report["status"] == "static_candidate" else 2)
