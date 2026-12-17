"""Report a named Python method's calls, guards and config reads. Never import the source."""

import argparse
import ast
import hashlib
import json
from pathlib import Path


class Visitor(ast.NodeVisitor):
    def __init__(self):
        self.guards = []
        self.calls = []
        self.reads = set()

    def visit_If(self, node):
        condition = ast.unparse(node.test)
        self.visit(node.test)
        for expr, items in (
            (condition, node.body),
            ("not (" + condition + ")", node.orelse),
        ):
            self.guards.append(expr)
            for item in items:
                self.visit(item)
            self.guards.pop()

    def visit_IfExp(self, node):
        self.visit_If(ast.If(test=node.test, body=[node.body], orelse=[node.orelse]))

    def visit_Attribute(self, node):
        if isinstance(node.ctx, ast.Load) and ast.unparse(node.value).split(".")[
            -1
        ] in ("config", "cfg", "args"):
            self.reads.add((node.lineno, ast.unparse(node)))
        self.generic_visit(node)

    def visit_Call(self, node):
        self.calls.append(
            {
                "line": node.lineno,
                "callee": ast.unparse(node.func),
                "guards": list(self.guards),
                "keyword_bindings": {
                    k.arg: ast.unparse(k.value)
                    for k in node.keywords
                    if k.arg and isinstance(k.value, (ast.Attribute, ast.Name))
                },
            }
        )
        self.generic_visit(node)

    def visit_FunctionDef(self, node):
        pass

    visit_AsyncFunctionDef = visit_FunctionDef
    visit_ClassDef = visit_FunctionDef


def trace(file, qualified):
    raw = file.read_bytes()
    node = ast.parse(raw)
    for name in qualified.split("."):
        hits = [
            n
            for n in node.body
            if isinstance(n, (ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef))
            and n.name == name
        ]
        if len(hits) != 1:
            raise ValueError("Missing or ambiguous definition: " + name)
        node = hits[0]
    if isinstance(node, ast.ClassDef):
        raise TypeError("Specify a method")
    v = Visitor()
    for stmt in node.body:
        v.visit(stmt)
    return {
        "sha256": hashlib.sha256(raw).hexdigest(),
        "symbol": qualified,
        "status": "static_only",
        "calls": v.calls,
        "config_reads": sorted(v.reads),
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("file", type=Path)
    p.add_argument("qualified")
    args = p.parse_args()
    print(json.dumps(trace(args.file, args.qualified), indent=2))
