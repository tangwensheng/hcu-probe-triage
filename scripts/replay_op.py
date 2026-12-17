"""Isolated forward or VJP A/B/A on fixed tensors. No user-defined imports or eval."""

import argparse
import hashlib
import json
from pathlib import Path

import torch
from check_tensor import inspect_pair
from torch.nn import functional as F

ARITY = {
    "linear": (2, 3),
    "matmul": (2,),
    "rms_norm": (2,),
    "softmax": (1,),
    "silu": (1,),
    "gelu": (1,),
    "sdpa": (3,),
}


def invoke(op, x, eps):
    if op == "linear":
        return F.linear(*x)
    if op == "matmul":
        return torch.matmul(*x)
    if op == "softmax":
        return F.softmax(x[0], dim=-1)
    if op == "rms_norm":
        return F.rms_norm(x[0], (x[0].shape[-1],), weight=x[1], eps=eps)
    if op == "sdpa":
        return F.scaled_dot_product_attention(*x, dropout_p=0.0, is_causal=False)
    if op == "gelu":
        return F.gelu(x[0])
    if op == "silu":
        return F.silu(x[0])
    raise ValueError("Unsupported operator")


def replay(op, inputs, device, variant, grad=None, eps=1e-6, observed=None):
    if len(inputs) not in ARITY[op] or not 0 < eps < float("inf"):
        raise ValueError("Check arity or epsilon")
    if not all(
        isinstance(v, torch.Tensor)
        and v.is_floating_point()
        and bool(v.isfinite().all())
        for v in inputs + ([grad] if grad is not None else [])
    ):
        raise ValueError("Use finite floating tensors")

    def run(dtype):
        args = [
            t.detach()
            .clone()
            .to(device=device, dtype=dtype or t.dtype)
            .requires_grad_(grad is not None)
            for t in inputs
        ]
        y = invoke(op, args, eps)
        if grad is not None:
            y = torch.autograd.grad(y, args[0], grad.to(y))[0]
        return y.detach().cpu()

    a = run(None)
    b = run(getattr(torch, variant))
    c = run(None)
    if a.dtype == b.dtype:
        raise ValueError("Choose a distinct compute dtype")
    result = {
        "operator": op,
        "direction": "input_vjp" if grad is not None else "forward",
        "device": device,
        "torch": torch.__version__,
        "dtype_a": str(a.dtype),
        "dtype_b": str(b.dtype),
        "a_vs_b": inspect_pair(a.double(), b.double()),
        "a_vs_restored": inspect_pair(a, c),
        "status": "sensitivity_only",
    }
    if observed is not None:
        result["a_vs_observed"] = inspect_pair(a, observed)
        if not result["a_vs_observed"]["bitwise_equal"]:
            result["status"] = "training_output_not_reproduced"
    if not result["a_vs_restored"]["bitwise_equal"]:
        result["status"] = "unstable"
    if any(
        isinstance(x, dict) and x.get("status") == "nonfinite" for x in result.values()
    ):
        result["status"] = "nonfinite"
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("op", choices=ARITY)
    p.add_argument("inputs", type=Path, nargs="+")
    p.add_argument("--grad", type=Path)
    p.add_argument("--observed", type=Path)
    p.add_argument("--eps", type=float, default=1e-6)
    p.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    p.add_argument("--variant", choices=["float32", "float64"], default="float64")
    a = p.parse_args()
    hashes = {}

    def get(path):
        if path is None:
            return None
        hashes[str(path)] = hashlib.sha256(path.read_bytes()).hexdigest()
        return torch.load(path, map_location="cpu", weights_only=True)

    r = replay(
        a.op,
        [get(path) for path in a.inputs],
        a.device,
        a.variant,
        get(a.grad),
        a.eps,
        get(a.observed),
    )
    print(json.dumps(dict(r, sha256=hashes, eps=a.eps), indent=2, allow_nan=False))
    return 0 if r["status"] == "sensitivity_only" else 2


if __name__ == "__main__":
    raise SystemExit(main())
