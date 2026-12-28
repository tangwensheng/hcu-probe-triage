"""Quantify Newton-Schulz (Muon orthogonalization) precision loss across dtypes.

Motivation: Muon's Newton-Schulz step can silently drop to BF16 arithmetic.
With emerging_optimizers 0.5.0, ``torch.get_float32_matmul_precision() == "medium"``
casts the normalized input to bfloat16 and runs every NS iteration in bf16
(Megatron ``--muon-fp32-matmul-prec medium``), while ``high`` keeps fp32/TF32.
A 5-step quintic NS in bf16 is ~5x less accurate against an fp64 reference than
in fp32, and because the two platforms' bf16 GEMMs round in different orders,
the HCU and NV NS outputs also differ bitwise from the first step
(``A = X @ X.mT``) on.

This script runs the same quintic NS schedule three ways on one fixed input --
fp64 reference, fp32 ("high"), bf16 ("medium", mirroring the emerging_optimizers
code path) -- and reports max/mean error vs the fp64 reference plus output md5,
so the precision loss and the step where the paths diverge can be quantified.
If emerging_optimizers is importable, its ``newton_schulz`` is also run with
``fp32_matmul_precision("high")`` and ``("medium")`` for confirmation.

Usage:
  python scripts/check_ns_precision.py [--shape 1024x1024] [--seed 42]
      [--steps 5] [--device cpu|cuda|auto] [--json]

Output is a JSON object on stdout. Exit code 0 on success, 2 on bad arguments.
"""

import argparse
import hashlib
import json
import sys

import torch

# quintic coefficient set of emerging_optimizers (muon_utils._COEFFICIENT_SETS)
QUINTIC = [
    (4.0848, -6.8946, 2.9270),
    (3.9505, -6.3029, 2.6377),
    (3.7418, -5.5913, 2.3037),
    (2.8769, -3.1427, 1.2046),
    (2.8366, -3.0525, 1.2012),
]

EPS = 1e-15


def coefficients(steps, coeffs=QUINTIC):
    return [coeffs[i % len(coeffs)] for i in range(steps)]


def md5_of(t):
    raw = t.detach().to("cpu").contiguous().view(torch.uint8).numpy().tobytes()
    return hashlib.md5(raw).hexdigest()[:12]


def _normalize(x):
    norm = torch.linalg.vector_norm(x, dim=(-2, -1), keepdim=True).clamp_min(EPS)
    return x / norm


def newton_schulz(x, coeffs, dtype=None):
    """Quintic Newton-Schulz on x (2-D, float32/float64).

    dtype=None keeps x's dtype (fp64 reference or fp32 "high" path); dtype=torch.bfloat16
    mirrors emerging_optimizers' medium branch: normalize in x's dtype, cast to bf16,
    then run every matmul/addmm in bf16 (results rounded to bf16 each step).
    """
    transpose = x.size(-2) > x.size(-1)
    X = x.mT if transpose else x
    X = _normalize(X)
    if dtype is not None:
        X = X.to(dtype)
    for a, b, c in coeffs:
        A = X @ X.mT
        B = torch.addmm(A, A, A, alpha=c, beta=b)
        X = torch.addmm(X, B, X, alpha=1.0, beta=a)
    X = X.to(torch.float32)
    if transpose:
        X = X.mT
    return X


def newton_schulz_steps(x, coeffs, dtype):
    """Same as newton_schulz but returns per-step (md5, sum) of the bf16 path."""
    transpose = x.size(-2) > x.size(-1)
    X = x.mT if transpose else x
    X = _normalize(X).to(dtype)
    steps = []
    for a, b, c in coeffs:
        A = X @ X.mT
        B = torch.addmm(A, A, A, alpha=c, beta=b)
        X = torch.addmm(X, B, X, alpha=1.0, beta=a)
        steps.append({"md5": md5_of(X), "sum": round(float(X.float().sum()), 4),
                      "absmax": round(float(X.float().abs().max()), 4)})
    return steps


def error_vs_reference(y, ref):
    d = (y.float() - ref.float()).abs()
    scale = float(ref.float().abs().max())
    return {
        "max_abs": round(float(d.max()), 7),
        "mean_abs": round(float(d.mean()), 8),
        "max_rel": round(float(d.max()) / max(scale, EPS), 6),
    }


def run_eo(x, coeffs, ref):
    """Optional confirmation with emerging_optimizers.newton_schulz when installed."""
    try:
        from emerging_optimizers.orthogonalized_optimizers import muon_utils
        from emerging_optimizers.utils import fp32_matmul_precision
    except Exception:
        return None
    out = {}
    for name, prec in (("high", "high"), ("medium", "medium")):
        with fp32_matmul_precision(prec):
            y = muon_utils.newton_schulz(x.float().clone(), steps=len(coeffs),
                                         coefficient_type="quintic").to("cpu")
        out[name] = dict(error_vs_reference(y, ref), md5=md5_of(y))
    return out


def run(shape, seed, steps, device):
    torch.manual_seed(seed)
    x_cpu = torch.randn(shape[0], shape[1], dtype=torch.float32) * 0.02
    x = x_cpu.to(device)
    coeffs = coefficients(steps)

    ref = newton_schulz(x_cpu.double(), coeffs).float()
    prev = torch.get_float32_matmul_precision()
    try:
        torch.set_float32_matmul_precision("high")
        y_high = newton_schulz(x, coeffs).to("cpu")
    finally:
        torch.set_float32_matmul_precision(prev)
    y_med = newton_schulz(x, coeffs, dtype=torch.bfloat16).to("cpu")
    med_steps = newton_schulz_steps(x, coeffs, torch.bfloat16)

    paths = {
        "high_fp32": dict(error_vs_reference(y_high, ref), md5=md5_of(y_high)),
        "medium_bf16": dict(error_vs_reference(y_med, ref), md5=md5_of(y_med),
                            steps=med_steps),
    }
    ratio = paths["medium_bf16"]["max_abs"] / max(paths["high_fp32"]["max_abs"], 1e-30)
    result = {
        "torch": torch.__version__,
        "device": str(device),
        "shape": list(shape),
        "seed": seed,
        "steps": steps,
        "coeff": "quintic",
        "paths": paths,
        "medium_over_high_error_ratio": round(ratio, 2),
        "medium_vs_high_max_abs": round(float((y_med - y_high).abs().max()), 7),
    }
    eo = run_eo(x, coeffs, ref)
    if eo is not None:
        result["emerging_optimizers"] = eo
    return result


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--shape", default="1024x1024", help="MxN, default 1024x1024")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--steps", type=int, default=5)
    p.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda"])
    p.add_argument("--json", action="store_true", help="print JSON (default)")
    args = p.parse_args(argv)
    try:
        m, n = (int(v) for v in args.shape.lower().split("x"))
        if m <= 0 or n <= 0 or args.steps <= 0:
            raise ValueError
    except ValueError:
        print(json.dumps({"error": "invalid --shape or --steps"}))
        return 2
    device = "cuda" if (args.device == "auto" and torch.cuda.is_available()) else (
        "cpu" if args.device == "auto" else args.device)
    if device == "cuda" and not torch.cuda.is_available():
        print(json.dumps({"error": "cuda not available"}))
        return 2
    result = run((m, n), args.seed, args.steps, device)
    print(json.dumps(result, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
