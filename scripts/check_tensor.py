"""Inspect a trusted pair of single-tensor torch dumps on CPU."""

import argparse
import hashlib
from fractions import Fraction
import json
from pathlib import Path

import torch


def inspect_pair(a, b, k=None, limit=5):
    if not all(
        isinstance(t, torch.Tensor)
        and t.layout == torch.strided
        and not t.is_quantized
        and not t.is_complex()
        for t in (a, b)
    ):
        raise ValueError("Expected dense real tensors")
    if a.shape != b.shape or a.dtype != b.dtype or not a.numel():
        raise ValueError("Check shape, dtype and empty tensors")
    if k is not None and (
        a.dtype != torch.bool or a.ndim != 2 or not 1 <= k <= a.size(1)
    ):
        raise ValueError("Expected bool [tokens, experts] and valid K")
    a, b = (t.detach().cpu().contiguous() for t in (a, b))
    diff = a != b
    n = int(diff.sum())
    out = {
        "shape": list(a.shape),
        "dtype": str(a.dtype),
        "elements": a.numel(),
        "bitwise_equal": torch.equal(
            a.reshape(-1).view(torch.uint8), b.reshape(-1).view(torch.uint8)
        ),
        "unequal": n,
        "unequal_fraction": n / a.numel(),
        "status": "observed",
    }
    if a.is_floating_point():
        bad = [int((~torch.isfinite(t)).sum()) for t in (a, b)]
        if any(bad):
            return dict(
                out,
                status="nonfinite",
                target_nonfinite=bad[0],
                golden_nonfinite=bad[1],
            )
        x, y = a.double().flatten(), b.double().flatten()
        d = (x - y).abs()
        nz = y != 0
        nx, ny = x.norm(), y.norm()
        out.update(
            max_abs=d.max().item(),
            l2=d.norm().item(),
            max_relative_nonzero=(d[nz] / y[nz].abs()).max().item()
            if nz.any()
            else None,
            golden_zero_mismatches=int(((~nz) & (x != 0)).sum()),
            cosine=torch.dot(x / nx, y / ny).item() if nx and ny else None,
        )
        out["largest"] = [
            {"flat_index": i, "target": x[i].item(), "golden": y[i].item()}
            for i in d.topk(min(n, limit)).indices.tolist()
        ]
    if k is not None:
        changed = diff.any(1)
        common = (a & b).sum(1)
        out.update(
            changed_tokens=int(changed.sum()),
            changed_token_fraction=changed.double().mean().item(),
            shared_assignments=int(common.sum()),
            k=k,
            invalid_k_rows=[int((t.sum(1) != k).sum()) for t in (a, b)],
        )
        if any(out["invalid_k_rows"]):
            out["status"] = "review_k_or_padding"
        else:
            out["assignment_overlap"] = int(common.sum()) / (k * a.size(0))
            pairs = a.size(0) // 2
            if pairs:
                out["row_pattern"] = {
                    "pairs": pairs,
                    "changed_even": int(changed[::2].sum()),
                    "changed_odd": int(changed[1::2].sum()),
                    "repeated_pairs": [
                        int((t[: 2 * pairs : 2] == t[1::2]).all(1).sum())
                        for t in (a, b)
                    ],
                }
        out["examples"] = [
            {
                "row": i,
                "target_only": (a[i] & ~b[i]).nonzero().flatten().tolist(),
                "golden_only": (b[i] & ~a[i]).nonzero().flatten().tolist(),
            }
            for i in changed.nonzero().flatten()[:limit].tolist()
        ]
    return out


def axis_matches(target, golden):
    """Infer target[j] = golden[mapping[j]] using half slices and verify all bytes."""
    results = []
    for axis, count in enumerate(target.shape):
        if count < 2:
            continue
        width = target.numel() // count
        item = dict(axis=axis, count=count)
        results.append(item)
        if width < 2 or count > 65536:
            item["status"] = "insufficient_holdout_or_too_many_slices"
            continue

        def rows(t):
            return (t.detach().cpu().movedim(axis, 0).contiguous()
                    .reshape(count, width).view(torch.uint8).numpy())

        a, b = rows(target), rows(golden)
        split = (width // 2) * target.element_size()
        def signature(row):
            return hashlib.sha256(row[:split]).digest()

        ref = {signature(row): i for i, row in enumerate(b)}
        mapping = [ref.get(signature(row)) for row in a]
        if None in mapping:
            item["status"] = "no_match"
        elif len(ref) != count:
            item["status"] = "ambiguous_fit"
        elif len(set(mapping)) != count:
            item["status"] = "not_bijective"
        elif any(not (a[j] == b[k]).all() for j, k in enumerate(mapping)):
            item["status"] = "full_check_failed"
        else:
            offsets = {(j - k) % count for j, k in enumerate(mapping)}
            item.update(status="exact_permutation", target_to_golden=mapping,
                        checked_elements=target.numel(),
                        held_out_elements=count * (width - width // 2))
            if len(offsets) == 1:
                item["roll_shift_mod_size"] = offsets.pop()
    return results


def scale_test(target, golden):
    """Propose a scalar on alternate elements; verify every byte in source dtype."""
    y, x = [t.detach().cpu().contiguous().flatten() for t in (target, golden)]
    a, b = x[::2].double(), y[::2].double()
    if not a.count_nonzero() or not x[1::2].count_nonzero():
        return {"status": "insufficient_nonzero_support"}
    estimate = (a @ b / (a @ a)).item()
    if not float("-inf") < estimate < float("inf"):
        return {"status": "unstable_fit"}
    result = dict(status="unconfirmed", estimate=estimate,
                  held_out_nonzero=int(x[1::2].count_nonzero()))
    for factor in dict.fromkeys([float(Fraction(estimate).limit_denominator(d))
                                 for d in (16, 256, 4096)] + [estimate]):
        pred = (x.double() * factor).to(x.dtype)
        if torch.equal(pred.view(torch.uint8), y.view(torch.uint8)):
            result.update(status="exact_reconstruction", factor=factor, checked=x.numel())
            break
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("target", type=Path)
    p.add_argument("golden", type=Path)
    p.add_argument("--router-top-k", type=int)
    p.add_argument("--scale", action="store_true", help="Fit and byte-check a global scale")
    p.add_argument("--axes", action="store_true",
                   help="Test exact single-axis permutations on finite differing tensors (NumPy)")
    args = p.parse_args()
    try:
        tensors, files = [], []
        for path in (args.target, args.golden):
            with path.open("rb") as f:
                digest = hashlib.sha256()
                for block in iter(lambda: f.read(1048576), b""):
                    digest.update(block)
                files.append({"path": str(path), "sha256": digest.hexdigest()})
                f.seek(0)
                tensors.append(torch.load(f, map_location="cpu", weights_only=True))
        result = inspect_pair(*tensors, k=args.router_top_k)
        if args.scale and result["status"] == "observed" and tensors[0].is_floating_point():
            if not result["bitwise_equal"]:
                result["scale"] = scale_test(*tensors)
        if args.axes and result["status"] == "observed" and not result["bitwise_equal"]:
            result["axes"] = axis_matches(*tensors)
        print(
            json.dumps(
                dict(result, target=files[0], golden=files[1]),
                allow_nan=False,
                indent=2,
            )
        )
        return 0 if result["status"] == "observed" else 2
    except (ValueError, RuntimeError, OSError, OverflowError) as exc:
        p.error(str(exc))


if __name__ == "__main__":
    raise SystemExit(main())
