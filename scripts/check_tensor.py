"""Inspect a trusted pair of single-tensor torch dumps on CPU."""

import argparse
import hashlib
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


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("target", type=Path)
    p.add_argument("golden", type=Path)
    p.add_argument("--router-top-k", type=int)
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
