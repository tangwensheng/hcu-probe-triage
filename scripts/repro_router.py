"""Isolated FP32 sigmoid TopK routing check. Default runs TE on one visible accelerator."""

import argparse
import json

import torch


def inspect(logits, bias, mask, k):
    if mask.shape != logits.shape or mask.dtype != torch.bool:
        raise ValueError("Expected a dense boolean routing map")
    scores = logits.sigmoid() + bias
    top = scores.topk(k + 1, dim=1)
    reference = torch.zeros_like(mask).scatter_(1, top.indices[:, :k], True)
    wrong = (mask != reference).any(1)
    pairs = len(mask) // 2

    def repeated(x):
        return int((x[: pairs * 2 : 2] == x[1::2]).all(1).sum())

    invalid = mask.sum(1) != k
    gap = scores.masked_fill(mask, -float("inf")).amax(1) - scores.masked_fill(
        ~mask, float("inf")
    ).amin(1)
    return {
        "odd_wrong": int(wrong[1::2].sum()),
        "even_wrong": int(wrong[::2].sum()),
        "repeated_pairs": repeated(mask),
        "reference_repeated_pairs": repeated(reference),
        "boundary_ties": int((top.values[:, k - 1] == top.values[:, k]).sum()),
        "invalid_rows": int(invalid.sum()),
        "strict_score_violations": int(((gap > 0) & ~invalid).sum()),
        "max_missed_score_gap": float(gap[~invalid].max())
        if (~invalid).any()
        else None,
    }


def run(z, b, k, operator):
    rows = []
    for offset in (0, 1, 2):
        x = z.roll(offset, 0)
        mask = operator(x.clone(), b.clone(), k)
        if not offset:
            initial = mask.clone()
        rows.append(
            dict(
                offset=offset,
                **inspect(x, b, mask, k),
                after_undo_vs_initial=int(
                    (mask.roll(-offset, 0) != initial).any(1).sum()
                ),
            )
        )
    return rows


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--rows", type=int, default=128)
    p.add_argument("--experts", type=int, default=288)
    p.add_argument("--k", type=int, default=8)
    p.add_argument("--seed", type=int, default=1234)
    p.add_argument(
        "--cpu-reference",
        action="store_true",
        help="Exercise the checker only, without TE",
    )
    args = p.parse_args()
    if not (args.rows >= 2 and 1 <= args.k < args.experts):
        p.error("Require rows >= 2 and 1 <= K < experts")
    device = "cpu" if args.cpu_reference else "cuda"
    version = None
    if args.cpu_reference:

        def operator(x, b, k):
            indices = (x.sigmoid() + b).topk(k, dim=1).indices
            return torch.zeros_like(x, dtype=torch.bool).scatter_(1, indices, True)
    else:
        import transformer_engine as te
        from transformer_engine.pytorch.router import fused_topk_with_score_function

        version = te.__version__

        def operator(x, b, k):
            return fused_topk_with_score_function(
                logits=x,
                topk=k,
                use_pre_softmax=True,
                num_groups=1,
                group_topk=1,
                scaling_factor=2.5,
                score_function="sigmoid",
                expert_bias=b,
            )[1]

    z = torch.randn(
        args.rows,
        args.experts,
        generator=torch.Generator().manual_seed(args.seed),
        dtype=torch.float32,
    ).to(device)
    b = torch.linspace(6.76, 7.11, args.experts, device=device, dtype=torch.float32)
    rows = run(z, b, args.k, operator)
    review = any(
        r["odd_wrong"]
        or r["even_wrong"]
        or r["invalid_rows"]
        or r["after_undo_vs_initial"]
        for r in rows
    )
    print(
        json.dumps(
            {
                "options": vars(args),
                "torch": torch.__version__,
                "te": version,
                "backend": "cpu_reference_only" if args.cpu_reference else "te_fused",
                "tests": rows,
                "status": "review" if review else "no_difference_observed",
            },
            indent=2,
            allow_nan=False,
        )
    )
    return 2 if review else 0


if __name__ == "__main__":
    raise SystemExit(main())
