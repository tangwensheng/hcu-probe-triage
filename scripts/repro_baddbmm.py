"""Check BF16 batched matrix arithmetic with controlled operand addresses."""
import argparse
import json
import math

import torch


def run(device, batch=2, size=128, repeats=1):
    x = torch.eye(size, dtype=torch.bfloat16, device=device).repeat(batch, 1, 1)
    identity = torch.eye(size, dtype=torch.bfloat16).expand(batch, -1, -1)
    expected = -identity.float()
    # Independent control for object identity vs pointer vs backing storage.
    pair = torch.stack((x, x))
    cases = [
        ('shared', x, x),
        ('clone_right', x, x.clone()),
        ('restored', x, x),
        ('view', x, x.view_as(x)),
        ('offset', pair[0], pair[1]),
    ]
    results = []
    for repeat in range(repeats):
        for case, left, right in cases:
            if not (torch.equal(left.cpu(), identity) and torch.equal(right.cpu(), identity)):
                raise RuntimeError('An input changed; cannot compare address conditions')
            y = torch.baddbmm(left, left, right, alpha=2, beta=-3)
            # Compare the BF16 identity on the host so the reduction is independent.
            delta = (y.cpu().float() - expected).abs()
            peak = delta.max().item()
            results.append(dict(
                case=case, repeat=repeat, same_object=left is right,
                same_pointer=left.data_ptr() == right.data_ptr(),
                same_storage=left.untyped_storage().data_ptr() == right.untyped_storage().data_ptr(),
                same_stride=left.stride() == right.stride(),
                different=delta.count_nonzero().item(), finite=math.isfinite(peak),
                max_abs=peak if math.isfinite(peak) else None,
            ))
    return dict(device=str(x.device), torch=torch.__version__, dtype=str(x.dtype),
                shape=list(x.shape), results=results,
                passed=all(r['different'] == 0 for r in results))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--device', required=True, help='cpu, cuda or cuda:N')
    parser.add_argument('--batch', type=int, default=2)
    parser.add_argument('--size', type=int, default=128)
    parser.add_argument('--repeats', type=int, default=1)
    args = parser.parse_args()
    if min(args.size, args.batch, args.repeats) <= 0:
        parser.error('size, batch and repeats must be positive')
    result = run(args.device, args.batch, args.size, args.repeats)
    print(json.dumps(result, indent=2, allow_nan=False))
    return 0 if result['passed'] else 1


if __name__ == '__main__':
    raise SystemExit(main())
