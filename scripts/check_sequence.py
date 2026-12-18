"""Order-sensitive discrete sequence comparison, target first. CPU, trusted tensor files."""
import argparse
import json
from collections import Counter
from pathlib import Path

import torch


def shifts(target, golden):
    """All right rotations, in linear time. Preserve repeated-token ambiguity."""
    n = len(target)
    prefix = [0] * n
    j = 0
    for i in range(1, n):
        while j and target[i] != target[j]:
            j = prefix[j - 1]
        j += int(target[i] == target[j])
        prefix[i] = j
    j = 0
    found = set()
    for i, value in enumerate(golden + golden[:-1]):
        while j and value != target[j]:
            j = prefix[j - 1]
        j += int(value == target[j])
        if j == n:
            found.add((n - i - 1) % n)
            j = prefix[j - 1]
    return found


def inspect(target, golden, axis=-1, masks=None, ignore=None):
    if not all(isinstance(t, torch.Tensor) and t.layout == torch.strided
               and t.dtype in (torch.bool, torch.uint8, torch.int8, torch.int16,
                               torch.int32, torch.int64) for t in (target, golden)):
        raise ValueError("expected discrete dense tensors")
    if target.shape != golden.shape or target.dtype != golden.dtype or not target.numel():
        raise ValueError("check shape, dtype and nonempty sequences")
    if not -target.ndim <= axis < target.ndim:
        raise ValueError("invalid sequence axis")
    axis %= target.ndim
    n = target.size(axis)
    changed = target != golden
    count = int(changed.sum())
    result = dict(shape=list(target.shape), axis=axis, elements=target.numel(),
                  changed=count, first=None, status="equal" if not count else "different")
    if count:
        pos = changed.flatten().to(torch.uint8).argmax().item()
        coords = []
        for size in reversed(target.shape):
            coords.append(pos % size)
            pos //= size
        idx = tuple(reversed(coords))
        result["first"] = dict(index=idx, target=int(target[idx]), golden=int(golden[idx]))
    valid = [torch.ones_like(t, dtype=torch.bool) if ignore is None else t != ignore
             for t in (target, golden)]
    if masks is not None:
        if len(masks) != 2 or not all(isinstance(m, torch.Tensor) and m.shape == target.shape
                                     and ((m == 0) | (m == 1)).all() for m in masks):
            raise ValueError("supply paired binary loss masks with the same layout")
        result["mask_changes"] = int((masks[0] != masks[1]).sum())
        valid = [v & m.bool() for v, m in zip(valid, masks)]
    result["validity_changes"] = int((valid[0] != valid[1]).sum())
    result["jointly_valid"] = int((valid[0] & valid[1]).sum())
    result["changed_jointly_valid"] = int((changed & valid[0] & valid[1]).sum())
    if result["validity_changes"] or result.get("mask_changes"):
        result["status"] = "mask_or_validity_changed"
    if not count:
        return result
    rows = [t.movedim(axis, -1).reshape(-1, n) for t in (target, golden)]
    common = None
    same_bag = True
    for a, b in zip(*rows):
        x, y = a.tolist(), b.tolist()
        if Counter(x) != Counter(y):
            same_bag = False
            common = set()
            break
        if common is not None and not common:
            continue
        now = shifts(x, y)
        common = now if common is None else common & now
    common = common or set()
    candidates = sorted(common)
    result.update(per_row_multiset_equal=same_bag, candidate_count=len(common),
                  candidate_sample=candidates[:8])
    if len(common) == 1:
        shift = candidates[0]
        if torch.equal(target, golden.roll(shift, dims=axis)):
            result["exact_right_shift_mod_length"] = shift
    return result


def load(path):
    return torch.load(path, map_location="cpu", weights_only=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("target", type=Path)
    p.add_argument("golden", type=Path)
    p.add_argument("--axis", type=int, default=-1)
    p.add_argument("--masks", nargs=2, type=Path, metavar=("TARGET", "GOLDEN"))
    p.add_argument("--ignore-index", type=int)
    args = p.parse_args()
    try:
        masks = [load(x) for x in args.masks] if args.masks else None
        report = inspect(load(args.target), load(args.golden), args.axis, masks, args.ignore_index)
    except (ValueError, OSError, RuntimeError) as exc:
        p.error(str(exc))
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
