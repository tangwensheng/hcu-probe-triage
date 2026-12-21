"""Fit a two-input merge using alternate positions and verify full native-dtype output."""
import argparse
from fractions import Fraction
import json
from pathlib import Path

import torch


def fit(x, y, out):
    for v in (x,y,out):
        if not (isinstance(v,torch.Tensor) and v.layout == torch.strided and v.is_floating_point()
                and v.shape == x.shape and v.dtype == x.dtype and torch.isfinite(v).all()):
            raise ValueError("expected same-layout finite dense floating tensors")
    if x.numel() < 4:
        raise ValueError("insufficient samples")
    x,y,out = [t.detach().cpu().contiguous().flatten() for t in (x,y,out)]
    matrix = torch.stack((x[::2],y[::2]),dim=1).double()
    sv = torch.linalg.svdvals(matrix)
    if sv[1] <= sv[0]*1e-8:
        return {"status":"ill_conditioned"}
    est = torch.linalg.lstsq(matrix,out[::2].double()).solution.tolist()
    result = dict(estimate=est,status="unconfirmed",elements=x.numel())
    for d in [4,16,256,4096]:
        a,b = [float(Fraction(e).limit_denominator(d)) for e in est]
        pred = a*x + b*y
        if torch.equal(pred.view(torch.uint8),out.view(torch.uint8)):
            result.update(status="exact_reconstruction",coefficients=[a,b],
                          held_out=int(x.numel()//2))
            break
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("files", type=Path, nargs=3, metavar="PT", help="left right merged")
    args = p.parse_args()
    print(json.dumps(fit(*(torch.load(path,map_location="cpu",weights_only=True)
                            for path in args.files)),allow_nan=False))
