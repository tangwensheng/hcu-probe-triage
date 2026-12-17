"""Label-withheld CPU fault campaign. Run from the project, no remote jobs or model downloads."""

import argparse
import hashlib
import json
import random
import secrets
import subprocess
import sys
import tempfile
from pathlib import Path

import torch
from torch import nn

ENTRY = (
    Path(__file__).resolve().parents[1]
    / "scripts/diagnose.py"
)
TYPES = (
    "clean",
    "subthreshold",
    "data",
    "weight",
    "forward",
    "permutation",
    "overflow",
    "loss",
    "backward",
    "accumulation",
    "communication",
    "optimizer",
    "checkpoint",
    "late",
    "unstable",
)
MODELS = ("mlp", "conv", "attention")


class Attention(nn.Module):
    def __init__(self):
        super().__init__()
        self.qkv = nn.Linear(8, 24)

    def forward(self, x):
        return torch.nn.functional.scaled_dot_product_attention(
            *self.qkv(x).chunk(3, -1)
        )


def build(family):
    if family == "mlp":
        return nn.Sequential(nn.Linear(8, 12), nn.SiLU(), nn.Linear(12, 8)), (4, 8)
    if family == "conv":
        return nn.Sequential(
            nn.Conv2d(2, 4, 3, padding=1), nn.GELU(), nn.Conv2d(4, 2, 1)
        ), (4, 2, 5, 5)
    return nn.Sequential(nn.Linear(8, 8), Attention(), nn.LayerNorm(8)), (4, 5, 8)


def generate(folder, model, seed, fault):
    torch.manual_seed(seed)
    rng = random.Random(seed)
    net, shape = build(model)
    chosen = rng.randrange(len(net))
    names = ["unit" + str(rng.randrange(10000000)) for _ in net]
    opt = torch.optim.AdamW(net.parameters(), lr=0.001, foreach=False)
    param = next(net[chosen].parameters(), None)
    if param is None:
        param = next(net.parameters())
    events = []
    tensors = {}
    truth = []
    step = 0
    mb = 0

    def emit(stage, name, tensor, role="output", kind=None, slot="0"):
        changed = tensor
        if kind and fault == kind and not truth:
            if fault in ("data", "permutation", "communication"):
                changed = tensor.roll(1, 0)
            elif fault == "overflow":
                changed = tensor.clone()
                changed.flatten()[0] = float("inf")
            else:
                changed = tensor + (1e-7 if fault == "subthreshold" else 0.125)
            truth.append(
                {
                    "index": len(events),
                    "stage": stage,
                    "name": name,
                    "step": step,
                    "microbatch": mb,
                    "kind": kind,
                    "max_delta": float((changed - tensor).detach().abs().max())
                    if fault != "overflow"
                    else "inf",
                }
            )
        key = str(len(events))
        tensors[key] = changed.detach().clone()
        event = {
            "step": step,
            "microbatch": mb,
            "rank": 0,
            "parallel": "tp0.dp0",
            "direction": stage,
            "stage": stage,
            "slot": slot,
            "call": 0,
            "name": name,
            "role": role,
            "file": "values.pt",
            "key": key,
        }
        if stage in ("forward", "backward"):
            event["probe_call"] = f"Module.0.{name}.Block.{stage}.0"
        events.append(event)
        return changed

    with torch.no_grad():
        param.copy_(emit("weight", "initial", param, kind="weight"))
    for step in range(2):
        opt.zero_grad()
        for mb in range(2):
            x = emit("data", "batch", torch.randn(shape), kind="data").requires_grad_()

            def record(i):
                def backward(g):
                    return emit(
                        "backward",
                        names[i],
                        g,
                        kind="backward" if i == chosen else None,
                    )

                return backward

            for i, layer in enumerate(net):
                x = emit("forward", names[i], x, "input")
                x.register_hook(record(i))
                x = layer(x)
                kind = None
                if i == chosen and mb == 1:
                    if step == 0 and fault in (
                        "forward",
                        "permutation",
                        "overflow",
                        "subthreshold",
                        "unstable",
                    ):
                        kind = fault
                    if step == 1:
                        kind = "late"
                x = emit("forward", names[i], x, kind=kind)
            loss = emit("loss", "mse", x.square().mean() / 2, kind="loss")
            loss.backward()
            with torch.no_grad():
                param.grad.copy_(
                    emit(
                        "accumulation",
                        "grad",
                        param.grad,
                        kind="accumulation" if mb else None,
                    )
                )
        with torch.no_grad():
            # Model the pre/post layout boundary only. No distributed collective.
            param.grad.copy_(
                emit("communication", "layout", param.grad, kind="communication")
            )
            emit("optimizer", "adam", param, "input")
            opt.step()
            param.copy_(emit("optimizer", "adam", param, kind="optimizer"))
            restored = emit("checkpoint", "state", param.clone(), kind="checkpoint")
            param.copy_(restored)
    folder.mkdir()
    torch.save(tensors, folder / "values.pt")
    (folder / "trace.json").write_text(json.dumps({"events": events}))
    return truth


def predict(root):
    sys.path.insert(0, str(ENTRY.parent))
    from diagnose import diagnose

    policy = {"default": {"atol": 1e-5, "rtol": 1e-5}}
    answers = {}
    for case in sorted(root.iterdir()):
        files = [
            case / n / "trace.json" for n in ("target", "golden", "target2", "golden2")
        ]
        r = diagnose(*files[:2], policy, files[2:])
        idx = r["first_exceeded"]
        row = r["events"][idx] if idx is not None else {}
        answers[case.name] = {
            "index": idx,
            "first_difference": r["first_difference"],
            "stage": row.get("stage"),
            "name": row.get("name"),
            "step": row.get("step"),
            "microbatch": row.get("microbatch"),
            "action": r["next"]["action"],
            "status": r["status"],
            "first_nonfinite": r["first_nonfinite"],
            "largest_amplification": r["largest_amplification"],
        }
    print(json.dumps(answers, allow_nan=False))


def campaign(out, seed):
    rng = random.Random(seed)
    labels = {}
    out.mkdir(parents=True)
    cases = [(m, f) for m in MODELS for f in TYPES]
    rng.shuffle(cases)
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        for model, fault in cases:
            case = root / f"{rng.getrandbits(96):024x}"
            case.mkdir()
            n = rng.randrange(10**6)
            truth = generate(case / "target", model, n, fault)
            generate(case / "golden", model, n, "clean")
            generate(
                case / "target2", model, n, "clean" if fault == "unstable" else fault
            )
            generate(case / "golden2", model, n, "clean")
            if len(truth) != int(fault != "clean"):
                raise ValueError(f"Injection miss: {model}, {fault}")
            oracle = None
            if fault == "subthreshold":
                a, b = [
                    torch.load(
                        case / s / "values.pt", map_location="cpu", weights_only=True
                    )
                    for s in ("target", "golden")
                ]
                oracle = next(
                    (
                        int(k)
                        for k in a
                        if not torch.allclose(a[k], b[k], rtol=1e-5, atol=1e-5)
                    ),
                    None,
                )
            labels[case.name] = {
                "model": model,
                "fault": fault,
                "seed": n,
                "injection": truth,
                "small_first_exceeded": oracle,
            }
        result = subprocess.run(
            [
                sys.executable,
                "-B",
                str(Path(__file__).resolve()),
                "--predict",
                str(root),
            ],
            stdout=subprocess.PIPE,
            check=True,
            cwd=root,
            timeout=300,
        )
    (out / "predictions.json").write_bytes(result.stdout)
    answers = json.loads(result.stdout)
    (out / "labels.json").write_text(json.dumps(labels, indent=2))
    failures = []
    for key, item in labels.items():
        pred = answers[key]
        if item["fault"] == "unstable":
            ok = pred["status"] == "unstable" and pred["action"] == "stabilize_repeats"
        elif item["fault"] == "subthreshold":
            ok = (
                pred["first_difference"] == item["injection"][0]["index"]
                and pred["index"] == item["small_first_exceeded"]
            )
        elif item["fault"] == "clean":
            ok = pred["index"] is None and pred["status"] == "within_observed_limits"
        else:
            ok = pred["status"] == (
                "nonfinite" if item["fault"] == "overflow" else "review_boundary"
            ) and all(
                pred[k] == item["injection"][0][k]
                for k in ("index", "stage", "name", "step", "microbatch")
            )
            if item["fault"] == "overflow":
                ok = ok and pred["first_nonfinite"] == pred["index"]
        if not ok:
            failures.append(key)
    report = {
        "seed": seed,
        "models": MODELS,
        "conditions": TYPES,
        "passed": len(cases) - len(failures),
        "count": len(cases),
        "failures": failures,
        "prediction_sha256": hashlib.sha256(result.stdout).hexdigest(),
        "engine_sha256": hashlib.sha256(ENTRY.read_bytes()).hexdigest(),
        "torch": torch.__version__,
    }
    (out / "score.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report))
    return int(bool(failures))


if __name__ == "__main__":
    torch.set_num_threads(1)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int)
    command = parser.add_mutually_exclusive_group(required=True)
    command.add_argument("--out", type=Path)
    command.add_argument("--predict", type=Path)
    args = parser.parse_args()
    if args.predict:
        predict(args.predict)
    else:
        raise SystemExit(
            campaign(
                args.out, args.seed if args.seed is not None else secrets.randbits(48)
            )
        )
