"""Compare ordered boundary traces. No imports from training code, no network."""

import argparse
import hashlib
import json
import math
import re
from pathlib import Path

import torch
from check_tensor import inspect_pair

STAGES = {
    "data": "check_sample_order_masks",
    "weight": "verify_checkpoint_mapping",
    "forward": "replay_forward",
    "loss": "check_loss_mask_and_reduction",
    "backward": "replay_backward",
    "accumulation": "check_microbatch_scaling",
    "communication": "check_collective_layout",
    "optimizer": "check_state_and_update",
    "checkpoint": "verify_state_roundtrip",
    "rollout": "align_tokens_and_logprobs",
    "reward": "check_reward_and_mask",
}
FIELDS = (
    "rank",
    "step",
    "microbatch",
    "parallel",
    "stage",
    "name",
    "direction",
    "call",
    "slot",
)
ROLES = {"input", "output", "state"}


def require(test, msg):
    if not test:
        raise ValueError(msg)


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def read_trace(file, order=None, side=None):
    obj = json.loads(file.read_text(encoding="utf-8-sig"))
    if order is not None:
        from probe_events import bind

        events = bind(file, obj, order, side)
    else:
        events = obj["events"]
    require(events and isinstance(events, list), "Empty trace")
    seen = set()
    for e in events:
        require(e["stage"] in STAGES and e["role"] in ROLES, "Unknown stage or role")
        require(
            all(
                type(e[k]) is int and e[k] >= 0
                for k in ("step", "rank", "microbatch", "call")
            ),
            "Invalid coordinate",
        )
        require(
            all(
                isinstance(e[k], str) and e[k]
                for k in ("name", "direction", "slot", "parallel")
            ),
            "Missing logical identity",
        )
        identity = tuple(e[k] for k in FIELDS) + (e["role"],)
        require(
            identity not in seen,
            "Duplicate identity; separate recompute and invocations",
        )
        seen.add(identity)
    return events


class Store:
    def __init__(self, manifest):
        self.manifest = manifest
        self.hashes = {str(manifest): sha(manifest)}
        self.last_file = None

    def get(self, e):
        require(isinstance(e["file"], str) and e["file"], "Missing tensor file")
        if self.last_file != e["file"]:
            path = (self.manifest.parent / e["file"]).resolve()
            require(
                path.suffix == ".pt" and self.manifest.parent.resolve() in path.parents,
                "Use .pt under the manifest directory",
            )
            self.hashes[str(path)] = sha(path)
            self.value = torch.load(path, map_location="cpu", weights_only=True)
            self.last_file = e["file"]
        value = self.value[e["key"]] if "key" in e else self.value
        require(isinstance(value, torch.Tensor), "Expected dense tensor")
        return value


def limits(policy, stage):
    cfg = {**policy["default"], **policy.get("stages", {}).get(stage, {})}
    require(
        {"atol", "rtol"}
        <= cfg.keys()
        <= {"atol", "rtol", "max_fraction", "max_relative_l2", "min_cosine", "bitwise"},
        "Invalid metric policy",
    )
    for k, v in cfg.items():
        if k == "bitwise":
            require(type(v) is bool, "bitwise must be boolean")
        else:
            require(
                type(v) in (int, float) and math.isfinite(v) and v >= 0,
                "Invalid tolerance",
            )
            if k in ("min_cosine", "max_fraction"):
                require(v <= 1, "Expected fraction in [0,1]")
    return cfg


def measure(a, b, cfg, exact):
    if a.shape != b.shape or a.dtype != b.dtype:
        return {
            "status": "signature_mismatch",
            "signatures": [[list(t.shape), str(t.dtype)] for t in (a, b)],
            "exceeded": True,
        }
    r = inspect_pair(a, b, limit=0)
    r.pop("largest", None)
    if r["status"] != "observed":
        return dict(r, exceeded=True)
    if exact or cfg.get("bitwise") or not a.is_floating_point():
        r["exceeded"] = not r["bitwise_equal"]
    else:
        x, y = a.double(), b.double()
        frac = float(
            ((x - y).abs() > cfg["atol"] + cfg["rtol"] * y.abs()).double().mean()
        )
        norm = float(y.norm())
        rel = r["l2"] / norm if norm else None
        r.update(relative_l2=rel, over_fraction=frac, zero_reference=norm == 0)
        r["exceeded"] = bool(
            frac > cfg.get("max_fraction", 0)
            or (rel is not None and rel > cfg.get("max_relative_l2", math.inf))
            or (
                r["cosine"] is not None
                and r["cosine"] < cfg.get("min_cosine", -math.inf)
            )
        )
    return r


def next_step(event, kind):
    if event is None:
        return {"action": "extend_coverage_or_window", "submit": False}
    stage = event["stage"]
    action = STAGES[stage]
    if kind == "signature_mismatch":
        action = "align_layout_dtype"
    elif kind == "nonfinite":
        action = "trace_first_nonfinite"
    elif event["role"] == "input" and stage in ("forward", "backward", "loss"):
        action = "trace_upstream_input"
    out = {"action": action, "submit": False, "boundary": {k: event[k] for k in FIELDS}}
    call = event.get("probe_call")
    if action == "trace_upstream_input":
        if not event.get("producer_call"):
            out["required_evidence"] = [
                "verified_producer",
                "upstream_output",
                "same_input_replay",
            ]
            return out
        call = event["producer_call"]
        seq = event["producer_index"]
        require(type(seq) is int and seq >= 0, "Invalid producer call index")
        event = dict(event, call=seq)
        out["capture_call"] = seq
    if (
        kind != "signature_mismatch"
        and stage in ("forward", "backward", "loss")
        and event["direction"] in ("forward", "backward")
        and isinstance(call, str)
        and re.fullmatch(r"Module\.[\w.]+\.(forward|backward)\.\d+", call)
        and call.endswith(f".{event['direction']}.{event['call']}")
        and ".." not in call
    ):
        task, level = (
            ("statistics", "mix") if action == "replay_forward" else ("tensor", "L0")
        )
        out["probe"] = {
            "task": task,
            "level": level,
            "rank": [event["rank"]],
            "step": [event["step"]],
            "async_dump": False,
            "extra_info": True,
            task: {"list": [call], "scope": [], "data_mode": [event["direction"]]},
        }
    elif (
        kind != "signature_mismatch"
        and stage in ("forward", "backward", "loss")
        and event["direction"] in ("forward", "backward")
        and isinstance(call, str)
        and re.fullmatch(
            r"(?:Torch|Tensor|Functional)\.\w+\.\d+\.(?:forward|backward)", call
        )
        and call.endswith(f".{event['call']}.{event['direction']}")
    ):
        out["probe"] = {
            "task": "tensor",
            "level": "L1",
            "rank": [event["rank"]],
            "step": [event["step"]],
            "async_dump": False,
            "extra_info": True,
            "tensor": {"list": [call], "scope": [], "data_mode": [event["direction"]]},
        }
    else:
        out["required_evidence"] = {
            "data": ["sample_ids", "tokens", "labels", "masks", "position_ids"],
            "weight": ["load_mapping", "shard_hashes", "loaded_parameters"],
            "optimizer": [
                "grad",
                "lr",
                "moments_before",
                "params_before",
                "params_after",
            ],
            "communication": [
                "rank_map",
                "before_collective",
                "after_collective",
                "permutation",
            ],
            "accumulation": ["microbatch_grads", "normalization", "step_grad"],
            "rollout": ["tokens", "sampling_state", "logprobs"],
            "reward": ["reward_inputs", "reward_mask", "reward_outputs"],
            "checkpoint": ["saved_state", "loaded_state", "rng"],
        }.get(stage, ["matched_input", "weights", "state", "output"])
    return out


def diagnose(target, golden, policy, controls=(), order=None):
    require(set(policy) <= {"default", "stages"}, "Unknown policy field")
    require(not (set(policy.get("stages", {})) - STAGES.keys()), "Unknown policy stage")
    paths = [target, golden, *controls]
    require(
        len(paths) in (2, 4) and len({p.resolve() for p in paths}) == len(paths),
        "Use distinct traces",
    )
    traces = [
        read_trace(p, order, ("target", "golden")[i % 2]) for i, p in enumerate(paths)
    ]
    require(len({len(t) for t in traces}) == 1, "Trace coverage differs")
    stores = [Store(p) for p in paths]
    events = []
    inputs = {}
    unstable = []
    for idx, group in enumerate(zip(*traces)):
        e = group[0]
        identity = {k: e[k] for k in (*FIELDS, "role")}
        require(
            all(all(other[k] == v for k, v in identity.items()) for other in group),
            "Unmatched coordinate/order at record " + str(idx),
        )
        tensors = [store.get(row) for store, row in zip(stores, group)]
        cfg = limits(policy, e["stage"])
        exact = e["stage"] in ("data", "weight")
        r = measure(*tensors[:2], cfg, exact)
        row = dict(identity, index=idx, metrics=r)
        if controls:
            repeat = [measure(tensors[i], tensors[i + 2], cfg, exact) for i in range(2)]
            row["repeat"] = repeat
            if any(v["exceeded"] and not v.get("bitwise_equal", False) for v in repeat):
                unstable.append(idx)
        point = tuple(e[k] for k in FIELDS[:-1])
        if e["role"] in ("input", "state"):
            inputs.setdefault(point, []).append(r)
        elif inputs.get(point):
            prior = inputs[point]
            row["observed_inputs_bitwise"] = all(
                q.get("bitwise_equal", False) for q in prior
            )
            if r.get("relative_l2") is not None and all(
                q.get("relative_l2") is not None for q in prior
            ):
                row["relative_l2_gain"] = r["relative_l2"] - max(
                    q["relative_l2"] for q in prior
                )
        events.append(row)
    first = next(
        (x for x in events if not x["metrics"].get("bitwise_equal", False)), None
    )
    over = next((x for x in events if x["metrics"]["exceeded"]), None)
    nonfinite = next((x for x in events if x["metrics"]["status"] == "nonfinite"), None)
    gains = [x for x in events if x.get("relative_l2_gain", 0) > 0]
    gain = max(gains, key=lambda x: x["relative_l2_gain"], default=None)

    def index(row):
        return row["index"] if row else None

    focus = nonfinite or over
    next_plan = next_step(
        traces[0][index(focus)] if focus else None,
        focus["metrics"]["status"] if focus else None,
    )
    if "probe" in next_plan:
        idx = index(focus)
        other = next_step(traces[1][idx], focus["metrics"]["status"])
        if (
            "probe" not in other
            or next_plan.get("capture_call") != other.get("capture_call")
            or other["probe"]["level"] != next_plan["probe"]["level"]
        ):
            next_plan = {"action": "align_capture_names", "submit": False}
        else:
            next_plan["golden_probe"] = other["probe"]
    if unstable and not nonfinite:
        next_plan = {"action": "stabilize_repeats", "submit": False}
    return {
        "status": "nonfinite"
        if nonfinite
        else "unstable"
        if unstable
        else "review_boundary"
        if over
        else "within_observed_limits",
        "policy": policy,
        "order": order,
        "sources": [s.hashes for s in stores],
        "first_difference": index(first),
        "first_exceeded": index(over),
        "first_nonfinite": index(nonfinite),
        "largest_amplification": index(gain),
        "unstable": unstable,
        "repeat_checked": bool(controls),
        "next": next_plan,
        "events": events,
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("target", type=Path)
    p.add_argument("golden", type=Path)
    p.add_argument("--repeats", nargs=2, type=Path, metavar=("TARGET2", "GOLDEN2"))
    p.add_argument("--policy", type=Path, required=True)
    p.add_argument(
        "--order", type=Path, help="Explicit calls for stepN/rankM/dump.json inputs"
    )
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    result = diagnose(
        a.target,
        a.golden,
        json.loads(a.policy.read_text(encoding="utf-8-sig")),
        a.repeats or (),
        json.loads(a.order.read_text(encoding="utf-8-sig")) if a.order else None,
    )
    a.out.mkdir(parents=True)
    (a.out / "diagnosis.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False),
        encoding="utf-8",
    )
    probe = result["next"].get("probe")
    if probe:
        for name in ("target", "golden"):
            template = probe if name == "target" else result["next"]["golden_probe"]
            (a.out / (name + ".json")).write_text(
                json.dumps(
                    dict(template, dump_path="/tmp/triage_preview/" + name), indent=2
                ),
                encoding="utf-8",
            )
    print(
        json.dumps(
            {
                k: v
                for k, v in result.items()
                if k not in ("events", "sources", "policy")
            },
            indent=2,
        )
    )
    return 2 if result["unstable"] or result["first_nonfinite"] is not None else 0


if __name__ == "__main__":
    raise SystemExit(main())
