"""Bind explicitly ordered Probe tensor calls to the files named in their local dump index."""

import re


def names(obj):
    if isinstance(obj, dict):
        for k, v in obj.items():
            if k == "data_name" and isinstance(v, str):
                yield v
            else:
                yield from names(v)
    elif isinstance(obj, list):
        for v in obj:
            yield from names(v)


def bind(index, doc, order, side):
    if doc.get("task") != "tensor" or not doc.get("data"):
        raise ValueError("Need a completed tensor dump index")
    rank = re.fullmatch(r"rank(\d+)", index.parent.name)
    step = re.fullmatch(r"step(\d+)", index.parent.parent.name)
    if not (rank and step):
        raise ValueError("Keep stepN/rankM/dump.json layout")
    events = []
    for item in order["calls"]:
        key = item.get(side, item["name"])
        m = re.fullmatch(r"Module\.[\w.]+\.(forward|backward)\.(\d+)", key)
        if m:
            direction, seq = m.groups()
        else:
            m = re.fullmatch(
                r"(?:Functional|Tensor|Torch)\.\w+\.(\d+)\.(forward|backward)", key
            )
            if not m:
                raise ValueError("Unsupported call format")
            seq, direction = m.groups()
        files = list(names(doc["data"][key]))
        for slot in item["slots"]:
            fname = key + "." + slot + ".pt"
            if files.count(fname) != 1 or not re.fullmatch(r"[\w.]+", slot):
                raise ValueError("Missing or ambiguous tensor slot: " + fname)
            if slot.startswith(("kwargs.", "input.")):
                role = "input"
            elif slot.startswith("output."):
                role = "output"
            elif slot.startswith("parameters."):
                role = "state"
            else:
                raise ValueError("Unclassified tensor slot")
            events.append(
                {
                    "name": item["name"],
                    "stage": "weight"
                    if role == "state"
                    else item.get("stage", direction),
                    "role": role,
                    "direction": direction,
                    "slot": slot,
                    "step": int(step[1]),
                    "rank": int(rank[1]),
                    "microbatch": item["microbatch"],
                    "parallel": order["parallel"],
                    "call": int(seq),
                    "probe_call": key,
                    "file": "dump_tensor_data/" + fname,
                }
            )
            if role == "input" and item.get("producer"):
                events[-1].update(
                    producer_call=item["producer"][side],
                    producer_index=item["producer"]["call"],
                )
    return events
