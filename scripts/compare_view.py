"""Offline module view for one hcuprobe compare CSV. Python 3.9+, no dependencies."""

import argparse
import csv
import math
import re
import hashlib
import json
from pathlib import Path

from screen_compare import nonfinite_stats

CALL = re.compile(r"^(Module\..+?)\.(forward|backward)\.(\d+)\.(input|output|parameters)\.(.+)$")
CORE = re.compile(
    r"Embedding$|Attention$|Layer$|MLP$|Router$|GroupedLinear$|Stack$|Model$|\.output_layer\.",
    re.I,
)
EMPTY = {"", "N/A", "None", "-"}


def number(s):
    try:
        n = float(s)
        return n if math.isfinite(n) else None
    except (TypeError, ValueError):
        return None


def read(path, threshold):
    groups = {}
    csv.field_size_limit(32 * 1024 * 1024)
    total = 0
    with path.open(encoding="utf-8-sig", newline="") as f:
        rows = csv.DictReader(f)
        required = {
            side + " " + field
            for side in ("NPU", "Bench")
            for field in ("Name", "Tensor Shape", "Dtype", "l2norm")
        }
        missing = required.difference(rows.fieldnames or [])
        if missing:
            raise ValueError("缺少字段 " + str(sorted(missing)))
        for total, r in enumerate(rows, 1):
            if any(r[k] is None for k in rows.fieldnames):
                raise ValueError(f"记录 {total + 1} 不完整")
            names = [r[s + " Name"] for s in ("NPU", "Bench")]
            match = CALL.fullmatch(names[0]) or CALL.fullmatch(names[1])
            if not match:
                continue
            base, direction, index, io, port = match.groups()
            if io == "parameters" and direction != "forward":
                continue
            shapes = [r[s + " Tensor Shape"] for s in ("NPU", "Bench")]
            if all(x in EMPTY or x == "[]" for x in shapes):
                continue
            dtypes = [r[s + " Dtype"] for s in ("NPU", "Bench")]
            norms = [r[s + " l2norm"] for s in ("NPU", "Bench")]
            a, b = map(number, norms)
            cos, dist = r.get("Cosine", ""), r.get("EucDist", "")
            status, delta = "", None
            if names[0] != names[1]:
                status = "缺侧或异名"
            elif any(x in EMPTY for x in shapes + dtypes):
                status = "信息缺失"
            elif shapes[0] != shapes[1]:
                status = "形状不同"
            elif dtypes[0] != dtypes[1]:
                status = "类型不同"
            elif nonfinite_stats(r):
                status = "非有限"
            elif a is None or b is None:
                status = "无范数"
            elif r.get("Result", "").lower() == "error":
                status = "官方 error"
            elif a < 0 or b < 0:
                status = "范数非法"
            elif b == 0:
                status = "基准为零"
            else:
                delta = abs(a - b) / b
                if not math.isfinite(delta * 100):
                    status, delta = "非有限", None
                elif delta > threshold:
                    status = "范数差大"
            key = (base, direction, index)
            groups.setdefault(key, []).append(
                dict(
                    row=total + 1,
                    io=io,
                    port=port,
                    names=names,
                    shapes=shapes,
                    dtypes=dtypes,
                    norms=norms,
                    extrema=[[r.get(s + " min"), r.get(s + " max")] for s in ("NPU", "Bench")],
                    delta=delta,
                    status=status,
                    cos=cos,
                    dist=dist,
                    maximum=r.get("MaxAbsErr", ""),
                    result=r.get("Result", ""),
                )
            )
    return total, groups


def dependencies(path, sha, calls):
    """Only trusted, explicitly confirmed boundaries can postpone descendants."""
    if not path:
        return {}, set(), {}
    from graphlib import TopologicalSorter

    doc = json.loads(Path(path).read_text(encoding="utf-8-sig"))
    if (
        not isinstance(doc, dict)
        or doc.get("sha256") != sha
        or not isinstance(doc.get("evidence"), str)
        or not doc["evidence"].strip()
        or not isinstance(doc.get("confirmed"), list)
        or not isinstance(doc.get("edges"), list)
        or not all(isinstance(k, str) for k in doc["confirmed"])
        or not all(
            isinstance(edge, list)
            and len(edge) == 2
            and all(isinstance(k, str) for k in edge)
            for edge in doc["edges"]
        )
    ):
        raise ValueError("依赖证据缺失或 CSV 哈希不匹配")
    parents = {}
    for a, b in doc["edges"]:
        if a not in calls or b not in calls:
            raise ValueError("依赖边调用不在表中")
        parents.setdefault(b, set()).add(a)
    confirmed = set(doc["confirmed"])
    if not confirmed <= set(calls):
        raise ValueError("已核实的调用不在表中")
    deferred = {}
    for name in TopologicalSorter(parents).static_order():
        reasons = set()
        for p in parents.get(name, ()):
            reasons.update(deferred.get(p, []))
            if p in confirmed:
                reasons.add(p)
        if reasons:
            deferred[name] = sorted(reasons)
    return deferred, confirmed, doc


def port_metric(item, tensor, duplicate, threshold):
    norm = number(item["norms"][1])
    dist = number(item["dist"])
    if duplicate:
        item.update(status="重复端口", delta=None)
    x = item["delta"]
    if tensor:
        if any(
            str(item[k]).lower() in {"nan", "inf", "-inf", "+inf"}
            for k in ("dist", "maximum")
        ):
            item["status"] = "非有限"
            return None
        if not item["status"] or item["status"] == "范数差大":
            if dist is None or dist < 0:
                item["status"] = "无距离"
                return None
            x = dist / norm if norm and norm > 0 else None
            item["status"] = "相对 L2 超限" if x is not None and x > threshold else ""
    if norm is not None and norm <= 0:
        item["status"] = item["status"] or "基准为零"
        return None
    if (
        "float" not in item["dtypes"][0].lower()
        or x is None
        or not math.isfinite(x * 100)
    ):
        return None
    return x * 100


def primary(items, io):
    slots = [
        i
        for i in items
        if i["io"] == io and not i["port"].startswith("packed_seq_params.")
    ]
    for key in ("0", "hidden_states"):
        found = [i for i in slots if i["port"] == key]
        if found:
            return found[0] if len(found) == 1 else None
    floats = [i for i in slots if "float" in i["dtypes"][0].lower()]
    return floats[0] if len(floats) == 1 else None


def analyze(path, threshold=1, deps=None):
    from collections import Counter

    with path.open(encoding="utf-8-sig", newline="") as f:
        header = next(csv.reader(f), [])
    tensor = "EucDist" in header or "Cosine" in header
    total, groups = read(path, threshold / 100)
    sha = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1048576), b""):
            sha.update(block)
    calls = {".".join(k) for k in groups}
    deferred, confirmed, evidence = dependencies(deps, sha.hexdigest(), calls)
    modules = []
    for (base, direction, index), items in groups.items():
        call = f"{base}.{direction}.{index}"
        m = re.search(r"\.(?:layers?|blocks?|h)\.(\d+)\.", base)
        layer = int(m[1]) if m else None
        family = call[: m.start(1)] + "*" + call[m.end(1) :] if m else None
        short = base[m.end() :] if m else re.sub(r"^Module\.\d+\.(module\.)*", "", base)
        counts = Counter((i["io"], i["port"]) for i in items)
        for i in items:
            i["error"] = port_metric(
                i, tensor, counts[i["io"], i["port"]] > 1, threshold / 100
            )
        main = [primary(items, k) for k in ("input", "output")]
        a, b = [i["error"] if i else None for i in main]
        gain = None if a is None or b is None else b - a
        nonfinite = any(i["status"] == "非有限" for i in items)
        suspect = any(i["io"] == "parameters" and i["status"] == "非有限" for i in items)
        if call in deferred:
            action = "暂缓下游"
        elif call in confirmed:
            action = "深入已核实边界"
        elif suspect:
            action = "核对参数写入"
        elif nonfinite:
            action = "先查非有限"
        elif a is not None and a > threshold:
            action = "追上游输入"
        elif gain is None:
            action = "补齐证据"
        elif b > threshold:
            action = "核验输出" if tensor else "补采 Tensor"
        else:
            action = "主端口未超限"
        modules.append(
            dict(
                call=call,
                layer=layer,
                family=family,
                short=short,
                direction=direction,
                index=index,
                core=bool(CORE.search(base)),
                items=items,
                before=a,
                after=b,
                gain=gain,
                action=action,
                ports=[i["row"] if i else None for i in main],
                deferred_by=deferred.get(call, []),
            )
        )
    order = ["深入已核实边界", "核对参数写入", "先查非有限", "核验输出", "补采 Tensor", "追上游输入"]
    candidates = sorted(
        (m for m in modules if m["action"] in order),
        key=lambda m: (order.index(m["action"]), -(m["gain"] or 0)),
    )
    return dict(
        file=path.name,
        sha256=sha.hexdigest(),
        rows=total,
        tensor=tensor,
        modules=modules,
        evidence=evidence,
        threshold=threshold,
        review=[m["call"] for m in candidates],
        root_cause_confirmed=False,
    )


def write_csv(path, report):
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.writer(f)
        w.writerow(
            [
                "层",
                "调用",
                "方向",
                "端口",
                "NPU L2",
                "Bench L2",
                "范数相对差(比例)",
                "提示",
                "Cosine",
                "EucDist",
                "NPU Shape",
                "Bench Shape",
                "NPU Dtype",
                "Bench Dtype",
                "Result",
                "原表行",
                "NPU Name",
                "Bench Name",
                "筛查误差(%)",
                "主端口增长(百分点)",
                "建议",
                "MaxAbsErr",
                "NPU Min", "NPU Max", "Bench Min", "Bench Max",
            ]
        )
        order = {"input": 0, "parameters": 1, "output": 2}
        for m in report["modules"]:
            for i in sorted(m["items"], key=lambda x: order[x["io"]]):
                row = [
                    m["layer"],
                    m["call"],
                    i["io"],
                    i["port"],
                    *i["norms"],
                    i["delta"],
                    i["status"],
                    i["cos"],
                    i["dist"],
                    *i["shapes"],
                    *i["dtypes"],
                    i["result"],
                    i["row"],
                    *i["names"],
                    i["error"],
                    m["gain"],
                    m["action"],
                    i["maximum"],
                    *i["extrema"][0], *i["extrema"][1],
                ]
                w.writerow(
                    [
                        "'" + v
                        if isinstance(v, str)
                        and v.lstrip().startswith(("=", "+", "-", "@"))
                        and number(v) is None
                        else v
                        for v in row
                    ]
                )


def overview(reports, rank, step):
    """Only show actual block calls. Do not silently promote a submodule to a layer."""
    for r in reports:
        r["rank"], r["step"] = rank, step
        r["layers"] = {}
        for m in r["modules"]:
            if m["layer"] is None or "." in m["short"]:
                continue
            k = str(m["layer"])
            r["layers"].setdefault(k, []).append(m["call"])
        lookup = {m["call"]: m for m in r["modules"]}
        m = lookup[r["review"][0]] if r["review"] else None
        r["config"] = None
        if not m or r["tensor"] or m["action"] in ("追上游输入", "深入已核实边界"):
            continue
        # Only propose paired, observed calls from this table. Never use API wildcards.
        prefix = m["call"].rsplit(".", 3)[0] + "."
        chosen = [m]
        if m["action"] == "补采 Tensor":
            for child in r["modules"]:
                if (
                    child["call"].startswith(prefix)
                    and child["direction"] == m["direction"]
                    and child["index"] == m["index"]
                    and child["call"] != m["call"]
                    and child["action"] != "暂缓下游"
                    and child["core"]
                    and child["before"] is not None
                    and child["after"] is not None
                ):
                    chosen.append(child)
        calls = [x["call"] for x in chosen[:4]]
        if any(
            not re.fullmatch(r"Module\.[\w.]+\.(forward|backward)\.\d+", c)
            for c in calls
        ):
            continue
        r["config"] = dict(
            task="tensor",
            level="L0",
            rank=rank,
            step=[step],
            async_dump=False,
            extra_info=True,
            dump_path="./probe_next_step" + str(step),
            tensor=dict(scope=[], list=calls, data_mode=[m["direction"]]),
        )


def export(
    path,
    out,
    threshold=1,
    target="NPU",
    golden="Bench",
    also=(),
    deps=None,
    rank=(0,),
    step=0,
    layers_from=None,
):
    reports = [analyze(path, threshold, deps)] + [analyze(p, threshold) for p in also]
    if not all(r["modules"] for r in reports):
        raise ValueError("没有模块张量，请用 screen.json 检查 API 或覆盖缺口")
    if not rank or min(step, *rank) < 0:
        raise ValueError("rank 和 step 应为非负整数")
    overview(reports, list(rank), step)
    reference = None
    if layers_from:
        reference = analyze(layers_from, threshold)
        overview([reference], list(rank), step)
        if not reference["layers"]:
            raise ValueError("全层参考表必须包含整层调用")
    out.mkdir(parents=True, exist_ok=True)
    base = out / (path.stem + "_modules.csv")
    if base.resolve() in {p.resolve() for p in [path, *also, layers_from] if p}:
        raise ValueError("不能覆盖输入表")
    data = json.dumps(
        dict(target=target, golden=golden, rounds=reports, reference=reference),
        ensure_ascii=False,
        allow_nan=False,
    )
    template = (
        Path(__file__).resolve().parent.parent / "assets/module_view.html"
    ).read_text(encoding="utf8")
    base.with_suffix(".html").write_text(
        template.replace("__DATA__", data.replace("<", "\\u003c")), encoding="utf8"
    )
    base.with_suffix(".json").write_text(data, encoding="utf8")
    write_csv(base, reports[0])
    return base.with_suffix(".html")


def optional_view(path, out, deps=None, rank=(0,), step=0):
    try:
        return str(export(path, out, deps=deps, rank=rank, step=step))
    except (OSError, ValueError, csv.Error) as exc:
        if deps:
            raise
        (out / "view_skipped.txt").write_text(str(exc), encoding="utf8")
        return None


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("csv", type=Path)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--target", default="NPU")
    p.add_argument("--golden", default="Bench")
    p.add_argument("--threshold", type=float, default=1, help="百分数")
    p.add_argument("--also", type=Path, action="append", default=[])
    p.add_argument("--deps", type=Path)
    p.add_argument("--rank", type=int, nargs="+", default=[0])
    p.add_argument("--step", type=int, default=0)
    p.add_argument(
        "--layers-from", type=Path, help="定向采集缺少整层调用时使用的全层参考表"
    )
    a = p.parse_args()
    if not math.isfinite(a.threshold) or a.threshold < 0:
        p.error("阈值应为非负有限数")
    print(
        export(
            a.csv,
            a.out,
            a.threshold,
            a.target,
            a.golden,
            a.also,
            a.deps,
            a.rank,
            a.step,
            a.layers_from,
        )
    )


if __name__ == "__main__":
    main()
