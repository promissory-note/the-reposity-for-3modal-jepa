"""Manual V22.8 fit/search study. No automatic deployment or held-out evaluation."""

import argparse
import json
import shutil
import time
import zipfile
from dataclasses import asdict
from pathlib import Path

import torch

from lab22.run import cleanup, device, open_model
from v20.common import digest, dump, load, read, save, seed, sha
from v20.metrics import veto
from v20.train import safety
from v20.world import Plan
from v21.cache import Data
from v227.model import Experiment
from v227.run import CACHE, CAP, FULL, H4, LR, WORLD, source
from v227.training import fit

from . import cache, probes
from .evaluation import mismatch, score
from .model import ARMS, HistoryNet

SEED = 43


def counts():
    with torch.device("meta"):
        return {arm: HistoryNet(arm).counts() for arm in ARMS}


def preflight(path):
    data = Data(path)
    if data.key != CACHE or len(data.pairs) != FULL:
        raise ValueError("expected original V21.2-H4 cache")
    return data


def verify_anchor(path):
    info = read(path.parent / "result.json")
    if (
        sha(path) != H4
        or info["sha"] != H4
        or info["profile"] != "full"
        or info["plan"] != asdict(Plan())
        or info["cache"] != CACHE
    ):
        raise ValueError("wrong H4 anchor")


def verify_probe(path, data, dev):
    if not path:
        raise ValueError("provide cap327 directory or a V22.7 baseline directory")
    meta = read(path / "result.json")
    if sha(path / "model.pt") != meta["sha"]:
        raise ValueError("checkpoint mismatch")
    if meta["sha"] == WORLD:
        return open_model(path, data, dev), WORLD
    contract = meta["contract"]
    if (
        contract["source"] != source()
        or contract["cache"] != data.key
        or contract["anchor"] != H4
        or meta["arm"] != "control"
    ):
        raise ValueError("expected V22.7 control")
    net = Experiment(meta["base"], "control")
    net.load_state_dict(load(path / "model.pt"), strict=True)
    return net.to(dev).requires_grad_(False).eval(), meta["sha"]


def schedule(data, groups, steps):
    ids = {i for pair in data.schedule(SEED, steps) for i in pair}
    ids.update(groups[0])
    ids.update(groups[1])
    return cache.plan(data, ids)


def research_id():
    return digest(
        [
            source(),
            sha(Path(__file__).parents[1] / "scripts/v20_audit.py"),
            {p.name: sha(p) for p in sorted(Path(__file__).parent.glob("*.py"))},
        ]
    )


def gate(rows):
    control = rows[0]
    if control["name"] != "control":
        raise ValueError("missing control")
    eligible = []
    for i, row in enumerate(rows):
        if row["search"]["fold"] != "search" or any(
            row[k] != control[k] for k in ("stream", "samples", "steps")
        ):
            raise ValueError("different fold or training data")
        if {k: v["samples"] for k, v in row["probes"].items()} != {
            k: v["samples"] for k, v in control["probes"].items()
        }:
            raise ValueError("different probe data")
        row["blockers"] = veto(
            row["search"], control["search"] if i else None, strict=False
        )
        row["strict_diagnostic"] = veto(row["search"], strict=True)
        if i and not row["blockers"]:
            eligible.append(row)
    return (
        max(eligible, key=lambda r: r["search"]["score"])["name"] if eligible else None
    )


def train(arm, data, dev, folder, anchor, steps, smoke, groups, labels, keep):
    cleanup()
    seed(SEED)
    if dev.type == "cuda":
        torch.cuda.reset_peak_memory_stats(dev)
    net = HistoryNet(arm, load(anchor)).to(dev)
    folder.mkdir()
    curve = []
    metrics = {}

    def observe(step, net):
        m = score(net, data, dev, CAP)
        record = {
            "step": step,
            "score": m["score"],
            "delta": m["delta"],
            "text": m["text"],
            "drops": m["drops"],
            "video_vs_copy": m["video"]["pair"] - m["video"]["copy_pair"],
            "audio_vs_copy": m["audio"]["pair"] - m["audio"]["copy_pair"],
        }
        curve.append(record)
        print(arm, record, flush=True)
        dump(folder / "curve.json", curve)
        if step == steps:
            metrics.update(m)

    # Verify the auxiliary branch actually receives gradients during the trial.
    live = set()

    def observe_gate(name):
        def capture(g):
            if g.detach().abs().sum().item() > 0:
                live.add(name)

        return capture

    handles = {
        name: b.gate.register_hook(observe_gate(name))
        for name, b in net.predictor.history.items()
    }
    try:
        stats = fit(
            net,
            data,
            dev,
            folder,
            steps=steps,
            seed=SEED,
            peak_lr=LR,
            capacity=128,
            checkpoints=set()
            if smoke
            else {p for p in (800, 4000, steps) if p <= steps},
            observe=observe,
        )
    finally:
        for hook in handles.values():
            hook.remove()
    if live != set(handles):
        raise RuntimeError("no branch gradient: " + str(set(handles) - live))
    row = dict(
        name=arm,
        params=net.counts(),
        curve=curve,
        gates=net.gates(),
        active=sorted(live),
        **stats,
    )
    if not smoke:
        net.eval()
        row.update(
            search=metrics,
            mismatch=mismatch(net, data, dev, CAP),
            probes=probes.probe(net, data, groups, dev, labels),
        )
        if keep:
            save(folder / "model.pt", net.state_dict())
            row["sha"] = sha(folder / "model.pt")
        row["peak_gib"] = max(row["peak_gib"], safety(dev))
    dump(folder / "result.json", row)
    return row


def report(out, info):
    dump(out / "summary.json", info)
    lines = [
        "# JEPA V22.8 · " + info["mode"],
        "",
        "仅使用 fit 和 search。探针分数不参与主评分或晋级。单种子结果仅供筛选。",
        "",
        "| 组别 | search | 相对对照 | 变化 | 视觉−复制 | 音频−复制 | 文字 drop | 错配−正确 | 阻断项 |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---|",
    ]
    rows = info["rows"]
    for r in rows:
        if "search" not in r:
            lines.append(f"| {r['name']} | 预检 | — | — | — | — | — | — | — |")
            continue
        m = r["search"]
        gap = m["score"] - rows[0]["search"]["score"]
        av = [m[k]["pair"] - m[k]["copy_pair"] for k in ("video", "audio")]
        wrong = r["mismatch"].get("wrong_minus_matched", {}).get("macro")
        lines.append(
            "| "
            + " | ".join(
                [
                    r["name"],
                    f"{m['score']:.6f}",
                    f"{gap:+.6f}",
                    f"{m['delta']:.6f}",
                    *(f"{v:+.6f}" for v in av),
                    f"{m['drops']['text']:+.6f}",
                    f"{wrong:+.6g}" if wrong is not None else "—",
                    ", ".join(r.get("blockers", [])) or "—",
                ]
            )
            + " |"
        )
    lines += [
        "",
        f"满足初筛规则的首选候选为 {info.get('selected') or '无'}。未自动晋级。",
        "",
        "## 逐层线性探针",
        "",
        (
            "分类报告准确率和多数类基线。回归报告相对训练均值的误差改善比例。"
            "词首、词尾和画面变化区域是代理指标。不同任务的样本数可能不同。"
        ),
        "",
        "| 组别 | 任务 | 特征 | fit | search / 有标注 | 准确率或改善 | 多数类 |",
        "|---|---|---|---:|---:|---:|---:|",
    ]
    for r in rows:
        for key, row in r.get("probes", {}).items():
            for layer, values in (row["stages"] or {"样本不足": {}}).items():

                def show(x):
                    return "—" if x is None else f"{x:.4f}"

                value = values.get("accuracy", values.get("skill"))
                lines.append(
                    f"| {r['name']} | {key} | {layer} | {row['fit']} | {row['search']} / {row['available_search']} | {show(value)} | {show(values.get('majority'))} |"
                )
    (out / "REPORT.md").write_text("\n".join(lines) + "\n", encoding="utf8")
    with zipfile.ZipFile(
        out.parent / (out.name + "-metrics.zip"), "x", zipfile.ZIP_DEFLATED
    ) as z:
        for p in sorted(out.rglob("*")):
            if (
                p.name
                in {
                    "REPORT.md",
                    "summary.json",
                    "lock.json",
                    "result.json",
                    "curve.json",
                    "steps.jsonl",
                }
                and p.is_file()
                and not p.is_symlink()
            ):
                z.write(p, p.relative_to(out))


def run(a):
    if a.mode == "count":
        print(json.dumps(counts(), indent=2))
        return
    data = preflight(a.cache)
    groups = probes.split(data, a.fit, CAP)
    with_side = a.mode in ("plan", "build", "smoke", "study")
    blocks = schedule(data, groups, a.steps) if with_side else {}
    predicted = cache.estimate(blocks)
    if a.mode == "plan":
        print(
            json.dumps(
                {
                    "steps_per_arm": a.steps,
                    "arms": list(ARMS),
                    "seed": SEED,
                    "shards": len(blocks),
                    "side_gib": round(predicted / 2**30, 3),
                    "fit_probe": len(groups[0]),
                    "search": len(groups[1]),
                    "params": counts(),
                },
                indent=2,
            )
        )
        return
    if a.mode != "probe":
        verify_anchor(a.anchor)
    if with_side and (not a.side or not a.side.is_absolute() or a.side.is_symlink()):
        raise ValueError("absolute --side required")
    protected = [
        p.resolve()
        for p in (
            a.assets,
            a.cache,
            a.audit,
            a.world,
            a.anchor.parent,
            Path(__file__).parents[1],
        )
        if p
    ]

    def safe(p):
        if (
            not p
            or not p.is_absolute()
            or p.is_symlink()
            or any(p.resolve().is_relative_to(d) for d in protected)
        ):
            raise ValueError("use a separate absolute output directory")

    if a.mode == "build":
        safe(a.side)
        if not a.assets or not a.audit:
            raise ValueError("build requires audit and frozen assets")
        if not a.side.parent.is_dir():
            raise ValueError("missing output parent")
        left = sum(
            cache.estimate({key: indexes})
            for key, indexes in blocks.items()
            if not (a.side / cache.shard(*key)).exists()
        )
        if shutil.disk_usage(a.side.parent).free < left + 2 * 2**30:
            raise OSError("insufficient space for features")
        cache.build(data, blocks, a.audit, a.assets, a.side, device(), a.batch)
        print("feature cache ready", len(blocks), flush=True)
        return
    if a.side:
        protected.append(a.side.resolve())
    safe(a.out)
    if (
        a.out.exists()
        or not a.out.parent.is_dir()
        or (a.out.parent / (a.out.name + "-metrics.zip")).exists()
    ):
        raise ValueError("fresh output directory required")
    if a.keep and a.mode not in ("cached", "study"):
        raise ValueError("unexpected --keep")
    arms = list(ARMS) if with_side else ["control", "skip"]
    if (
        shutil.disk_usage(a.out.parent).free
        < (2 + (3 * len(arms) if a.keep else 0)) * 2**30
    ):
        raise OSError("insufficient space")
    side_sha = None
    if with_side:
        cache.SideData(data, blocks, a.side, ())
        side_sha = sha(a.side / "index.json")
    labels = probes.labels(data, a.labels, a.events)
    a.out.mkdir()
    dev = device()
    info = {
        "gpu": torch.cuda.get_device_name(dev) if dev.type == "cuda" else "test",
        "mode": a.mode,
        "cache": data.key,
        "source": research_id(),
        "seed": SEED,
        "cap": CAP,
        "side": side_sha,
        "anchor": H4 if a.mode != "probe" else None,
        "labels": sha(a.labels) if a.labels else None,
        "event_files": [sha(path) for path in a.events],
        "fit_probe": digest(groups[0]),
        "search": digest(groups[1]),
        "torch": str(torch.__version__),
        "steps": 0 if a.mode == "probe" else (24 if a.mode == "smoke" else a.steps),
    }
    dump(a.out / "lock.json", info)
    start = time.monotonic()
    rows = []
    if a.mode == "probe":
        net, checkpoint = verify_probe(a.world, data, dev)
        m = score(net, data, dev, CAP)
        if checkpoint == WORLD and abs(m["score"] - 0.5474786838316228) > 0.001:
            raise ValueError("cap327 mismatch")
        rows.append(
            {
                "name": "reference",
                "sha": checkpoint,
                "search": m,
                "mismatch": mismatch(net, data, dev, CAP),
                "probes": probes.probe(net, data, groups, dev, labels),
            }
        )
    else:
        for arm in arms:
            subset = set(ARMS[arm]) - {"skip"}
            view = cache.SideData(data, blocks, a.side, subset) if subset else data
            row = train(
                arm,
                view,
                dev,
                a.out / arm,
                a.anchor,
                info["steps"],
                a.mode == "smoke",
                groups,
                labels,
                a.keep,
            )
            rows.append(row)
            if subset:
                view.block.cache_clear()
        if a.mode != "smoke":
            info["selected"] = gate(rows)
            for row in rows:
                dump(a.out / row["name"] / "result.json", row)
    report(a.out, dict(info, rows=rows, seconds=time.monotonic() - start))


def cli():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "mode", choices=("count", "plan", "probe", "cached", "build", "smoke", "study")
    )
    for key in ("cache", "anchor", "world", "audit", "assets", "out", "side", "labels"):
        p.add_argument("--" + key, type=Path)
    p.add_argument("--events", type=Path, action="append", default=[])
    p.add_argument("--steps", type=int, default=2000)
    p.add_argument("--fit", type=int, default=1024)
    p.add_argument("--batch", type=int, default=8)
    p.add_argument("--keep", action="store_true")
    a = p.parse_args()
    if (
        a.steps < 24
        or a.steps > FULL
        or not 16 <= a.fit <= 2048
        or not 1 <= a.batch <= 32
    ):
        p.error("steps must be 24..80279, fit 16..2048, batch 1..32")
    if a.mode != "count" and (a.cache is None or a.anchor is None):
        p.error("specify cache and anchor")
    run(a)


if __name__ == "__main__":
    cli()
