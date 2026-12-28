"""Manual experiment matrix. No candidate ranking or automated promotion."""

import argparse
import copy
import json
import os
import shutil
import time
import zipfile
from dataclasses import asdict
from pathlib import Path

import torch

from v20.common import digest, dump, load, read, save, seed, sha
from v20.metrics import veto
from v20.world import Plan
from v21.cache import Data
from v21.model import av_error
from v227.diagnostics import summary_by_source
from v228 import cache, probes

from .attention import DYNAMIC
from .attention_eval import attention_table, measure_attention
from .evaluate import memory_test, score, summarize, text_test
from .history import Archive, Windows
from .model import ALL_MODES, MODES, SUITES, Stream, World
from .train import cleanup, device, fit, safety

ROOT = Path(__file__).resolve().parents[1]
ANCHOR = "a03abfc2f7d98cf4e7f8d66a0e701dcd1097ded0ecb60b73b1502bf186bcc1b1"
CACHE = "d77011c3b6f9821a05d23546ca699feb6cfe0875ff2cb1c79da2db0d68eef4f4"
CAP = 512
SEED = 43
FULL_EVAL_STEPS = (800, 2000, 4000, 8000) + tuple(range(12000, 40001, 4000))


class FixedEval:
    """Fixed fit-window view for train-side scoring with the same metric code."""

    def __init__(self, data, ids):
        self.data = data
        self.ids = list(ids)

    def evaluation(self, fold, cap):
        return self.ids

    def __getattr__(self, key):
        return getattr(self.data, key)


def fit_eval_ids(data):
    """Two separated fit windows per eligible fit video; all videos enter paired metrics."""
    ids = []
    for key, rows in sorted(data.pools["fit"].items()):
        order = sorted(rows, key=data.time)
        if len(order) >= 2 and data.time(order[-1]) - data.time(order[0]) >= 5:
            ids.extend([order[0], order[-1]])
    return ids


def source():
    files = [ROOT / "scripts/v20_audit.py", ROOT / "scripts/v228m_local.sh"]
    for directory in (
        "v20",
        "v21",
        "v22",
        "lab22",
        "v227",
        "v228",
        "v228m",
        "configs/lab22",
    ):
        files.extend(
            p for p in (ROOT / directory).glob("*") if p.suffix in (".py", ".yaml")
        )
    return digest({str(p.relative_to(ROOT)): sha(p) for p in sorted(files)})


def counts(front, modes=MODES):
    with torch.device("meta"):
        return {m: World(m, front).counts() for m in modes}


def inputs(a):
    raw = Data(a.cache)
    if raw.key != CACHE or len(raw.pairs) != 80279:
        raise ValueError("H4 cache mismatch")
    meta = read(a.anchor.parent / "result.json")
    if (
        meta["sha"] != ANCHOR
        or sha(a.anchor) != ANCHOR
        or meta["profile"] != "full"
        or meta["cache"] != CACHE
        or meta["plan"] != asdict(Plan())
    ):
        raise ValueError("H4 anchor mismatch")
    stride = int(os.environ.get("V228_WINDOW_STRIDE", "1"))
    if stride > 1:
        rows = [r for r in raw.rows if r["future"][0] % stride == 0]
        subset = copy.copy(raw)
        subset.rows = rows
        subset.partition(rows)
        raw = subset
        if stride == 4 and len(raw.pairs) != 40067:
            raise ValueError(f"unexpected stride4 pair count {len(raw.pairs)}")
    return raw


def study_data(raw, a):
    pairs = list(raw.schedule(SEED, a.steps))
    if len(pairs) != a.steps:
        raise ValueError("truncated schedule")
    for left, right in pairs:
        u, v = raw.rows[left], raw.rows[right]
        if (
            u["fold"] != "fit"
            or v["fold"] != "fit"
            or u["video_id"] != v["video_id"]
            or raw.time(right) - raw.time(left) < 5
        ):
            raise ValueError("invalid training pair")
    groups = probes.split(raw, a.fit, CAP)
    ids = {i for pair in pairs for i in pair}
    ids.update(groups[0] + groups[1])
    blocks = cache.plan(raw, ids) if a.front == "all" else {}
    return pairs, groups, blocks


def coverage(archive, ids, seconds):
    durations = [b - a for _, a, b in (archive.bounds(i, seconds) for i in ids)]
    return {
        "n": len(ids),
        "full": durations.count(seconds),
        "empty": durations.count(0),
        "mean_seconds": sum(durations) / len(durations),
        "max_seconds": max(durations),
    }


def describe(net, m, step):
    return {
        "step": step,
        "score": m["score"],
        "text": m["text"],
        "delta": m["delta"],
        "drops": m["drops"],
        "audio_gain": m["audio"]["pair"] - m["audio"]["copy_pair"],
        "video_gain": m["video"]["pair"] - m["video"]["copy_pair"],
        "future_rank": m["spectra"]["5.future"]["rank"],
        "mode": net.mode,
    }


def decision(previous, current):
    from decimal import Decimal

    value = Decimal(str(current))
    if not value.is_finite():
        raise ValueError("non-finite search score")
    if previous is None:
        return None, False
    gain = value - Decimal(str(previous))
    return float(gain), gain < Decimal("0.001")


def trial(a, mode, front, archive, dev, pairs, groups, labels, contract):
    cleanup()
    seed(SEED)
    if dev.type == "cuda":
        torch.cuda.reset_peak_memory_stats(dev)
    data = Windows(front, archive, 4 if mode == "m0" else a.horizon)
    model = World(mode, a.front, load(a.anchor)).to(dev)
    path = a.out / mode
    path.mkdir()
    curve = []

    full = getattr(a, "suite", None) == "g0early" and os.environ.get("V228_FULL_EPOCH") == "1"
    early = getattr(a, "suite", None) == "g0early" and not full
    best = last = None
    train_ids = fit_eval_ids(data) if full else []
    train_view = FixedEval(data, train_ids) if full else None
    evals = path / "evals"
    if full:
        evals.mkdir(exist_ok=True)

    def observe(model, step):
        nonlocal best, last
        m = score(model, data, dev, CAP)
        item = describe(model, m, step)
        if full:
            tm = score(model, train_view, dev, len(train_ids))
            tm = dict(tm, fold="fit_eval")
            item.update(
                train_score=tm["score"],
                train_text=tm["text"],
                train_delta=tm["delta"],
                train_drops=tm["drops"],
                train_future_rank=tm["spectra"]["5.future"]["rank"],
                train_video_mse=tm["video"]["mse"],
                train_video_copy_mse=tm["video"]["copy_mse"],
                train_audio_mse=tm["audio"]["mse"],
                train_audio_copy_mse=tm["audio"]["copy_mse"],
            )
            dump(evals / f"step_{step:05d}.json", dict(step=step, search=m, train=tm))
        curve.append(item)
        last = m
        if full:
            if best is None or m["score"] > best["score"]:
                save(path / "model.pt", model.state_dict())
                best = curve[-1]
        elif early:
            gain, stop = decision(
                curve[-2]["score"] if len(curve) > 1 else None, m["score"]
            )
            curve[-1].update(gain=gain, below_threshold=stop)
            if best is None or m["score"] > best["score"]:
                save(path / "model.pt", model.state_dict())
                best = curve[-1]
        print(mode, curve[-1], flush=True)
        dump(path / "curve.json", curve)
        return early and stop

    smoke = a.task == "smoke"
    stats = fit(
        model, data, dev, path, pairs, SEED, None if smoke else observe,
        early=early,
        evaluations=FULL_EVAL_STEPS if full else None,
        checkpoint_every=2000 if full else None,
    )
    row = {
        "mode": mode,
        "counts": model.counts(),
        "reader_mode": model.reader_mode,
        "explicit_interactions": model.predictor.explicit_interactions,
        "history_gates": model.gates(),
        "contract": contract,
        "curve": curve,
        "samples": 2 * stats["steps"],
        **stats,
    }
    if not smoke:
        cleanup()
        model.eval()
        if not curve or curve[-1]["step"] != stats["steps"]:
            observe(model, stats["steps"])
        row["search"] = last
        if full:
            save(path / "final.pt", model.state_dict())
            row.update(
                best_step=best["step"],
                best_score=best["score"],
                final_step=stats["steps"],
                final_score=last["score"],
                stop_reason="full_epoch",
            )
            if best != curve[-1]:
                model.load_state_dict(load(path / "model.pt"))
                row["search"] = score(model, data, dev, CAP)
                row["history_gates"] = model.gates()
            row["sha"] = sha(path / "model.pt")
            row["final_sha"] = sha(path / "final.pt")
        elif early:
            row.update(
                best_step=best["step"],
                best_score=best["score"],
                stop_reason="cap"
                if stats["steps"] == len(pairs)
                else "gain_below_0.001",
            )
            if best != curve[-1]:
                model.load_state_dict(load(path / "model.pt"))
                row["search"] = score(model, data, dev, CAP)
                row["history_gates"] = model.gates()
            row["sha"] = sha(path / "model.pt")
        if model.reader_mode in DYNAMIC or (
            mode == "m5" and any(m in DYNAMIC for m in a.modes)
        ):
            row["attention"] = measure_attention(model, data, dev, CAP)
        row["text_swap"] = text_test(model, data, dev, CAP)
        if mode != "m0":
            row["memory"] = memory_test(model, data, dev, CAP)
        row["probes"] = probes.probe(model, data, groups, dev, labels)
        if mode in a.keep and not early and not full:
            save(path / "model.pt", model.state_dict())
            row["sha"] = sha(path / "model.pt")
        row["peak_gib"] = max(row["peak_gib"], safety(dev))
    dump(path / "result.json", row)
    return row


def validate(rows, solo=False):
    if solo:
        (row,) = rows
        if (
            row["mode"] != "g0"
            or row["explicit_interactions"]
            or row["reader_mode"] != "d4"
        ):
            raise ValueError("expected G0 alone")
        return
    base = rows[0]
    if base["mode"] not in ("m0", "d0", "d4"):
        raise ValueError("start with m0, d0 or d4")
    d4 = None
    for row in rows:
        if row["mode"] == "d4":
            d4 = row
        if row["mode"] == "g0":
            if (
                d4 is None
                or not d4["explicit_interactions"]
                or row["explicit_interactions"]
            ):
                raise ValueError("G0 requires an intact D4 control first")
            if (
                row["reader_mode"] != "d4"
                or d4["reader_mode"] != "d4"
                or row["contribution_probes"] != d4["contribution_probes"]
            ):
                raise ValueError("unmatched attention settings")
        if any(row[key] != base[key] for key in ("steps", "stream", "contract")):
            raise ValueError("unmatched budgets")
        if "search" in base:
            if (
                row["search"]["fold"] != "search"
                or row["search"]["target"] != base["search"]["target"]
            ):
                raise ValueError("unmatched target")
            if {k: r["samples"] for k, r in row["probes"].items()} != {
                k: r["samples"] for k, r in base["probes"].items()
            }:
                raise ValueError("unmatched probes")


GEOMETRY_LABELS = {
    "score": "综合分",
    "delta": "变化配对分",
    "text": "文字配对分",
    "video_mse": "视频 MSE",
    "audio_mse": "音频 MSE",
    "video_gain": "视频配对相对复制",
    "audio_gain": "音频配对相对复制",
    "video_drop": "视觉贡献",
    "audio_drop": "音频贡献",
    "text_drop": "文字贡献",
    "future_rank": "未来有效秩",
    "grad_p95": "裁剪前梯度范数 P95",
    "clip_rate": "梯度裁剪率",
    "seconds": "训练秒数",
    "peak_gib": "显存峰值 GiB",
    "ms_per_window": "前向毫秒/窗",
}


def compare_geometry(rows):
    pair = {r["mode"]: r for r in rows if r["mode"] in SUITES["geometry"]}
    result = {}
    for name in SUITES["geometry"]:
        r = pair[name]
        m = r["search"]
        c = r["curve"][-1]
        result[name] = {
            **{
                key: c[key]
                for key in (
                    "score",
                    "delta",
                    "text",
                    "video_gain",
                    "audio_gain",
                    "future_rank",
                )
            },
            **{key + "_drop": value for key, value in m["drops"].items()},
            "video_mse": m["video"]["mse"],
            "audio_mse": m["audio"]["mse"],
            "grad_p95": r["grad_p95"],
            "clip_rate": r["clipped"] / r["steps"],
            "seconds": r["seconds"],
            "peak_gib": r["peak_gib"],
            "ms_per_window": r["attention"]["ms_per_window"]["auto"],
        }
    result["g0_minus_d4"] = {
        k: result["g0"][k] - result["d4"][k] for k in GEOMETRY_LABELS
    }
    # A change concentrated in one participant may be invisible in the aggregate.
    result["pair_difference_by_source"] = {}
    for modality in ("video", "audio"):
        d4 = pair["d4"]["search"][modality]["by_video"]
        g0 = pair["g0"]["search"][modality]["by_video"]
        if d4.keys() != g0.keys():
            raise ValueError("unmatched videos")
        result["pair_difference_by_source"][modality] = summary_by_source(
            list(d4), [g0[k] - d4[k] for k in d4]
        )
    result["score_curve"] = []
    for d, g in zip(pair["d4"]["curve"], pair["g0"]["curve"], strict=True):
        if d["step"] != g["step"]:
            raise ValueError("unmatched evaluation steps")
        result["score_curve"].append(
            {"step": d["step"], "g0_minus_d4": g["score"] - d["score"]}
        )
    return result


def report(out, info):
    rows = info["rows"]
    solo = info.get("suite") == "g0early"
    validate(rows, solo)
    if not solo and info["task"] == "study" and "g0" in info["modes"]:
        info["geometry"] = compare_geometry(rows)
    dump(out / "summary.json", info)
    origin = rows[0]["mode"]
    lines = [
        "# V22.8-M · " + info["task"],
        "",
        "固定组别，未自动筛选或部署。单种子 search 不代表泛化结论。",
        "",
        f"| 组 | 可训练参数 | 步数 | 峰值 GiB | 分数 | 相对 {origin.upper()} | 视频−复制 | 音频−复制 | 未来秩 |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in rows:
        line = f"| {r['mode']} | {r['counts']['trainable']} | {r['steps']} | {r['peak_gib']:.2f} |"
        if r["curve"]:
            c = (
                next(x for x in r["curve"] if x["step"] == r["best_step"])
                if solo
                else r["curve"][-1]
            )
            gap = c["score"] - rows[0]["search"]["score"]
            line += f" {c['score']:.6f} | {gap:+.6f} | {c['video_gain']:+.6f} | {c['audio_gain']:+.6f} | {c['future_rank']:.2f} |"
        else:
            line += " — | — | — | — | — |"
        lines.append(line)

    if solo and rows[0]["curve"]:
        r = rows[0]
        lines += [
            "",
            f"最佳权重与诊断对应第 {r['best_step']} 步。停止原因 {r['stop_reason']}。",
            "",
            "| 步数 | search | 较前次增量 |",
            "|---|---|---|",
        ]
        for x in r["curve"]:
            lines.append(f"| {x['step']} | {x['score']:.9f} | {x['gain']} |")

    def cell(r):
        return f"{r['av']['macro']:+.6g} ({r['n']})" if r["n"] else "—"

    if info["task"] == "study":
        lines += [
            "",
            "## 各模态贡献",
            "",
            "前三项为沿用的跨模态去除指标。错配与清空列为参与者等权的视听 MSE 差值，正值表示原输入有帮助。音频误差增益为复制 MSE 减预测 MSE。",
            "",
            f"| 组 | 去视觉 | 去音频 | 去文字 | 近期文字错配 | 全部文字清空 | 音频误差增益 | 梯度裁剪率 | 相对 {origin.upper()} 未通过项 |",
            "|---|---:|---:|---:|---:|---:|---:|---:|---|",
        ]
        for r in rows:
            m = r["search"]
            swap = r["text_swap"]
            fields = [f"{m['drops'][k]:+.6g}" for k in ("video", "audio", "text")]
            for key in ("wrong_minus_matched", "blank_minus_matched"):
                fields.append(f"{swap[key]['macro']:+.6g}" if key in swap else "—")
            fields.extend(
                [
                    f"{m['audio']['copy_mse'] - m['audio']['mse']:+.6g}",
                    f"{r['clipped'] / r['steps']:.1%}",
                    ", ".join(r["vs_" + origin]) or "—",
                ]
            )
            lines.append("| " + " | ".join([r["mode"], *fields]) + " |")
        lines += [
            "",
            "## 远期记忆对照",
            "",
            "按参与者等权，单元格为干预后的视听 MSE 减原 MSE 和窗口数。正值表示原记忆有帮助。各项覆盖可能不同。",
            "",
            "| 组 | 关闭 | 乱序 | 异视频 | 远期文字错配 | 仅去远期视觉 | 仅去远期音频 | 仅去远期文字 | 读门均值 | 槽间余弦 |",
            "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        ]
        for r in rows:
            if "memory" not in r:
                continue
            m = r["memory"]
            cells = [
                cell(m[k]) for k in ("off", "shuffle", "foreign", "remote_text_swap")
            ] + [cell(m["remote_drop"][k]) for k in ("video", "audio", "text")]
            lines.append(
                "| "
                + " | ".join(
                    [
                        r["mode"],
                        *cells,
                        str(m.get("mean_gate", "—")),
                        str(m.get("slot_cosine", "—")),
                    ]
                )
                + " |"
            )
        lines += [
            "",
            "探针、时间跨度截断、三次文字错配、有效读槽数和覆盖详情见 summary.json。",
        ]
        if "geometry" in info:
            comp = info["geometry"]
            lines += [
                "",
                "## 显式张量交互消融",
                "",
                "差值为 G0 减 D4。MSE、裁剪率与耗时越低越好。两组从相同锚点独立训练，G0 从第一步就跳过显式二阶和三阶交互。",
                "",
                "| 指标 | D4 | G0 | 差值 |",
                "|---|---:|---:|---:|",
            ]
            for key, label in GEOMETRY_LABELS.items():
                lines.append(
                    f"| {label} | {comp['d4'][key]:.6g} | {comp['g0'][key]:.6g} | {comp['g0_minus_d4'][key]:+.6g} |"
                )
            lines += [
                "",
                "G0 的 pairs 和 triple 路径已删除，对应旁路检查不适用。其余诊断与原评分保留。训练耗时含中途评估。分参与者配对分差与分数曲线见 summary.json 的 geometry 字段。",
            ]
        lines += attention_table(rows)
    (out / "REPORT.md").write_text("\n".join(lines) + "\n", encoding="utf8")
    with zipfile.ZipFile(
        out.parent / (out.name + "-metrics.zip"), "x", zipfile.ZIP_DEFLATED
    ) as z:
        for p in sorted(out.rglob("*")):
            if (
                p.name
                in {
                    "summary.json",
                    "lock.json",
                    "curve.json",
                    "REPORT.md",
                    "steps.jsonl",
                    "result.json",
                }
                and p.is_file()
                and not p.is_symlink()
            ):
                z.write(p, p.relative_to(out))


def restore(folder, dev, contract):
    row = read(folder / "result.json")
    if row["contract"] != contract or row.get("sha") != sha(folder / "model.pt"):
        raise ValueError("checkpoint or data contract mismatch")
    if row["mode"] == "m0":
        raise ValueError("need a memory checkpoint")
    net = World(row["mode"], contract["front"])
    if (
        row["reader_mode"] != net.reader_mode
        or row["explicit_interactions"] != net.predictor.explicit_interactions
    ):
        raise ValueError("checkpoint architecture mismatch")
    net.load_state_dict(load(folder / "model.pt"), strict=True)
    return net.to(dev).requires_grad_(False).eval()


@torch.no_grad()
def replay(model, data, ids, dev):
    """Unbounded-duration session on chronological search windows. Score only after each prediction."""
    session = Stream(model, data)
    steps = []
    errors = []
    keys, gains = [], []
    gaps = 0
    for i in sorted(ids, key=lambda j: (data.rows[j]["video_id"], data.time(j))):
        if data.rows[i]["fold"] != "search":
            raise ValueError("search only")
        if data.rows[i]["video_id"] != session.key:
            gaps += session.gap_resets
            session.reset()
        out = session.predict(i)
        steps.append(int(session.state.count.item()))
        # Paired counterfactual at identical weights, on windows that have extra context.
        extended = steps[-1] > data.seconds
        if extended:
            bounded, y = data.batch([i], dev)
            short = model(bounded)
        else:
            _, y = data.archive.raw.batch([i], dev)
        err = av_error(out, y)[0].cpu()
        errors.append(err)
        if extended:
            keys.append(session.key)
            gains.append(av_error(short, y)[0].cpu() - err)
    return {
        "windows": len(steps),
        "max_archived_seconds": max(steps),
        "truncated_by_gap": gaps + session.gap_resets,
        "bounded_minus_continuous": summarize(keys, gains),
        "state_scalars": sum(x.numel() for x in session.state),
        "video_audio_mse": torch.stack(errors).mean(0).tolist(),
    }


def run(a):
    if a.task == "count":
        print(json.dumps(counts(a.front, a.modes), indent=2))
        return
    raw = inputs(a)
    pairs, groups, blocks = study_data(raw, a)
    archive = Archive(raw)
    stats = {
        label: coverage(archive, ids, a.horizon - 4)
        for label, ids in (
            ("fit", [i for pair in pairs for i in pair]),
            ("search", groups[1]),
        )
    }
    if a.task == "plan":
        print(
            json.dumps(
                {
                    "remote": stats,
                    "side_gib": cache.estimate(blocks) / 2**30,
                    "steps_per_arm": a.steps,
                    "params": counts(a.front, a.modes),
                },
                indent=2,
            )
        )
        return
    if stats["fit"]["max_seconds"] < 2 or stats["search"]["max_seconds"] < 2:
        raise ValueError("too little usable past")
    protected = [
        x.resolve()
        for x in (ROOT, a.cache, a.anchor.parent, a.assets, a.audit, a.checkpoint)
        if x
    ]

    def safe(p):
        if (
            not p
            or not p.is_absolute()
            or p.is_symlink()
            or not p.parent.is_dir()
            or any(p.resolve().is_relative_to(d) for d in protected)
        ):
            raise ValueError(
                "use a separate absolute directory with an existing parent"
            )

    if a.task == "build":
        if not blocks or not a.assets or not a.audit:
            raise ValueError(
                "build is for the all front only and needs original audit and assets"
            )
        safe(a.side)
        missing = {
            k: v for k, v in blocks.items() if not (a.side / cache.shard(*k)).exists()
        }
        if shutil.disk_usage(a.side.parent).free < cache.estimate(missing) + 2 * 2**30:
            raise OSError("side cache space")
        cache.build(raw, blocks, a.audit, a.assets, a.side, device(), a.batch)
        return
    front = raw
    side = None
    if blocks:
        if not a.side or not a.side.is_absolute():
            raise ValueError("set SIDE to compatible V22.8 features")
        front = cache.SideData(raw, blocks, a.side, ("video", "audio", "text"))
        side = sha(a.side / "index.json")
        protected.append(a.side.resolve())
    safe(a.out)
    if a.out.exists() or (a.out.parent / (a.out.name + "-metrics.zip")).exists():
        raise ValueError("fresh OUT required")
    if shutil.disk_usage(a.out.parent).free < (1 + 3 * len(a.keep)) * 2**30:
        raise OSError("checkpoint space")
    contract = {
        "cache": raw.key,
        "anchor": ANCHOR,
        "side": side,
        "source": source(),
        "front": a.front,
        "seed": SEED,
        "pairs": digest(pairs),
        "steps": a.steps,
        "horizon": a.horizon,
        "probe_ids": digest(groups[0]),
        "search_ids": digest(groups[1]),
    }
    dev = device()
    if a.task == "stream":
        if not a.checkpoint:
            raise ValueError("specify checkpoint directory")
        model = restore(a.checkpoint, dev, contract)
        a.out.mkdir()
        result = replay(model, Windows(front, archive, a.horizon), groups[1], dev)
        dump(
            a.out / "stream.json",
            {"contract": contract, "sha": sha(a.checkpoint / "model.pt"), **result},
        )
        print(result)
        return
    labels = probes.labels(raw, a.labels, a.events) if a.task == "study" else None
    a.out.mkdir()
    if a.task == "smoke":
        pairs = pairs[:24]
    info = {
        "task": a.task,
        "contract": contract,
        "coverage": stats,
        "modes": a.modes,
        "suite": getattr(a, "suite", "memory"),
        "kept": a.keep,
        "annotations": [sha(p) for p in [a.labels, *a.events] if p],
        "torch": str(torch.__version__),
        "device": torch.cuda.get_device_name(dev) if dev.type == "cuda" else "fixture",
    }
    dump(a.out / "lock.json", info)
    start = time.monotonic()
    rows = []
    for mode in a.modes:
        rows.append(
            trial(a, mode, front, archive, dev, pairs, groups, labels, contract)
        )
        validate(rows, info["suite"] == "g0early")
        if a.task == "study":
            row = rows[-1]
            row["strict_diagnostic"] = veto(row["search"], strict=True)
            row["vs_" + rows[0]["mode"]] = (
                veto(row["search"], rows[0]["search"], strict=False)
                if len(rows) > 1
                else []
            )
            if info["suite"] != "g0early" and mode == "g0" and rows[0]["mode"] != "d4":
                control = next(r for r in rows if r["mode"] == "d4")
                row["vs_d4"] = veto(row["search"], control["search"], strict=False)
            if mode in DYNAMIC[1:] and a.modes[0] != "d4":
                control = next(r for r in rows if r["mode"] in ("m5", "d0"))
                row["attention_reference"] = control["mode"]
                row["vs_attention_reference"] = veto(
                    row["search"], control["search"], strict=False
                )
            dump(a.out / mode / "result.json", row)
    report(a.out, dict(info, rows=rows, seconds=time.monotonic() - start))


def cli():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "task", choices=["count", "plan", "build", "smoke", "study", "stream"]
    )
    for key in (
        "cache",
        "side",
        "anchor",
        "audit",
        "assets",
        "out",
        "checkpoint",
        "labels",
    ):
        p.add_argument("--" + key, type=Path)
    p.add_argument("--events", action="append", type=Path, default=[])
    p.add_argument("--front", choices=("control", "skip", "all"), default="all")
    p.add_argument("--horizon", type=int, choices=(16, 64, 256), default=64)
    p.add_argument("--steps", type=int, default=2000)
    p.add_argument("--fit", type=int, default=1024)
    p.add_argument("--batch", type=int, default=8)
    p.add_argument("--suite", choices=tuple(SUITES), default="memory")
    p.add_argument("--modes", nargs="+", choices=ALL_MODES)
    p.add_argument("--keep", nargs="+", choices=ALL_MODES, default=[])
    a = p.parse_args()
    a.modes = a.modes or list(SUITES[a.suite])
    if a.task != "count" and not (a.cache and a.anchor):
        p.error("need H4 cache and anchor")
    if not (24 <= a.steps <= 80279 and 16 <= a.fit <= 2048 and 1 <= a.batch <= 32):
        p.error("budget out of bounds")
    if (
        a.modes[0] != SUITES[a.suite][0]
        or len(set(a.modes)) != len(a.modes)
        or not set(a.modes) <= set(SUITES[a.suite])
    ):
        p.error("use selected suite, start with its control and do not repeat arms")
    if (
        a.suite == "combined"
        and any(m in DYNAMIC for m in a.modes)
        and (
            "m5" not in a.modes
            or any(m in DYNAMIC for m in a.modes[: a.modes.index("m5")])
        )
    ):
        p.error("combined suite requires m5 before dynamic arms")
    if a.suite == "geometry" and tuple(a.modes) != SUITES["geometry"]:
        p.error("geometry requires both d4 and g0")
    if a.suite == "g0early":
        if a.task == "study" and os.environ.get("V228_FULL_EPOCH") != "1":
            a.steps = 8000
        if a.task == "study":
            a.keep = ["g0"]
    elif "g0" in a.modes and "d4" not in a.modes[: a.modes.index("g0")]:
        p.error("run d4 before g0")
    if a.keep and (a.task != "study" or not set(a.keep) <= set(a.modes)):
        p.error("keep must refer to a study arm")
    run(a)


if __name__ == "__main__":
    cli()
