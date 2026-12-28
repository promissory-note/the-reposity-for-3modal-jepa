"""Manual, equal-budget comparison on frozen splits. Only the fit loss changes."""

import argparse
import copy
import json
import shutil
import zipfile
from pathlib import Path
from statistics import mean

import torch

from v20.common import digest, dump, load, save, seed, sha
from v20.metrics import veto

from .evaluate import score, text_test
from .guidance import MAX_WEIGHT, WEIGHTS
from .history import Archive, Windows
from .model import World
from .run import CAP, ROOT, describe, inputs, source
from .train import cleanup, device, fit, safety

CHECKS = (800, 2000, 4000)
# Record targets from the published G0 stride4 and cap327 reports.
PRIMARY = "f05cbc26d148f2365444c23afd0ac51803408783f4e5dee25e46b147fc54cc7d"
DENSE = "9ff346f4e42f2fa75fd59877b32bade6379ba618d030828d35f44cb0316011fd"


def views(raw):
    subset = copy.copy(raw)
    subset.partition([r for r in raw.rows if r["future"][0] % 4 == 0])
    if len(subset.pairs) != 40067:
        raise ValueError("expected published H4 stride4 training pairs")
    for data, expected in ((subset, PRIMARY), (raw, DENSE)):
        ids = data.evaluation("search", CAP)
        if digest([data.key, ids]) != expected:
            raise ValueError("published search windows changed")
    return Windows(subset, Archive(subset), 64), Windows(raw, Archive(raw), 64)


def training_summary(path):
    with (path / "steps.jsonl").open(encoding="utf8") as f:
        rows = [json.loads(line) for line in f]
    return {
        "mean": {
            k: mean(row[k] for row in rows)
            for k in (
                "original_loss",
                "fit_score",
                "guide_copy",
                "guide_delta",
                "guide_text",
            )
        },
        "eligible": {k: sum(row["guide_" + k + "_n"] for row in rows) for k in WEIGHTS},
    }


def arm(name, weight, anchor, dev, path, data, dense, pairs, random_seed, contract):
    cleanup()
    seed(random_seed)
    if dev.type == "cuda":
        torch.cuda.reset_peak_memory_stats(dev)
    net = World("g0", "skip", load(anchor)).to(dev)
    path.mkdir()
    curve = []

    @torch.no_grad()
    def observe(model, step):
        result = score(model, data, dev, CAP)
        point = describe(model, result, step)
        for mod in ("video", "audio"):
            point[mod + "_mse_gain"] = result[mod]["copy_mse"] - result[mod]["mse"]
        curve.append(point)
        dump(path / "curve.json", curve)
        print(name, point, flush=True)
        return result

    # No selection, checkpoint rollback or learning-rate changes based on search.
    stats = fit(
        net, data, dev, path, pairs, random_seed, observe, guide=weight, checks=CHECKS
    )
    cleanup()
    net.eval()
    result = observe(net, len(pairs))
    swap = text_test(net, data, dev, CAP)
    dense_result = score(net, dense, dev, CAP)
    stats["peak_gib"] = max(stats["peak_gib"], safety(dev))
    save(path / "model.pt", net.state_dict())
    row = {
        **stats,
        "mode": "g0",
        "arm": name,
        "guide_max": weight,
        "contract": contract,
        "counts": net.counts(),
        "reader_mode": net.reader_mode,
        "explicit_interactions": net.predictor.explicit_interactions,
        "sha": sha(path / "model.pt"),
        "curve": curve,
        "search": result,
        "strict_diagnostic": veto(result, strict=True),
        "dense_search": dense_result,
        "text_swap": swap,
        "training": training_summary(path),
    }
    dump(path / "result.json", row)
    return row


def values(row):
    r = row["search"]
    result = {k: r[k] for k in ("score", "delta", "text", "pair", "motion")}
    for m in ("video", "audio"):
        result[m + "_mse_gain"] = r[m]["copy_mse"] - r[m]["mse"]
        result[m + "_pair_gain"] = r[m]["pair"] - r[m]["copy_pair"]
    result.update({k + "_drop": v for k, v in r["drops"].items()})
    result.update(
        future_rank=row["curve"][-1]["future_rank"],
        clip_rate=row["clipped"] / row["steps"],
        dense_score=row["dense_search"]["score"],
    )
    swap = row["text_swap"]
    if "wrong_minus_matched" in swap:
        result["wrong_minus_matched"] = swap["wrong_minus_matched"]["macro"]
    return result


def compare(a, b):
    for k in ("contract", "counts", "steps", "stream", "contribution_probes"):
        if a[k] != b[k]:
            raise ValueError("unmatched " + k)
    for split in ("search", "dense_search"):
        if a[split]["target"] != b[split]["target"]:
            raise ValueError("unmatched evaluation windows")
    x, y = values(a), values(b)
    if x.keys() != y.keys():
        raise ValueError("unmatched metrics")
    return {"control": x, "guided": y, "difference": {k: y[k] - x[k] for k in x}}


def experiment(out, data, dense, anchor, dev, steps, random_seed):
    pairs = list(data.schedule(random_seed, steps))
    if len(pairs) != steps:
        raise ValueError("short fit schedule")
    contract = {
        "cache": data.key,
        "anchor": sha(anchor),
        "source": source(),
        "seed": random_seed,
        "front": "skip",
        "horizon": 64,
        "stride": 4,
        "steps": steps,
        "pairs": digest(pairs),
        "weights": WEIGHTS,
        "search_ids": digest(
            [data.rows[i]["id"] for i in data.evaluation("search", CAP)]
        ),
        "dense_ids": digest(
            [dense.rows[i]["id"] for i in dense.evaluation("search", CAP)]
        ),
    }
    out.mkdir()
    dump(out / "lock.json", contract)
    rows = []
    for name, w in (("control", 0.0), ("guided", MAX_WEIGHT)):
        rows.append(
            arm(
                name,
                w,
                anchor,
                dev,
                out / name,
                data,
                dense,
                pairs,
                random_seed,
                contract,
            )
        )
    comparison = compare(*rows)
    dump(
        out / "summary.json",
        {"contract": contract, "comparison": comparison, "rows": rows},
    )
    lines = [
        "# G0 训练评分对照",
        "",
        f"每组 {steps} 步，种子 {random_seed}，仅比较最后一步。两组使用同一训练顺序和学习率。",
        "旧综合分、变化配对与文字配对越高越好。mse_gain 为复制误差减模型误差，正值表示优于复制。clip_rate 为全局梯度裁剪频率。",
        "主评估复用 stride4 的 search。dense_score 单独复核原始 search。两者共享数据，均不能当作独立测试。",
        "",
        "| 指标 | 对照 | 加入训练分 | 后者减前者 |",
        "|---|---:|---:|---:|",
    ]
    for k, d in comparison["difference"].items():
        lines.append(
            f"| {k} | {comparison['control'][k]:.7f} | {comparison['guided'][k]:.7f} | {d:+.7f} |"
        )
    for row in rows:
        lines += [
            "",
            f"### {row['arm']}",
            "",
            f"严格诊断未通过项 {row['strict_diagnostic']}",
            "",
            "| 步数 | 原综合分 | 变化 | 文字 | 视频误差增益 | 音频误差增益 |",
            "|---:|---:|---:|---:|---:|---:|",
        ]
        for x in row["curve"]:
            lines.append(
                f"| {x['step']} | {x['score']:.7f} | {x['delta']:.7f} | {x['text']:.7f} | {x['video_mse_gain']:+.7f} | {x['audio_mse_gain']:+.7f} |"
            )
    (out / "REPORT.md").write_text("\n".join(lines) + "\n", encoding="utf8")
    with zipfile.ZipFile(
        out.parent / (out.name + "-metrics.zip"), "x", zipfile.ZIP_DEFLATED
    ) as z:
        for p in sorted(out.rglob("*")):
            if (
                p.is_file()
                and not p.is_symlink()
                and p.suffix in {".md", ".json", ".jsonl"}
            ):
                z.write(p, p.relative_to(out))
    return comparison


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("cache", "anchor", "out"):
        p.add_argument("--" + name, type=Path, required=True)
    p.add_argument("--steps", type=int, choices=(24, 8000), default=8000)
    p.add_argument("--seed", type=int, default=43)
    a = p.parse_args()
    out = a.out.resolve()
    if (
        out.exists()
        or a.out.is_symlink()
        or not out.parent.is_dir()
        or (out.parent / (out.name + "-metrics.zip")).exists()
        or any(
            out.is_relative_to(d.resolve()) for d in (ROOT, a.cache, a.anchor.parent)
        )
    ):
        p.error("fresh output outside worktree, cache and anchor required")
    if shutil.disk_usage(out.parent).free < 8 * 2**30:
        p.error("need at least 8 GiB free")
    data, dense = views(inputs(a))
    result = experiment(out, data, dense, a.anchor, device(), a.steps, a.seed)
    print(result["difference"])


if __name__ == "__main__":
    main()
