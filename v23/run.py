"""One prespecified V23 arm at a time. Evaluation never influences optimizer steps."""

import argparse
import json
import shutil
import zipfile
from pathlib import Path

import torch

from v20.common import digest, dump, load, read, save, seed, sha
from v20.world import unit
from v228m.evaluate import score
from v228m.guidance import MAX_WEIGHT, WEIGHTS
from v228m.run import CAP, ROOT, describe, inputs, replay, source
from v228m.score_study import views
from v228m.train import device, fit, safety

from .data import ordered, verify_manifest
from .loss import AUX, SPACE, TIME, Step, diversity
from .model import ORDERED, STAGES, Forecast


def errors(out, y, copy=False):
    p = out["base" if copy else "pred"]
    return torch.stack(
        [
            (p[i].float() - unit(y[i]))
            .square()
            .mean(-1)
            .reshape(len(y[3]), 4, 4)
            .mean(-1)
            for i in (0, 1)
        ],
        -1,
    )


@torch.no_grad()
def horizons(net, data, dev):
    ids = data.evaluation("search", CAP)
    acc = {}
    stats = []

    def collect(name, x):
        acc.setdefault(name, []).append(x.cpu())

    for start in range(0, len(ids), 4):
        x, y = data.batch(ids[start : start + 4], dev)
        full = net(x)
        baseline = errors(full, y)
        collect("mse", baseline)
        collect("copy_gain", errors(full, y, True) - baseline)
        if STAGES[net.arm]:
            s = full["memory"]["state"]
            for k in range(len(s.used)):
                if s.used[k].sum() >= 2:
                    one = s._replace(used=s.used[k : k + 1], slots=s.slots[k : k + 1])
                    stats.append([int(one.used.sum()), float(diversity(one)[1])])
        n = x[-1].lengths
        for key, alt, valid in (
            ("memory_gain", net(x, ablate="memory"), n > 0),
            ("order_gain", net((*x[:-1], x[-1].shuffled(23 + start))), n > 1),
            ("over16_gain", net((*x[:-1], x[-1].tail(12))), n > 12),
        ):
            collect(key, (errors(alt, y) - baseline)[valid])
        for m, name in enumerate(("video", "audio", "text")):
            present = x[3][:, :, m].any(1) | x[-1].live[:, :, m].any(1)
            collect(name + "_gain", (errors(net(x, drop=m), y) - baseline)[present])
    result = {}
    for k, chunks in acc.items():
        a = torch.cat(chunks)
        result[k] = {"n": len(a)}
        if len(a):
            result[k].update(
                av=a.mean((0, 2)).tolist(),
                video=a[:, :, 0].mean(0).tolist(),
                audio=a[:, :, 1].mean(0).tolist(),
            )
    if stats:
        used, sim = torch.tensor(stats).mean(0).tolist()
        result["occupied"] = {"n": len(stats), "count": used, "cosine": sim}
    return result


def source_hash():
    return digest(
        [source(), {p.name: sha(p) for p in sorted(Path(__file__).parent.glob("*.py"))}]
    )


def trial(arm, steps, random_seed, anchor, data, dev, out, *, small=False, smoke=False):
    seed(random_seed)
    if dev.type == "cuda":
        torch.cuda.reset_peak_memory_stats(dev)
    pairs = (
        ordered(data, random_seed, steps)
        if arm in ORDERED
        else list(data.schedule(random_seed, steps))
    )
    if len(pairs) != steps:
        raise ValueError("short schedule")
    config = {
        "arm": arm,
        "steps": steps,
        "seed": random_seed,
        "smoke": smoke,
        "source": source_hash(),
        "cache": data.key,
        "anchor": sha(anchor),
        "order": "video" if arm in ORDERED else "shuffled",
        "pair_hash": digest(pairs),
        "horizon": 64,
        "stride": 4,
        "time": None
        if arm in ("a0", "score")
        else "curriculum"
        if arm == "curriculum"
        else TIME.get(arm, TIME["ramp"]),
        "space": SPACE,
        "aux": AUX,
        "guide": WEIGHTS,
        "max_guide": MAX_WEIGHT,
    }
    out.mkdir()
    dump(out / "config.json", config)
    model = Forecast(arm, load(anchor), small=small).to(dev)
    checkpoints = []

    @torch.no_grad()
    def observe(net, step):
        m = score(net, data, dev, CAP)
        checkpoints.append(describe(net, m, step))
        dump(out / "curve.json", checkpoints)
        print(checkpoints[-1], flush=True)
        return m

    fn = Step(steps)
    stats = fit(
        model,
        data,
        dev,
        out,
        pairs,
        random_seed,
        None if smoke else observe,
        guide=0.0,
        checks={800, 2000, 4000, 8000},
        step_loss=fn,
    )
    stats["prefix_resets"] = fn.carry.resets
    stats["clip_rate"] = stats["clipped"] / steps
    model.eval()
    row = {"config": config, "counts": model.counts(), "stats": stats}
    lines = [
        f"# V23 {arm}",
        "",
        f"{steps} steps, seed {random_seed}, trainable {model.counts()['trainable']:,}.",
    ]
    if smoke:
        lines.append("Smoke only. No selection, checkpoint or claims about quality.")
    else:
        save(out / "model.pt", model.state_dict())
        row["sha"] = sha(out / "model.pt")
        row["search"] = observe(model, steps)
        row["horizon_metrics"] = horizons(model, data, dev)
        row["replay"] = replay(model, data, data.evaluation("search", CAP), dev)
        h = row["horizon_metrics"]
        lines.extend(
            [
                "",
                f"Search score {row['search']['score']:.7f}. Same 64 s evaluation for every arm. Positive gain = lower error with the intact model.",
                "",
                "| AV metric | windows | 0–1s | 1–2s | 2–3s | 3–4s |",
                "|---|---:|---:|---:|---:|---:|",
            ]
        )
        for k, v in h.items():
            if "av" in v:
                lines.append(
                    f"| {k} | {v['n']} | "
                    + " | ".join(f"{a:.7f}" for a in v["av"])
                    + " |"
                )
        lines.append(
            f"\nMax replay history {row['replay']['max_archived_seconds']} s. See result.json for paired, bounded minus continuous errors."
        )
    stats["peak_gib"] = max(stats["peak_gib"], safety(dev))
    lines.append(
        f"\nClip rate {stats['clip_rate']:.4f}, peak reserved {stats['peak_gib']:.3f} GiB."
    )
    dump(out / "result.json", row)
    (out / "REPORT.md").write_text("\n".join(lines) + "\n", encoding="utf8")
    with zipfile.ZipFile(
        out.parent / (out.name + "-metrics.zip"), "x", zipfile.ZIP_DEFLATED
    ) as z:
        for name in (
            "config.json",
            "steps.jsonl",
            "curve.json",
            "result.json",
            "REPORT.md",
        ):
            if (out / name).is_file():
                z.write(out / name, name)
    return row


def restore(folder, dev, *, small=False):
    r = read(folder / "result.json")
    if r["config"]["source"] != source_hash() or sha(folder / "model.pt") != r["sha"]:
        raise ValueError("incompatible checkpoint")
    net = Forecast(r["config"]["arm"], small=small)
    net.load_state_dict(load(folder / "model.pt"), strict=True)
    return net.to(dev).eval()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("task", choices=("count", "smoke", "study"))
    p.add_argument("--arm", choices=list(STAGES))
    for field in ("anchor", "cache", "out", "audit"):
        p.add_argument("--" + field, type=Path)
    p.add_argument(
        "--steps", type=int, choices=(800, 2000, 4000, 8000, 40067), default=800
    )
    p.add_argument("--seed", type=int, default=43)
    a = p.parse_args()
    if a.task == "count":
        with torch.device("meta"):
            print(
                json.dumps({name: Forecast(name).counts() for name in STAGES}, indent=2)
            )
        return
    if not all((a.arm, a.cache, a.audit, a.anchor, a.out)):
        p.error("arm, cache, audit, anchor and out required")
    out = a.out.resolve()
    if (
        out.exists()
        or a.out.is_symlink()
        or not out.parent.is_dir()
        or (out.parent / (out.name + "-metrics.zip")).exists()
        or any(
            out.is_relative_to(k.resolve())
            for k in (ROOT, a.anchor.parent, a.cache, a.audit)
        )
    ):
        p.error("need new output outside repository and inputs")
    if shutil.disk_usage(out.parent).free < (1 if a.task == "smoke" else 4) * 2**30:
        p.error("insufficient free space")
    raw = inputs(a)
    data, _ = views(raw)
    verify_manifest(data, a.audit)
    smoke = a.task == "smoke"
    trial(
        a.arm,
        24 if smoke else a.steps,
        a.seed,
        a.anchor,
        data,
        device(),
        out,
        smoke=smoke,
    )


if __name__ == "__main__":
    main()
