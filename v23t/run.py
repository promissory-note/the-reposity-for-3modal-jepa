"""One opt-in study, never a runner request or automatic promotion."""

import argparse
import json
import shutil
import zipfile
from dataclasses import asdict
from pathlib import Path

import torch

from v20.common import atomic, digest, dump, load, read, save, seed, sha
from v23.data import inventory, ordered, verify_manifest
from v23.loss import SPACE, TIME
from v23.model import ORDERED
from v23.recovery import Journal, Paused
from v23.run import FixedFit, milestones, online_curve, source_hash
from v228m.evaluate import score
from v228m.guidance import MAX_WEIGHT, WEIGHTS
from v228m.run import CAP, ROOT, coverage, describe, inputs, replay
from v228m.score_study import views
from v228m.train import device, fit, safety

from .data import Matched
from .evaluate import evaluate
from .loss import AUX_T, H10, Step
from .model import ARMS, Model
from .objectives import books


def source():
    return digest(
        [
            source_hash(),
            {
                str(p.relative_to(ROOT)): sha(p)
                for d in ("v23t", "future3")
                for p in sorted((ROOT / d).glob("*.py"))
            },
        ]
    )


def audit(raw, windows, folder):
    inv = inventory(raw)
    data = Matched(windows, inv["records"])
    fixed = FixedFit(data)
    ids = sorted({i for pair in data.pairs for i in pair})
    result = {
        **data.report,
        "memory_fit": coverage(data.archive, ids, 60),
        "memory_search": coverage(data.archive, data.search, 60),
        "fit_diagnostic_windows": len(fixed.ids),
        "summary": inv["summary"],
        "records_hash": digest(inv["records"]),
    }
    folder.mkdir()
    dump(folder / "segments.json", inv["records"])
    dump(folder / "coverage.json", result)
    print(json.dumps(result, indent=2))


def matched(windows, folder, ages):
    info = read(folder / "coverage.json")
    records = read(folder / "segments.json")
    data = Matched(windows, records, ages=ages)
    if digest(records) != info["records_hash"] or any(
        info[k] != v for k, v in data.report.items()
    ):
        raise ValueError("different H10 audit")
    return data


def finish(out, row):
    cfg = row["config"]
    stats = row["stats"]
    lines = [
        f"# V23-T {cfg['arm']}",
        "",
        f"Seed {cfg['seed']}, {stats['steps']} steps, {row['counts']['trainable']:,} trainable.",
        f"Peak reserved {stats['peak_gib']:.3f} GiB, clip rate {stats['clip_rate']:.3f}.",
        "",
    ]
    if cfg["smoke"]:
        lines.append("Smoke only. No quality estimate.")
    else:
        h = row["horizons"]
        lines.extend(
            [
                f"Final V23 search {row['search']['score']:.7f}. Best step {row['best_step']} is diagnostic only.",
                f"Matched windows {h['mse']['n']}. Positive MSE gains favor the model. Choices compare two non-overlapping futures in one video.",
                "",
                "| metric | n | " + " | ".join(f"{t}s" for t in h["seconds"]) + " |",
                "|---|---:|" + "---:|" * len(h["seconds"]),
            ]
        )
        for k, v in h.items():
            if isinstance(v, dict) and "av" in v:
                key = "other" if "other" in v else "av"
                label = k + " (other)" if key == "other" else k
                lines.append(
                    f"| {label} | {v['n']} | "
                    + " | ".join(f"{e:.6f}" for e in v[key])
                    + " |"
                )
        lines.extend(
            [
                "",
                "See result.json for per-modality errors, subject breakdown, replay and path diagnostics.",
                "Search is for development. No guard or validation result.",
            ]
        )
    dump(out / "result.json", row)
    (out / "REPORT.md").write_text("\n".join(lines) + "\n", encoding="utf8")

    def pack(path):
        with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as z:
            for name in (
                "config.json",
                "steps.jsonl",
                "curve.json",
                "result.json",
                "REPORT.md",
            ):
                if (out / name).is_file():
                    z.write(out / name, name)

    atomic(out.parent / (out.name + "-metrics.zip"), pack)


def trial(
    arm,
    steps,
    random_seed,
    anchor,
    data,
    dev,
    out,
    *,
    small=False,
    smoke=False,
    resume=False,
    pause_at=None,
):
    plan = ARMS[arm]
    seed(random_seed)
    if dev.type == "cuda":
        torch.cuda.reset_peak_memory_stats(dev)
    period = len(data.pairs)
    checks = milestones(steps, period)
    if pause_at is not None and (
        smoke or resume or pause_at not in checks or pause_at >= steps
    ):
        raise ValueError("pause only at an intermediate checkpoint of a new study")
    in_order = plan.memory in ORDERED
    pairs = (
        ordered(data, random_seed, steps)
        if in_order
        else list(data.schedule(random_seed, steps))
    )
    cfg = {
        "arm": arm,
        "plan": asdict(plan),
        "epoch_steps": period,
        "checks": sorted(checks),
        "steps": steps,
        "seed": random_seed,
        "smoke": smoke,
        "small": small,
        "torch": str(torch.__version__),
        "device": str(dev),
        "source": source(),
        "cache": data.key,
        "anchor": sha(anchor),
        "pair_hash": digest(pairs),
        "order": "video" if in_order else "shuffled",
        "coverage": data.report,
        "time": H10 if plan.far else TIME["ramp"],
        "space": SPACE,
        "aux": AUX_T,
        "guide": WEIGHTS,
        "max_guide": MAX_WEIGHT,
        "continual": False,
    }
    if smoke:
        out.mkdir()
        dump(out / "config.json", cfg)
        journal = None
    else:
        journal = Journal(out, cfg, dev, resume)
        journal.pause_at = pause_at
        journal.interval = 800
    model = Model(arm, load(anchor), small=small).to(dev)
    fixed = FixedFit(data)
    fn = Step(steps, books(data, dev) if plan.code else None)

    @torch.no_grad()
    def observe(net, step):
        search = score(net, data, dev, CAP)
        point = describe(net, search, step)
        train = score(net, fixed, dev, len(fixed.ids))
        h = evaluate(net, data, dev, details=False)
        point.update(
            fit=train["score"],
            fit_target=train["target"],
            search_target=search["target"],
            epoch=step / period,
            matched_mse=h["mse"],
            copy_gain=h["copy_gain"],
        )
        journal.observe(net, point, search)
        print(point, flush=True)
        return search

    stats = fit(
        model,
        data,
        dev,
        out,
        pairs,
        random_seed,
        None if smoke else observe,
        guide=0.0,
        checks=checks,
        journal=journal,
        step_loss=fn,
    )
    stats.update(prefix_resets=fn.carry.resets, clip_rate=stats["clipped"] / steps)
    row = {"config": cfg, "counts": model.counts(), "stats": stats}
    model.eval()
    if not smoke:
        save(out / "model.pt", model.state_dict())
        online_curve(out, journal.curve)
        best = max(journal.curve, key=lambda r: r["score"])
        row.update(
            sha=sha(out / "model.pt"),
            search=journal.final,
            best_step=best["step"],
            best_sha=journal.best_sha,
            best_score=best["score"],
            horizons=evaluate(model, data, dev),
            replay=replay(model, data, data.search, dev),
        )
    stats["peak_gib"] = max(stats["peak_gib"], safety(dev))
    finish(out, row)
    return row


def restore(folder, dev, *, best=False):
    row = read(folder / "result.json")
    cfg = row["config"]
    path = folder / ("best.pt" if best else "model.pt")
    if (
        cfg["smoke"]
        or cfg["source"] != source()
        or sha(path) != row["best_sha" if best else "sha"]
    ):
        raise ValueError("incompatible study")
    net = Model(cfg["arm"], small=cfg["small"])
    net.load_state_dict(load(path), strict=True)
    return net.to(dev).eval()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("task", choices=("count", "audit", "smoke", "study", "resume"))
    p.add_argument("--arm", choices=ARMS)
    for k in ("anchor", "cache", "audit23", "audit", "out"):
        p.add_argument("--" + k, type=Path)
    budget = p.add_mutually_exclusive_group()
    budget.add_argument("--steps", type=int, choices=(800, 2000, 4000, 8000, 40000))
    budget.add_argument("--epochs", type=int, choices=range(1, 6))
    p.add_argument("--pause-at", type=int)
    p.add_argument("--seed", type=int, default=43)
    a = p.parse_args()
    if a.task == "count":
        with torch.device("meta"):
            print(json.dumps({k: Model(k).counts() for k in ARMS}, indent=2))
        return
    if not all((a.out, a.cache, a.anchor, a.audit23)):
        p.error("missing audit, inputs or output")
    out = a.out.resolve()
    resume = a.task == "resume"
    smoke = a.task == "smoke"
    protected = [ROOT, a.cache, a.anchor.parent, a.audit23]
    if a.task != "audit":
        if not a.audit:
            p.error("H10 audit required")
        protected.append(a.audit)
    if (
        out.exists() != resume
        or a.out.is_symlink()
        or not out.parent.is_dir()
        or (out.parent / (out.name + "-metrics.zip")).exists()
        or any(out.is_relative_to(base.resolve()) for base in protected)
    ):
        p.error("need separate output outside inputs and repository, no completed zip")
    if resume:
        if (
            not (out / "recover.pt").is_file()
            or a.arm
            or a.steps
            or a.epochs
            or a.pause_at
        ):
            p.error("resume only from original run config")
        cfg = read(out / "config.json")
        a.arm, a.steps, a.seed = cfg["arm"], cfg["steps"], cfg["seed"]
    if a.task != "audit" and not a.arm:
        p.error("select one arm")
    raw = inputs(a)
    windows, _ = views(raw)
    verify_manifest(windows, a.audit23)
    if a.task == "audit":
        audit(raw, windows, out)
        return
    if (
        shutil.disk_usage(out.parent).free
        < (1 if smoke else 12 if resume else 18) * 2**30
    ):
        p.error("insufficient free disk space")
    data = matched(windows, a.audit, ARMS[a.arm].text)
    steps = (
        24 if smoke else (len(data.pairs) * a.epochs if a.epochs else a.steps or 800)
    )
    trial(
        a.arm,
        steps,
        a.seed,
        a.anchor,
        data,
        device(),
        out,
        smoke=smoke,
        resume=resume,
        pause_at=a.pause_at,
    )


if __name__ == "__main__":
    try:
        main()
    except Paused as stop:
        print(f"Paused after {stop} updates. Resume from recover.pt.", flush=True)
