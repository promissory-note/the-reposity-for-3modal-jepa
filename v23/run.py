"""One prespecified V23 arm at a time. Evaluation never influences optimizer steps."""

import argparse
import json
import shutil
import zipfile
from pathlib import Path

import torch

from v20.common import atomic, digest, dump, load, read, save, seed, sha
from v20.world import unit
from v228m.evaluate import score, text_test
from v228m.guidance import MAX_WEIGHT, WEIGHTS
from v228m.run import CAP, ROOT, describe, inputs, replay, source
from v228m.score_study import views
from v228m.train import device, fit, safety

from .data import ordered, verify_manifest
from .loss import AUX, SPACE, TIME, Step, diversity
from .model import ORDERED, STAGES, Forecast
from .monitor import PROBES
from .recovery import Journal, Paused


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


class FixedFit:
    """Same scoring formula on an immutable diagnostic slice. Never select on it."""

    def __init__(self, data):
        self.data = data
        groups = {}
        for i, r in enumerate(data.rows):
            if r["fold"] == "fit":
                groups.setdefault(r["video_id"], []).append(i)
        self.ids = []
        text_pair = None
        covered = False
        candidates = []
        for key in sorted(groups):
            ordered_ids = sorted(groups[key], key=data.time)
            first, last = ordered_ids[0], ordered_ids[-1]
            if data.time(last) - data.time(first) >= 5:
                self.ids.extend([first, last])
                candidates.extend(ordered_ids)
                onsets = [i for i in ordered_ids if data.rows[i]["onset_ids"]]
                if onsets and data.time(onsets[-1]) - data.time(onsets[0]) >= 5:
                    if text_pair is None:
                        text_pair = [onsets[0], onsets[-1]]
                    covered |= (first, last) == (onsets[0], onsets[-1])

        # The legacy metric needs two captioned histories plus a within-video
        # target pair. Check at preflight, not after the first 800 updates.
        if text_pair is None:
            raise ValueError("fit diagnostics need same-video text targets 5s apart")
        chosen = set(self.ids)
        if not covered:
            chosen.update(text_pair)

        def has_history(i):
            row = data.rows[i]
            return bool(row["past_ids"]) or row.get("carry_id") is not None

        missing = 2 - sum(has_history(i) for i in chosen)
        for i in candidates:
            if missing <= 0:
                break
            if i not in chosen and has_history(i):
                chosen.add(i)
                missing -= 1
        if missing > 0:
            raise ValueError("fit diagnostics need two captioned histories")
        self.ids = [i for i in candidates if i in chosen]

    def evaluation(self, fold, cap):
        if fold != "search":
            raise ValueError("fixed fit view only")
        return self.ids

    def __getattr__(self, key):
        return getattr(self.data, key)


def milestones(steps, period):
    return (
        {800, 2000, 4000, steps}
        | set(range(8000, steps + 1, 4000))
        | set(range(period, steps + 1, period))
    ) & set(range(1, steps + 1))


def online_curve(out, points):
    # Stream rather than loading a multi-epoch JSONL into memory.
    with (out / "steps.jsonl").open(encoding="utf8") as f:
        step = 0
        for point in points:
            loss = clipped = eligible = admitted = 0.0
            start = step
            while step < point["step"]:
                r = json.loads(next(f))
                step += 1
                if step != r["step"]:
                    raise ValueError("missing step")
                loss += r["loss"]
                clipped += r["grad"] > 1
                eligible += r.get("text_pairs", 0)
                admitted += r.get("text_used", 0)
            point.update(
                mean_online_loss=loss / (step - start),
                clip_rate=clipped / (step - start),
                text_pairs=eligible,
                text_used=admitted,
            )
    dump(out / "curve.json", points)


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
    period = len(data.pairs)
    checks = milestones(steps, period)
    if pause_at is not None and (
        resume or smoke or pause_at not in checks or pause_at >= steps
    ):
        raise ValueError("pause at an intermediate evaluation in a fresh study")
    if smoke and resume:
        raise ValueError("smoke is not resumable")
    config = {
        "epoch_steps": period,
        "checks": sorted(checks),
        "device": str(dev),
        "torch": str(torch.__version__),
        "small": small,
        "probe_params": PROBES,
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
    if smoke:
        out.mkdir()
        dump(out / "config.json", config)
        journal = None
    else:
        journal = Journal(out, config, dev, resume)
        journal.pause_at = pause_at
    model = Forecast(arm, load(anchor), small=small).to(dev)
    fixed = FixedFit(data)

    @torch.no_grad()
    def observe(net, step):
        m = score(net, data, dev, CAP)
        point = describe(net, m, step)
        training = score(net, fixed, dev, len(fixed.ids))
        point.update(
            epoch=step / period,
            fit=training["score"],
            fit_n=len(fixed.ids),
            fit_target=training["target"],
            search_n=m["windows"],
            search_target=m["target"],
            fit_av_mse=[training[k]["mse"] for k in ("video", "audio")],
            search_av_mse=[m[k]["mse"] for k in ("video", "audio")],
        )
        journal.observe(net, point, m)
        print(point, flush=True)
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
        checks=checks,
        journal=journal,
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
        row["search"] = journal.final
        online_curve(out, journal.curve)
        best = max(journal.curve, key=lambda p: p["score"])
        row.update(
            best_step=best["step"], best_score=best["score"], best_sha=journal.best_sha
        )
        row["text_test"] = text_test(model, data, dev, CAP)
        lines.extend(
            [
                "",
                f"Best search {best['score']:.7f} at {best['step']} (best.pt). Final diagnostics use model.pt.",
                "",
                "| step | epoch | fit subset | search | mean training loss | clip fraction |",
                "|---:|---:|---:|---:|---:|---:|",
            ]
        )
        for p in journal.curve:
            lines.append(
                f"| {p['step']} | {p['epoch']:.3f} | {p['fit']:.6f} | {p['score']:.6f} | {p['mean_online_loss']:.6f} | {p['clip_rate']:.3f} |"
            )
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
    return row


def restore(folder, dev, *, small=False, best=False):
    r = read(folder / "result.json")
    path = folder / ("best.pt" if best else "model.pt")
    if (
        r["config"]["source"] != source_hash()
        or sha(path) != r["best_sha" if best else "sha"]
    ):
        raise ValueError("incompatible checkpoint")
    net = Forecast(r["config"]["arm"], small=small)
    net.load_state_dict(load(path), strict=True)
    return net.to(dev).eval()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("task", choices=("count", "smoke", "study"))
    p.add_argument("--arm", choices=list(STAGES))
    for field in ("anchor", "cache", "out", "audit"):
        p.add_argument("--" + field, type=Path)
    budget = p.add_mutually_exclusive_group()
    budget.add_argument("--steps", type=int, choices=(800, 2000, 4000, 8000, 40067))
    budget.add_argument("--epochs", type=int, choices=range(1, 6))
    p.add_argument("--resume", action="store_true")
    p.add_argument("--seed", type=int)
    p.add_argument("--pause-at", type=int)
    a = p.parse_args()
    if a.task == "count":
        with torch.device("meta"):
            print(
                json.dumps({name: Forecast(name).counts() for name in STAGES}, indent=2)
            )
        return
    if a.resume and a.out:
        cfg = read(a.out / "config.json")
        if a.arm is None:
            a.arm = cfg["arm"]
        if a.seed is None:
            a.seed = cfg["seed"]
        if a.steps is None and a.epochs is None:
            a.steps = cfg["steps"]
    if a.seed is None:
        a.seed = 43
    if not all((a.arm, a.cache, a.audit, a.anchor, a.out)):
        p.error("arm, cache, audit, anchor and out required")
    if a.resume and (a.task != "study" or not (a.out / "recover.pt").is_file()):
        p.error("resume requires study and an existing recovery file")
    out = a.out.resolve()
    if (
        (out.exists() and not a.resume)
        or a.out.is_symlink()
        or not out.parent.is_dir()
        or (out.parent / (out.name + "-metrics.zip")).exists()
        or any(
            out.is_relative_to(k.resolve())
            for k in (ROOT, a.anchor.parent, a.cache, a.audit)
        )
    ):
        p.error(
            "need separate run directory outside repository and inputs, without completed zip"
        )
    if (
        shutil.disk_usage(out.parent).free
        < (1 if a.task == "smoke" else (8 if a.resume else 16)) * 2**30
    ):
        p.error("insufficient free space")
    raw = inputs(a)
    data, _ = views(raw)
    verify_manifest(data, a.audit)
    smoke = a.task == "smoke"
    trial(
        a.arm,
        24 if smoke else (len(data.pairs) * a.epochs if a.epochs else a.steps or 800),
        a.seed,
        a.anchor,
        data,
        device(),
        out,
        smoke=smoke,
        resume=a.resume,
        pause_at=a.pause_at,
    )


if __name__ == "__main__":
    try:
        main()
    except Paused as stop:
        print(
            f"Paused after step {stop} with recover.pt. Run resume in this OUT.",
            flush=True,
        )
