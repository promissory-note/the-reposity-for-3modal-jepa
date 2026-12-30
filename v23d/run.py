"""Manual D1. Freeze the T0 contract and measure both milestones inside one run."""

import argparse
import json
import math
import shutil
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

import torch

from scripts.v23t_compare import validate
from v20.common import atomic, digest, dump, load, read, save, seed, sha
from v23.data import verify_manifest
from v23.recovery import Journal
from v23.run import FixedFit, online_curve
from v23s.frozen import design
from v23s.frozen import evaluate as motion
from v23t.evaluate import evaluate
from v23t.model import Model
from v23t.run import matched, source
from v228m.evaluate import score
from v228m.run import CAP, ROOT, describe, inputs, replay
from v228m.score_study import views
from v228m.train import device, fit, safety

from .audit import audit, require
from .loss import FLOOR, WEIGHT, DynamicStep
from .report import D0_HASH, baseline, compare


def fingerprint():
    return digest(
        [
            source(),
            {
                str(p.relative_to(ROOT)): sha(p)
                for d in ("v23d", "v23s", "v23r")
                for p in sorted((ROOT / d).glob("*.py"))
            },
        ]
    )


@torch.no_grad()
def frozen(net, data, dev):
    require(not net.training, "eval mode required")
    params = [p for p in net.parameters() if p.requires_grad]
    try:
        net.requires_grad_(False)
        return motion(net, data, dev, gate=None)
    finally:
        for p in params:
            p.requires_grad_(True)


def archive(out, row, report):
    dump(out / "result.json", row)
    (out / "REPORT.md").write_text(report, encoding="utf8")

    def pack(path):
        with ZipFile(path, "w", ZIP_DEFLATED) as z:
            for name in (
                "config.json",
                "curve.json",
                "result.json",
                "steps.jsonl",
                "REPORT.md",
            ):
                z.write(out / name, name)

    atomic(out.parent / (out.name + "-metrics.zip"), pack)
    validate(out)


def verify(out):
    validate(out)
    ref, base, initial = baseline()
    row = read(out / "result.json")
    cfg = row["config"]
    require(
        cfg["source"] == fingerprint()
        and cfg["arm"] == "d1"
        and not cfg["small"]
        and cfg["motion_weight"] == WEIGHT
        and cfg["energy_floor"] == FLOOR
        and cfg["parent_config"] == digest(ref["config"])
        and cfg["d0_files"] == D0_HASH
        and all(
            cfg[k] == v for k, v in ref["config"].items() if k not in ("arm", "source")
        ),
        "wrong D1 contract",
    )
    require(
        sha(out / "model.pt") == row["sha"] and sha(out / "best.pt") == row["best_sha"],
        "changed weights",
    )
    with (out / "steps.jsonl").open() as stream:
        for n, line in enumerate(stream, 1):
            log = json.loads(line)
            if n == 1:
                require(
                    math.isclose(log["d0_loss"], initial["loss"], rel_tol=1e-4),
                    "D0 first loss differs",
                )
            require(
                math.isclose(
                    log["loss"], log["d0_loss"] + log["c_motion"], rel_tol=1e-6
                )
                and log["c_motion"] >= 0
                and math.isclose(
                    log["c_motion"],
                    WEIGHT * (log["dyn_video"] + log["dyn_audio"]) / 2,
                    rel_tol=1e-6,
                ),
                "lost dynamic term",
            )
    report, checks = compare(ref, base, row, read(out / "curve.json"))
    require(
        checks == row["screen"]
        and (out / "REPORT.md").read_text(encoding="utf8") == report,
        "different comparison",
    )
    print("Verified D1 against D0", checks)


def restore(out, dev, *, best=False):
    """Read the local D1 weights for frozen diagnostics. Default to the final step."""
    verify(out)
    net = Model("t0")
    net.load_state_dict(load(out / ("best.pt" if best else "model.pt")), strict=True)
    return net.to(dev).eval().requires_grad_(False)


def trial(
    data,
    pairs,
    anchor,
    out,
    dev,
    cfg,
    ref,
    base,
    initial,
    *,
    resume=False,
    pause_at=None,
):
    seed(cfg["seed"])
    if dev.type == "cuda":
        torch.cuda.reset_peak_memory_stats(dev)
    journal = Journal(out, cfg, dev, resume)
    journal.interval = 800
    journal.pause_at = pause_at
    net = Model("t0", load(anchor), small=cfg["small"]).to(dev)
    require(net.counts() == ref["counts"], "parameter count changed")
    fixed = FixedFit(data)
    fn = DynamicStep(len(pairs), cfg["audit"]["energy_va"])

    @torch.no_grad()
    def observe(model, step):
        search = score(model, data, dev, CAP)
        point = describe(model, search, step)
        train = score(model, fixed, dev, len(fixed.ids))
        h = evaluate(model, data, dev, details=False)
        diagnostic = frozen(model, data, dev)
        expected = next(p for p in base if p["step"] == step)
        require(
            expected["motion"]["design"] == diagnostic["design"]
            and expected["search_target"] == search["target"]
            and expected["fit_target"] == train["target"],
            "unmatched checkpoint evaluation",
        )
        point.update(
            fit=train["score"],
            fit_target=train["target"],
            search_target=search["target"],
            epoch=step / len(data.pairs),
            matched_mse=h["mse"],
            copy_gain=h["copy_gain"],
            motion=diagnostic,
        )
        journal.observe(model, point, search)
        print("D1", step, point["score"], point["matched_mse"]["av"])
        return search

    def update(net, data, ids, x, y, step):
        loss, terms = fn(net, data, ids, x, y, step)
        if step == 1:
            require(
                math.isclose(float(terms["d0_loss"]), initial["loss"], rel_tol=1e-4),
                "unmatched initial T0 loss; check seed, versions and schedule",
            )
        return loss, terms

    # fit and recovery use the same Carry object as the loss.
    update.carry = fn.carry
    stats = fit(
        net,
        data,
        dev,
        out,
        pairs,
        cfg["seed"],
        observe,
        guide=0.0,
        checks=set(cfg["checks"]),
        journal=journal,
        step_loss=update,
    )
    stats.update(prefix_resets=fn.carry.resets, clip_rate=stats["clipped"] / len(pairs))
    net.eval()
    save(out / "model.pt", net.state_dict())
    online_curve(out, journal.curve)
    best = max(journal.curve, key=lambda p: p["score"])
    row = {
        "config": cfg,
        "counts": net.counts(),
        "stats": stats,
        "search": journal.final,
        "best_step": best["step"],
        "best_score": best["score"],
        "best_sha": journal.best_sha,
        "sha": sha(out / "model.pt"),
        "horizons": evaluate(net, data, dev),
        "replay": replay(net, data, data.search, dev),
    }
    stats["peak_gib"] = max(stats["peak_gib"], safety(dev))
    report, row["screen"] = compare(ref, base, row, journal.curve)
    archive(out, row, report)
    print(report)
    return row


def prepare(a):
    ref, base, initial = baseline()
    old = ref["config"]
    require(
        source() == old["source"] and str(torch.__version__) == old["torch"],
        "use the original T0 source and PyTorch",
    )
    windows, _ = views(inputs(a))
    verify_manifest(windows, a.audit23)
    data = matched(windows, a.audit, False)
    pairs = list(data.schedule(43, 2000))
    require(
        sha(a.anchor) == old["anchor"]
        and data.report == old["coverage"]
        and digest(pairs) == old["pair_hash"]
        and design(data)[1] == base[0]["motion"]["design"],
        "not the published D0 schedule, split or anchor",
    )
    info = audit(data, pairs, a.inventory)
    print("Fit checks", info, flush=True)
    cfg = {
        **old,
        "arm": "d1",
        "parent_config": digest(old),
        "d0_files": D0_HASH,
        "source": fingerprint(),
        "motion_weight": WEIGHT,
        "energy_floor": FLOOR,
        "audit": info,
    }
    return data, pairs, cfg, ref, base, initial


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("task", choices=("audit", "study", "resume", "verify"))
    for arg in ("cache", "anchor", "audit", "audit23", "inventory", "out"):
        p.add_argument("--" + arg, type=Path)
    a = p.parse_args()
    if a.task == "verify":
        require(a.out is not None, "missing output")
        verify(a.out)
        return
    require(all([a.cache, a.anchor, a.audit, a.audit23]), "need original inputs")
    data, pairs, cfg, ref, base, initial = prepare(a)
    if a.task == "audit":
        return
    resume = a.task == "resume"
    require(a.out is not None and not a.out.is_symlink(), "need external output")
    out = a.out.resolve()
    protected = [ROOT, a.cache, a.anchor.parent, a.audit, a.audit23] + (
        [a.inventory] if a.inventory else []
    )
    require(
        out.parent.is_dir()
        and not any(out.is_relative_to(k.resolve()) for k in protected)
        and out.exists() == resume
        and not (out.parent / (out.name + "-metrics.zip")).exists(),
        "need fresh output outside repository, inputs and earlier results",
    )
    if resume:
        require(
            (out / "recover.pt").is_file() and read(out / "config.json") == cfg,
            "not this D1 run",
        )
    require(
        shutil.disk_usage(out.parent).free >= (12 if resume else 18) * 2**30,
        "insufficient free space",
    )
    dev = device()
    require(str(dev) == cfg["device"], "different device")
    trial(data, pairs, a.anchor, out, dev, cfg, ref, base, initial, resume=resume)
    verify(out)


if __name__ == "__main__":
    main()
