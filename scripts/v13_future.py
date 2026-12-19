"""Four-step latent forecasting. Compare alternatives from the same recording context."""

import argparse
import gzip
import json
from dataclasses import asdict, replace
from pathlib import Path
from statistics import mean

import torch
from torch.nn import functional as F
from v9_audit import MANIFEST

from tav_jepa.models.recovery import LIMIT, correct
from tav_jepa.models.v13_memory import Circuit, FutureReader, budget, evidence
from tav_jepa.recovery_forecast import load_calibration, restore_adapter
from tav_jepa.training.checkpoint import file_sha256
from tav_jepa.training.event_study import (
    avg,
    calibrate,
    delta_mask,
    forward,
    masked_mean,
    mean_people,
)
from tav_jepa.training.recovery import load_views, predict, rank_pair, subset


def matrices(d):
    same = d["group"][:, None] == d["group"][None, :]
    if "time" not in d:
        # Six distinct recordings for one actor and emotion.
        return same & ~torch.eye(len(same), device=same.device, dtype=torch.bool)
    return same & ((d["time"][:, None] - d["time"][None, :]).abs() >= 5)


def centered_cos(x, y):
    return F.normalize(x.flatten(1), dim=-1) @ F.normalize(y.flatten(1), dim=-1).T


@torch.no_grad()
def dataset(cache, adapter, manifest):
    splits, meta, proto = load_views(cache)
    b = torch.load(adapter, weights_only=True, map_location="cpu")
    if b["meta"] != meta or meta["mode"] not in ("media", "crema"):
        raise ValueError("need matching AV or media run")
    net = restore_adapter(b)
    with gzip.open(cache, "rb") as f:
        records = torch.load(f, map_location="cpu", weights_only=True)["records"]
    if meta["mode"] == "crema":
        groups = [(person, name.split("_")[2]) for name, person, *_ in records]
        times = None
        if any(groups.count(k) != 6 for k in set(groups)):
            raise ValueError("expected complete takes")
    else:
        if file_sha256(manifest) != meta["manifest"]:
            raise ValueError("manifest mismatch")
        rows = {
            r["sample_id"]: r
            for r in map(json.loads, manifest.read_text().splitlines())
        }
        groups = [
            (person, rows[name]["extra"]["video_id"]) for name, person, *_ in records
        ]
        times = [rows[name]["future_start"] for name, *_ in records]
    ids = {g: i for i, g in enumerate(sorted(set(groups)))}
    for k, d in splits.items():
        if not d["z_ok"].all():
            raise ValueError("cannot rank incomplete latent trajectories")
        inputs = evidence(
            net, d["x"], d["available"], d["base"], d["past"], d["present"]
        )
        splits[k] = {
            **inputs,
            "truth": d["obs"][:, :, 32:],
            "ok": d["ok"][:, :, 1:] & d["present"][:, None, 1:],
            "actor": d["actor"],
            "group": torch.tensor([ids[groups[i]] for i in d["id"]]),
            **(
                {"time": torch.tensor([times[i] for i in d["id"]])}
                if times is not None
                else {}
            ),
            "y": F.normalize(d["z"], dim=-1),
            "original": predict(net, d)["z"],
        }
    return splits, meta, net, proto.numel() if proto is not None else 0


def train(d, circuit, seed, arch=None):
    torch.manual_seed(seed)
    net = FutureReader(circuit, arch=arch)
    opt = torch.optim.AdamW(net.parameters(), lr=0.003, weight_decay=0.01)
    net.center.copy_(d["y"].mean(0))
    calibrate(net, d)
    groups = d["group"].unique()
    for _ in range(12):
        for sub in groups[torch.randperm(len(groups))].split(7):
            b = subset(d, torch.isin(d["group"], sub))
            out = forward(net, b)
            p, y = out["prediction"], b["y"]
            sim = centered_cos(p - p.mean(0), y - net.center)
            relative = (sim - sim.diagonal()[:, None]) / 0.1
            ranking = masked_mean(F.softplus(relative), matrices(b))
            loss = (p - y).square().sum(-1).mean() * 8 + circuit.contrast * ranking
            if circuit.dynamics:
                target = (b["truth"] - b["past"][:, None]) / net.scale
                delta = out["delta"] / net.scale
                mask = delta_mask(b)
                loss = loss + 0.25 * masked_mean(
                    F.smooth_l1_loss(delta, target, reduction="none"), mask
                )
                slope = F.smooth_l1_loss(
                    delta.diff(dim=1), target.diff(dim=1), reduction="none"
                )
                loss = loss + 0.1 * masked_mean(slope, mask[:, 1:] & mask[:, :-1])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(
                net.parameters(), 1.0, error_if_nonfinite=True
            )
            opt.step()
    net.eval()
    with torch.no_grad():
        net.predicted_center.copy_(forward(net, d)["prediction"].mean(0))
    return net


def compare(p, y, p0, y0, d):
    mask = matrices(d)

    def score(sim):
        gap = sim.diag()[:, None] - sim
        hit = (gap > 0).double() + 0.5 * (gap == 0).double()
        win = (hit * mask).sum(1) / mask.sum(1).clamp_min(1)
        people = mean_people(win, mask.any(1), d["actor"])
        # For fixed-size groups, count wins before division, so exact ties
        # cannot fail the gate due to a different order of float reductions.
        for actor in d["actor"].unique():
            rows = (d["actor"] == actor) & mask.any(1)
            if rows.any() and mask[rows].sum(1).unique().numel() == 1:
                people[str(int(actor))] = float(
                    (hit[rows] * mask[rows]).sum() / mask[rows].sum()
                )
        if not people:
            raise ValueError("no matched futures")
        first = (gap.masked_fill(~mask, float("inf")).amin(1) > 0) & mask.any(1)
        return {
            "pairwise": avg(people),
            "people": people,
            "top1": int(first.sum()),
            "queries": int(mask.any(1).sum()),
        }

    return {
        "raw": score(centered_cos(p, y)),
        "centered": score(centered_cos(p - p0, y - y0)),
        "error": float(1 - (p * y).sum(-1).mean()),
        "rank": rank_pair(p, y, torch.ones_like(y[:, :, 0], dtype=torch.bool))[
            "prediction"
        ],
    }


@torch.no_grad()
def evaluate(net, d, fit):
    pred = lambda batch: (
        forward(net, batch)
        if net is not None
        else {"prediction": batch["original"], "forecast": batch["prior"]}
    )
    out = pred(d)
    metrics = compare(
        out["prediction"], d["y"], pred(fit)["prediction"].mean(0), fit["y"].mean(0), d
    )
    for j, (name, sl) in enumerate([("audio", slice(0, 16)), ("video", slice(16, 28))]):

        def mse(v, sl=sl, j=j):
            return float(
                masked_mean(
                    (d["truth"][:, :, sl] - v[:, :, sl]).square().mean(-1),
                    d["ok"][:, :, j],
                )
            )

        metrics[name] = {"mse": mse(out["forecast"]), "copy": mse(d["past"][:, None])}
    return metrics


def utility(m):
    return 0.6 * m["centered"]["pairwise"] + 0.4 * m["raw"]["pairwise"] - m["error"]


@torch.no_grad()
def calibrated_baselines(paths, cache, adapter, splits):
    """Audit V12 after V13 selection. Each variant uses its own fitting-set center."""
    if not paths:
        return {}
    raw, _, _ = load_views(cache)
    out = {}
    for path in paths:
        bundle = torch.load(path, weights_only=True, map_location="cpu")
        name = path.parent.name
        if not bundle["accepted"]:
            out[name] = {"accepted": False}
            continue
        cal = load_calibration(path, adapter)
        preds = {
            k: correct(cal, v["x"], v["available"], splits[k]["original"])
            for k, v in raw.items()
        }
        out[name] = {"accepted": True, "sha": file_sha256(path)}
        for k in ("guard", "validation"):
            out[name][k] = compare(
                preds[k],
                splits[k]["y"],
                preds["fit"].mean(0),
                splits["fit"]["y"].mean(0),
                splits[k],
            )
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cache", type=Path, required=True)
    p.add_argument("--adapter", type=Path, required=True)
    p.add_argument("--manifest", type=Path, default=MANIFEST)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--calibration", type=Path, action="append", default=[])
    a = p.parse_args()
    torch.set_num_threads(1)
    d, meta, base, extra = dataset(a.cache, a.adapter, a.manifest)
    a.out.mkdir(parents=True, exist_ok=False)
    fit = d["fit"]
    c = Circuit()
    plans = {
        "simple": Circuit(0, 1, False, 0.0, False, False),
        "one_step": replace(c, steps=1),
        "sum": replace(c, bond=0),
        "r2": c,
        "r8": replace(c, bond=8),
        "no_rank": replace(c, contrast=0.0),
    }
    candidates = {}
    dev = {}
    arch = meta.get("arch")
    for name, plan in plans.items():
        candidates[name] = {i: train(fit, plan, i, arch=arch) for i in [42, 45, 46]}
        dev[name] = {
            i: evaluate(n, d["search"], fit) for i, n in candidates[name].items()
        }
        print(name, mean(utility(v) for v in dev[name].values()), flush=True)
    pick = max(dev, key=lambda k: mean(utility(v) for v in dev[k].values()))
    seed = sorted(dev[pick], key=lambda i: utility(dev[pick][i]))[1]
    best = candidates[pick][seed]
    limit = int(meta.get("budget_limit", LIMIT))
    total = budget(base, best, meta["compressed"], limit=limit) + extra
    if total > limit:
        raise ValueError("over budget")
    guard = evaluate(best, d["guard"], fit)
    ref = evaluate(None, d["guard"], fit)
    actors = guard["centered"]["people"]
    wins = sum(v > ref["centered"]["people"][k] for k, v in actors.items())
    decision = {
        "latent": len(actors) >= 3
        and 2 * wins > len(actors)
        and guard["error"] < ref["error"]
        and guard["centered"]["pairwise"] > max(0.5, ref["centered"]["pairwise"])
        and guard["raw"]["pairwise"] >= ref["raw"]["pairwise"],
        "delta": {
            k: guard[k]["mse"] < min(ref[k]["copy"], ref[k]["mse"])
            for k in ("audio", "video")
        },
    }
    pack = {
        "state": best.state_dict(),
        "arch": best.arch,
        "circuit": asdict(plans[pick]),
        "decision": decision,
        "adapter_sha": file_sha256(a.adapter),
        "mode": meta["mode"],
        "cache_sha": meta["sha"],
    }
    torch.save(pack, a.out / "future.pt")
    report = {
        "choice": pick,
        "seed": seed,
        "decision": decision,
        "wins": wins,
        "guard": guard,
        "baseline_guard": ref,
        "search": dev,
        "plans": {k: asdict(v) for k, v in plans.items()},
        "total": total,
        "sha": file_sha256(a.out / "future.pt"),
        "cache": meta["sha"],
        "adapter_sha": pack["adapter_sha"],
    }

    def dump(name):
        (a.out / name).write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")

    dump("selection.json")
    val = d["validation"]
    report["baseline"] = evaluate(None, val, fit)
    report["validation"] = evaluate(best, val, fit)
    report["mean_error"] = float(
        1 - (val["y"] * F.normalize(fit["y"].mean(0), dim=-1)).sum(-1).mean()
    )
    report["repeat"] = {
        k: {i: evaluate(n, val, fit) for i, n in g.items()}
        for k, g in candidates.items()
    }
    if a.calibration:
        report["calibrated"] = calibrated_baselines(
            a.calibration, a.cache, a.adapter, d
        )
    dump("report.json")
    print(pick, seed, decision, report["validation"]["centered"]["pairwise"])


if __name__ == "__main__":
    main()
