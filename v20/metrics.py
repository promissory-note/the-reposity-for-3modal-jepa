"""Fixed, cache-space metrics. Evaluate only held-out, disjoint windows."""

import math
from collections import defaultdict
from statistics import mean

import torch

from .common import FUTURE_BINS, MODES, digest
from .world import average, unit


def rank(z):
    if len(z) < 2:
        return 0.0
    z = z.double() - z.double().mean(0)
    e = torch.linalg.eigvalsh(z @ z.T if len(z) < z.shape[1] else z.T @ z).clamp_min(0)
    if e.sum() <= 1.0e-10:
        return 0.0
    p = e / e.sum()
    return float(torch.exp(-torch.special.xlogy(p, p).sum()))


def paired(ids, times, p, y):
    by = defaultdict(list)
    for i, k in enumerate(ids):
        by[k].append(i)
    results = {}
    for k, group in by.items():
        z = p[group].flatten(1).double()
        t = y[group].flatten(1).double()
        time = torch.tensor([times[i] for i in group])
        # Query-only constants cancel between two squared distances.
        d = t.square().sum(1)[None, :] - 2 * z @ t.T
        gap = d - d.diagonal()[:, None]
        eligible = (time[:, None] - time[None, :]).abs() >= 5
        if eligible.any():
            results[k] = float(
                ((gap > 1.0e-8).float() + 0.5 * (gap.abs() <= 1.0e-8))[eligible].mean()
            )
    return results


def err(p, y):
    return (p - y).square().mean((1, 2))


# All terms use the same frozen feature targets for all plans. No adaptive rubric.
KEYS = ("pair", "delta", "text", "motion", "worst", "balance")
WEIGHTS = (0.15, 0.25, 0.15, 0.2, 0.15, 0.1)


def score(x):
    return sum(x[k] * w for k, w in zip(KEYS, WEIGHTS, strict=True))


@torch.no_grad()
def assess(model, data, fold, cap, device):
    model.eval()
    ids = data.evaluation(fold, cap)
    keys = [data.rows[i]["video_id"] for i in ids]
    times = [data.time(i) for i in ids]
    collect = defaultdict(list)

    def add(key, val):
        collect[key].append(val.detach().float().cpu())

    for start in range(0, len(ids), 4):
        x, y = data.batch(ids[start : start + 4], device)
        out = model(x)
        truth = [unit(v) for v in y[:3]]
        add("live", out["present"])
        add("textvalid", y[3][:, :, 2].any(1))
        for m in range(3):
            add(("z", m), out["context"][m])
            if m == 2:
                add(("y", m), unit(average(truth[2], y[3][:, :, 2])))
                add(("p", m), unit(out["pred"][2].mean(1)))
            else:
                add(("y", m), truth[m])
                add(("p", m), out["pred"][m])
                add(("b", m), out["base"][m].expand_as(truth[m]))
        for m in range(3):
            minus = model(x, drop=m)
            # Exclude own modality so a missing copy anchor cannot inflate contribution.
            gains = []
            for j in range(2):
                if j == m:
                    continue
                a = err(minus["pred"][j], truth[j])
                b = err(out["pred"][j], truth[j])
                gains.append((a - b) / (a + b + 1.0e-9))
            add(("drop", m), torch.stack(gains).mean(0))
        for part in ("pairs", "triple", "predictor"):
            alt = model(x, ablate=part)
            diff = torch.stack(
                [err(a, b) for a, b in zip(alt["pred"], out["pred"], strict=True)]
            ).mean(0)
            add(("effect", part), diff)
            gains = []
            for j in range(2):
                a = err(alt["pred"][j], truth[j])
                b = err(out["pred"][j], truth[j])
                gains.append((a - b) / (a + b + 1.0e-9))
            add(("gain", part), torch.stack(gains).mean(0))
    c = {k: torch.cat(v) for k, v in collect.items()}
    live = c["live"].bool()
    triple = live.all(1)
    tx = c["textvalid"].bool()
    if triple.sum() < 2 or tx.sum() < 2:
        raise ValueError("need more past and future annotations, increase cap")
    ytext = c["y", 2][tx]
    text = paired(
        [k for k, f in zip(keys, tx, strict=True) if f],
        [t for t, f in zip(times, tx, strict=True) if f],
        c["p", 2][tx],
        ytext,
    )
    if not text:
        raise ValueError("no within-video text pairs, increase coverage")
    r = dict(
        fold=fold,
        windows=len(ids),
        sources=len(set(k.split("_")[0] for k in keys)),
        target=digest([data.key, ids]),
        triple=int(triple.sum()),
        text_n=int(tx.sum()),
        text_videos=len(text),
        text=mean(text.values()),
    )
    r["ranks"] = {name: rank(c["z", i][live[:, i]]) for i, name in enumerate(MODES)}
    r["drops"] = {
        name: float(c["drop", i][triple].mean()) for i, name in enumerate(MODES)
    }
    for what in ("effect", "gain"):
        r[what] = {
            part: float(c[what, part][triple].mean())
            for part in ("pairs", "triple", "predictor")
        }
    r["balance"] = 0.5 + 0.5 * min(r["drops"].values())
    for i, m in enumerate(MODES[:2]):
        y, p, b = [c[k, i] for k in ("y", "p", "b")]
        by = paired(keys, times, p, y)
        delta = paired(keys, times, p - b, y - b)
        e, base = err(p, y), err(b, y)
        moving = base >= base.median()
        skill = float(
            base[moving].mean() / (base[moving].mean() + e[moving].mean() + 1.0e-9)
        )
        r[m] = dict(
            mse=float(e.mean()),
            copy_mse=float(base.mean()),
            copy_pair=mean(paired(keys, times, b, y).values()),
            pair=mean(by.values()),
            delta=mean(delta.values()),
            motion=skill,
            by_video=by,
            horizons=[float((p[:, j] - y[:, j]).square().mean()) for j in range(FUTURE_BINS)],
        )
    for k in ("pair", "delta", "motion"):
        r[k] = mean(r[m][k] for m in MODES[:2])
    r["worst"] = min(mean(r[m]["by_video"][v] for m in MODES[:2]) for v in set(keys))
    r["score"] = score(r)
    if not math.isfinite(r["score"]):
        raise FloatingPointError("invalid score")
    return r


def veto(x, base=None, strict=True):
    if base is not None and x["target"] != base["target"]:
        raise ValueError("unmatched targets")
    fail = []
    for k in MODES:
        if x["drops"][k] < -0.005 or (strict and x["drops"][k] <= 0):
            fail.append(k + "_drop")
        if x["ranks"][k] < 1.05 or (base and x["ranks"][k] < 0.9 * base["ranks"][k]):
            fail.append(k + "_rank")
    for part in x["effect"]:
        if x["effect"][part] < 1.0e-10 or x["gain"][part] < -0.005:
            fail.append(part + "_bypass_or_harm")
    if strict and x["gain"]["predictor"] <= 0:
        fail.append("predictor_no_gain")
    if strict and x["text"] <= 0.5:
        fail.append("text")
    if base and x["text"] < base["text"] - 0.01:
        fail.append("text_regression")
    if strict and x["sources"] < 2:
        fail.append("need_more_people")
    for m in MODES[:2]:
        a = x[m]
        if strict and (
            a["mse"] >= a["copy_mse"]
            or a["pair"] <= a["copy_pair"]
            or a["delta"] <= 0.5
            or a["motion"] <= 0.5
        ):
            fail.append(m + "_persistence")
        if base and (
            a["delta"] < base[m]["delta"] - 0.01
            or a["pair"] < base[m]["pair"] - 0.01
            or a["mse"] > base[m]["mse"] * 1.02
        ):
            fail.append(m + "_regression")
    if base and x["score"] <= base["score"] + 0.005:
        fail.append("score")
    return fail
