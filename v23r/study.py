"""Frozen readout ablations on the published V23-T matched split."""

import random
from collections import defaultdict

import torch

from v20.common import digest
from v23t.data import FAR, GAP
from v23t.evaluate import forecast, mse, summary, trajectory

from .readout import coefficients, controls, fit_gates, history


def fit_pairs(data, limit=1024):
    """Round-robin over fit videos. Neither selection nor training uses search outcomes."""
    groups = defaultdict(list)
    for i, j in data.pairs:
        a, b = data.rows[i], data.rows[j]
        if (
            a["fold"] != "fit"
            or b["fold"] != "fit"
            or a["video_id"] != b["video_id"]
            or i not in data.valid
            or j not in data.valid
            or data.time(j) - data.time(i) < GAP
        ):
            raise ValueError("invalid fit pair")
        groups[a["video_id"]].append((i, j))
    rng = random.Random(2307)
    for k in sorted(groups):
        rng.shuffle(groups[k])
    keys = sorted(groups)
    selected = []
    while keys and len(selected) < limit:
        rng.shuffle(keys)
        for key in keys:
            selected.append(groups[key].pop())
            if len(selected) >= limit:
                break
        keys = [k for k in keys if groups[k]]
    if not selected:
        raise ValueError("no fit data")
    return selected


@torch.no_grad()
def collect(net, data, dev, pairs):
    chunks = []
    for j in range(0, len(pairs), 2):
        ids = [i for pair in pairs[j : j + 2] for i in pair]
        if any(data.rows[i]["fold"] != "fit" for i in ids):
            raise ValueError("fit only")
        x, y = data.batch(ids, dev)
        pred = forecast(net(x))
        last, mean, features = history(x)
        truth = trajectory(y, data.far(ids, dev) if net.spec.far else None)
        flip = torch.arange(len(ids), device=dev) ^ 1
        right = coefficients(last, mean, pred, truth)
        wrong = coefficients(last, mean, pred, [z[flip] for z in truth])
        chunks.append((features.cpu(), right.cpu(), wrong.cpu()))
    return tuple(torch.cat(col) for col in zip(*chunks, strict=True))


def train(net, data, dev):
    if net.training or any(p.requires_grad for p in net.parameters()):
        raise ValueError("freeze the predictor before fitting the readout")
    pairs = fit_pairs(data)
    batch = collect(net, data, dev, pairs)
    gates = fit_gates(*batch, net.spec.far)
    return tuple(g.to(dev) for g in gates), {
        "fit_pairs": len(pairs),
        "ids_sha": digest(pairs),
        "updates": 120,
    }


def aggregate(values, groups):
    d = summary(values)
    x = torch.cat(values)
    by_source = {}
    for src in sorted(set(groups)):
        pos = [i for i, s in enumerate(groups) if s == src]
        by_source[src] = summary([x[pos]])
    d["by_subject"] = by_source
    d["macro_av"] = (
        torch.tensor([v["av"] for v in by_source.values()], dtype=torch.float64)
        .mean(0)
        .tolist()
    )
    return d


@torch.no_grad()
def evaluate(net, data, dev, gates=None):
    if net.training:
        raise ValueError("eval mode required")
    ids = data.search
    if any(i not in data.valid or data.rows[i]["fold"] != "search" for i in ids):
        raise ValueError("unexpected evaluation fold")
    partners = dict(data.contrasts)
    id_set = set(ids)
    if (
        not partners
        or len(partners) != len(data.contrasts)
        or any(
            i not in id_set
            or j not in id_set
            or data.rows[i]["video_id"] != data.rows[j]["video_id"]
            or data.time(j) - data.time(i) < GAP
            for i, j in partners.items()
        )
    ):
        raise ValueError("invalid matched distractor")
    errors = defaultdict(list)
    choices = defaultdict(list)
    correct_errors = defaultdict(list)
    subjects = []
    pair_subjects = []
    far = net.spec.far
    for start in range(0, len(ids), 4):
        group = ids[start : start + 4]
        x, y = data.batch(group, dev)
        preds = controls(x, net(x), gates)
        truth = trajectory(y, data.far(group, dev) if far else None)
        keys = [data.rows[i]["video_id"].split("_")[0] for i in group]
        subjects.extend(keys)
        selected = [k for k, i in enumerate(group) if i in partners]
        if selected:
            partner_ids = [partners[group[k]] for k in selected]
            _, other = data.front.batch(partner_ids, dev)
            wrong = trajectory(other, data.far(partner_ids, dev) if far else None)
            pair_subjects.extend(keys[k] for k in selected)
        for name, p in preds.items():
            cost = mse(p, truth)
            errors[name].append(cost.cpu())
            if selected:
                gap = mse([z[selected] for z in p], wrong) - cost[selected]
                choices[name].append(
                    ((gap > 1e-7).float() + 0.5 * (gap.abs() <= 1e-7)).cpu()
                )
                correct_errors[name].append(cost[selected].cpu())
    rows = {}
    for name in errors:
        rows[name] = {
            "mse": aggregate(errors[name], subjects),
            "choice": aggregate(choices[name], pair_subjects),
            "paired_mse": aggregate(correct_errors[name], pair_subjects),
        }
    # Paired changes on precisely the same windows, including the 205 queries
    # with a later distractor. Ties count for half a correct answer.
    comparisons = {}
    tests = [
        ("half_base_delta", "half_base_only"),
        ("mean_delta", "mean"),
        ("original", "copy"),
        ("half_forecast", "mean"),
    ]
    if gates is not None:
        tests.extend(
            ("adaptive", base)
            for base in (
                "adaptive_no_delta",
                "history_gate",
                "original",
                "mean",
                "copy",
            )
        )
    for candidate, base in tests:

        def delta(src, sign, candidate=candidate, base=base):
            return [sign * (torch.cat(src[candidate]) - torch.cat(src[base]))]

        comparisons[candidate + "_vs_" + base] = {
            "mse_gain": aggregate(delta(errors, -1), subjects),
            "choice_gain": aggregate(delta(choices, 1), pair_subjects),
            "paired_mse_gain": aggregate(delta(correct_errors, -1), pair_subjects),
        }
    return {
        "seconds": [1, 2, 3, 4] + (list(FAR) if far else []),
        "arms": rows,
        "paired": comparisons,
    }


def check_reproduction(result, prior):
    for here, there in (("mse", "mse"), ("choice", "model_choice")):
        old = prior["horizons"][there]
        new = result["arms"]["original"][here]
        if old["n"] != new["n"]:
            raise ValueError("coverage changed")
        for key in ("video", "audio", "av"):
            if not torch.allclose(
                torch.tensor(old[key]), torch.tensor(new[key]), rtol=0, atol=2e-5
            ):
                raise ValueError(f"baseline changed: {key} {here}")
