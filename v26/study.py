"""Fit and score a single, pre-declared 4th-second video study."""

from statistics import fmean

import torch

from v20.world import unit
from v23d.audit import require
from v24.metrics import Meter, pair_stats
from v24.study import batch
from v228m.train import safety

from . import bands


def validate(data, fit, test):
    people = []
    for pairs, split in ((fit, "fit"), (test, "search")):
        ids = [i for p in pairs for i in p]
        require(ids and len(ids) == len(set(ids)), "duplicate or empty windows")
        require(
            all(i in data.valid and data.rows[i]["fold"] == split for i in ids),
            "unexpected split",
        )
        people.append({data.rows[i]["video_id"].split("_")[0] for i in ids})
    require(people[0].isdisjoint(people[1]), "participant leakage")


def collect(net, data, pairs, dev, split, *, extra=None):
    bank, labels, people = [], [], []
    for step, pair in enumerate(pairs):
        x, y, who = batch(data, pair, dev, split)
        bank.append(bands.inputs(x, net(x) if net is not None else None))
        if extra is not None:
            add = extra(x)
            require(bank[-1].keys().isdisjoint(add), "duplicate feature names")
            bank[-1].update({k: v.detach().cpu() for k, v in add.items()})
        labels.append(unit(y[0][:, 12:16]).cpu())
        people.append(who)
        if step % 32 == 0:
            safety(dev)
    features = {k: torch.cat([row[k] for row in bank]) for k in bank[0]}
    return features, torch.cat(labels), people


def score(rows, y, people):
    meter = Meter()
    require(len(y) == len(people) * 2, "need paired rows")
    for arm, pred in rows.items():
        require(pred.shape == y.shape, "prediction shape mismatch")
        for i, who in enumerate(people):
            sl = slice(2 * i, 2 * i + 2)
            meter.data[arm][who].append(pair_stats(pred[sl], y[sl]))
    return meter.finish()


def robustness(row):
    """Dependence on any one participant; repeated fits are not replications."""
    vals = [v["skill"] for v in row["people"].values()]
    if len(vals) < 2 or None in vals:
        return None
    return min(fmean(vals[:i] + vals[i + 1 :]) for i in range(len(vals)))


def checks(scores, main):
    p = scores[main]

    def better(name):
        other = scores[name]["skill_macro"]
        return (
            other is not None
            and p["skill_macro"] is not None
            and p["skill_macro"] > other
        )

    people = list(p["people"].values())
    worst = robustness(p)
    result = {
        "positive_without_any_one_person": worst is not None and worst > 0,
        "positive": p["skill_macro"] is not None and p["skill_macro"] > 0,
        "beats_mean_mse": p["mse_macro"] < scores["mean"]["mse_macro"],
        "preserve_flat_mse": p["mse_macro"] <= scores["flat"]["mse_macro"],
        "preserve_flat_choice": p["choice_macro"] >= scores["flat"]["choice_macro"],
        "majority": all(v["skill"] is not None for v in people)
        and sum(v["skill"] > 0 for v in people) > len(people) / 2,
    }
    for name in ("reverse", "shuffled", "flat", "static", "auto", "tri"):
        if name != main and name in scores:
            result["beats_" + name] = better(name)
    return result


@torch.no_grad()
def study(net, data, fit_pairs, test_pairs, dev):
    validate(data, fit_pairs, test_pairs)
    if net is not None:
        require(
            not net.training and not any(p.requires_grad for p in net.parameters()),
            "frozen JEPA required",
        )
    elif dev.type != "cpu":
        raise ValueError("raw track runs on CPU")
    fit_x, fit_y, fit_people = collect(net, data, fit_pairs, dev, "fit")
    model = bands.fit(fit_x, fit_y, fit_people)
    x, y, people = collect(net, data, test_pairs, dev, "search")
    predictions = bands.predict(model, x)
    scores = score(predictions, y, people)
    main = model["main"]
    return {
        "main": main,
        "scores": scores,
        "min_omit_one_person_skill": robustness(scores[main]),
        "checks": checks(scores, main),
        "gain": {k: g.tolist() for k, (_, g) in model["models"].items()},
        "level_weights": model["level"].flatten().tolist(),
        "fit_fold_counts": torch.bincount(bands.folds(fit_people)).tolist(),
        "fit_participants": len(set(fit_people)),
        "search_participants": len(set(people)),
        "backbone_batches": 0 if net is None else len(fit_pairs) + len(test_pairs),
    }
