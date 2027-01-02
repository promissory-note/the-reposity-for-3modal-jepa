"""Fit-budget curves using the same windows and frozen forwards as V28."""

from pathlib import Path

import torch

from v20.common import digest, sha
from v23d.audit import require
from v26.study import robustness, score
from v28.study import Experiment as Prior

from . import transfer as tr

SIZES = (32, 64, 128, 256)
MAIN = 64


def learn(f, y, p, *, sizes=SIZES, main=MAIN):
    """The selection and all coefficients depend on fit only."""
    require(len(p) >= max(sizes) and main in sizes, "insufficient fit rows")
    order = tr.balanced(p, digest(p))
    fitted = {}
    for size in sizes:
        for sampler, ids in (("balanced", order[:size]), ("random", list(range(size)))):
            if size == len(p) and sampler == "random":
                continue
            z, t, people = tr.subset(f, y, p, ids)
            require(len(set(people)) >= 2, "need multiple fit participants")
            key = f"{sampler}_{size}"
            modes = (
                ("sync", "visual", "shift", "rotate")
                if (sampler, size) == ("balanced", main)
                else ("sync",)
            )
            fitted[key] = {
                "level": tr.level(z, t),
                "models": {m: tr.train(z, t, people, m) for m in modes},
                "participants": len(set(people)),
                "selection": digest(ids),
            }
    return fitted


def evaluate(fitted, x, y, people, *, main=MAIN):
    """Score one group at a time. Never retain all full-size prediction tensors."""
    scores = {}
    info = {}
    mean = x["level"][:, :1].double().expand(-1, 4, -1)
    for key, fit in fitted.items():
        base = fit["level"].T @ x["level"].double()
        name = f"{key}_"
        primary = key == f"balanced_{main}"
        params = fit["models"]["sync"]
        result = tr.predict(params, tr.direction(x).double())
        predictions = {name + k: base + z for k, z in result.items() if k != "unscaled"}
        predictions[name + "flat"] = base.expand_as(mean)
        if primary:
            predictions["prior_raw"] = base + result["unscaled"]
            predictions["prior_reverse"] = base + result["residual"].flip(1)
            for m in ("shift", "rotate", "visual"):
                alt = tr.predict(fit["models"][m], tr.direction(x, m).double())
                predictions["prior_" + m] = base + alt["residual"]
        scores.update(score(predictions, y, people))
        info[key] = {
            "participants": fit["participants"],
            "selection": fit["selection"],
            **{k: params[k].tolist() for k in ("alpha", "direct", "correction", "raw")},
        }
    return scores, info


def checks(scores, main=MAIN, *, quick=False):
    key = f"balanced_{main}_"
    row = scores[key + "residual"]
    val = row["skill_macro"]
    people = [v["skill"] for v in row["people"].values()]
    worst = robustness(row)
    rules = {
        "positive_without_any_one_person": worst is not None and worst > 0,
        "majority": None not in people and sum(v > 0 for v in people) > len(people) / 2,
        "beats_mean_mse": row["mse_macro"] < scores["mean"]["mse_macro"],
        "preserve_flat_mse": row["mse_macro"] <= scores[key + "flat"]["mse_macro"],
        "preserve_flat_choice": row["choice_macro"]
        >= scores[key + "flat"]["choice_macro"],
    }
    for opponent in (
        key + "ridge",
        key + "flat",
        "prior_reverse",
        "prior_rotate",
        "prior_shift",
        "prior_visual",
        "history_mix",
    ):
        if quick and opponent == "history_mix":
            continue
        other = scores[opponent]["skill_macro"]
        rules["beats_" + opponent] = (
            val is not None and other is not None and val > other
        )
    return rules


class Experiment(Prior):
    EDITION = "v29"

    @staticmethod
    def contract():
        return digest(
            [
                Prior.contract(),
                {p.name: sha(p) for p in sorted(Path(__file__).parent.glob("*.py"))},
            ]
        )

    @torch.no_grad()
    def study(self, net, data, fit_pairs, test_pairs, dev):
        fitted = {}

        def train(f, y, people):
            fitted.update(learn(f, y, people))

        row = super().study(net, data, fit_pairs, test_pairs, dev, on_fit=train)
        scores, info = evaluate(fitted, *self._bank)
        require(scores.keys().isdisjoint(row["scores"]), "name collision")
        row["scores"].update(scores)
        main = f"balanced_{MAIN}_residual"
        row.update(
            v28_main=row["main"],
            v28_checks=row["checks"],
            v28_min_omit_one_person_skill=row["min_omit_one_person_skill"],
            budgets=info,
            main=main,
            checks=checks(row["scores"]),
            min_omit_one_person_skill=robustness(scores[main]),
        )
        return row
