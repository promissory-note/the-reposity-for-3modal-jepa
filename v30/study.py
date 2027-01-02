"""Single pass over V29 inputs. The extra fit uses no search examples or model calls."""

from pathlib import Path

import torch

from v20.common import digest, sha
from v23d.audit import require
from v26.study import collect, robustness, score, validate
from v27 import events
from v28.study import Experiment as Prior
from v29 import study as old
from v29 import transfer

from . import consensus, parity

KEY = "balanced_64"
PREVIOUS = KEY + "_residual"
MAIN = "axis_macro"
MODES = ("sync", "rotate", "visual", "shift")
EXTRA = {
    "axis_" + k
    for k in ("pooled", "macro", "stable", "rotate", "visual", "shift", "reverse")
} | {
    f"{prefix}_{kind}"
    for prefix in ("axis", "residual")
    for kind in ("odd", "even", "flip_even")
}


def train(fit, people):
    # The four fitted V29 models already hold the required fit-only contrasts.
    return {
        m: consensus.fit(model["x"], model["tgt"], people)
        for m, model in fit["models"].items()
    }


def predict(model, fit, x):
    direction = transfer.direction(x).double()
    base = fit["level"].T @ x["level"].double()
    results = consensus.predict(model["sync"], direction)
    predictions = {"axis_" + k: base + v for k, v in results.items()}
    for mode in MODES[1:]:
        alt = consensus.predict(model[mode], transfer.direction(x, mode))
        predictions["axis_" + mode] = base + alt["macro"]
    predictions["axis_reverse"] = predictions[MAIN].flip(1)
    residual = transfer.predict(fit["models"]["sync"], direction)["residual"]
    for prefix, pred in (("axis", predictions[MAIN]), ("residual", base + residual)):
        predictions.update(
            {prefix + "_" + k: v for k, v in parity.project(pred).items()}
        )
    require(set(predictions) == EXTRA, "unexpected ablations")
    return predictions


def checks(scores):
    m = scores[MAIN]
    worst = robustness(m)
    vals = [v["skill"] for v in m["people"].values()]
    flat = scores[KEY + "_flat"]
    rules = {
        "positive_without_any_one_person": worst is not None and worst > 0,
        "majority": None not in vals and sum(v > 0 for v in vals) > len(vals) / 2,
        "beats_mean_mse": m["mse_macro"] < scores["mean"]["mse_macro"],
        "preserve_flat_mse": m["mse_macro"] <= flat["mse_macro"],
        "preserve_flat_choice": m["choice_macro"] >= flat["choice_macro"],
    }
    value = m["skill_macro"]
    for k in (
        PREVIOUS,
        KEY + "_ridge",
        KEY + "_shared",
        "axis_pooled",
        "axis_reverse",
        "axis_shift",
        "axis_rotate",
        "axis_visual",
    ):
        other = scores[k]["skill_macro"]
        rules["beats_" + k] = value is not None and other is not None and value > other
    return rules


class Experiment(Prior):
    EDITION = "v30"
    SHORT = False

    @staticmethod
    def contract():
        return digest(
            [
                old.Experiment.contract(),
                {p.name: sha(p) for p in sorted(Path(__file__).parent.glob("*.py"))},
            ]
        )

    @torch.no_grad()
    def study(self, net, data, fit_pairs, test_pairs, dev):
        fitted, axis = {}, {}

        def learn(f, y, p):
            order = transfer.balanced(p, digest(p))[:64]
            fitted.update(old.learn(f, y, p))
            axis.update(train(fitted[KEY], [p[i] for i in order]))

        if self.SHORT:
            require(net is None and dev.type == "cpu", "CPU only")
            validate(data, fit_pairs, test_pairs)
            p = [data.rows[i]["video_id"].split("_")[0] for i, _ in fit_pairs]
            order = transfer.balanced(p, digest(p))[:64]
            require(len(order) == 64, "need 64 pairs")
            selected = [fit_pairs[i] for i in order]
            f, y, who = collect(
                None, data, selected, dev, "fit", extra=events.event_inputs
            )
            fitted[KEY] = {
                "level": transfer.level(f, y),
                "participants": len(set(who)),
                "selection": digest(order),
                "models": {m: transfer.train(f, y, who, m) for m in MODES},
            }
            axis.update(train(fitted[KEY], who))
            x, t, people = self._search(None, data, test_pairs, dev)
            mean = x["level"][:, :1].double().expand(-1, 4, -1)
            row = {
                "scores": score({"mean": mean}, t, people),
                "fit_digest": digest(selected),
                "search_participants": len(set(people)),
                "reused_search_batches": len(test_pairs) if self._hits else 0,
                "backbone_batches": 0,
            }
        else:
            row = super().study(net, data, fit_pairs, test_pairs, dev, on_fit=learn)
            row.update(
                v28_main=row["main"],
                v28_checks=row["checks"],
                v28_min_omit_one_person_skill=row["min_omit_one_person_skill"],
            )
        scores = row["scores"]
        prev, info = old.evaluate(fitted, *self._bank)
        require(scores.keys().isdisjoint(prev), "duplicate baseline")
        scores.update(prev)
        x, t, people = self._bank
        extra = score(predict(axis, fitted[KEY], x), t, people)
        require(scores.keys().isdisjoint(extra), "duplicate new method")
        scores.update(extra)
        row.update(
            budgets=info,
            axis_gains={k: v.tolist() for k, v in axis["sync"].items()},
            v29_main=PREVIOUS,
            v29_checks=old.checks(scores, quick=self.SHORT),
            v29_min_omit_one_person_skill=robustness(scores[PREVIOUS]),
            main=MAIN,
            checks=checks(scores),
            min_omit_one_person_skill=robustness(scores[MAIN]),
        )
        return row


class Quick(Experiment):
    EDITION = "v30quick"
    TRACKS = ("cpu",)
    FIT_LIMIT = 64
    SHORT = True
