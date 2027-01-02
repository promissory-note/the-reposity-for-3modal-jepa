"""V31: estimate short-range motion in the cached 4 x 8 visual grid."""

from pathlib import Path

from v20.common import digest, sha
from v26.study import robustness
from v29 import transfer
from v30 import study as axis

from . import ensemble as ens
from .pipeline import Matched

DIRECTIONS = ("sync", "visual", "shift")
MAIN = "space_blend"
EXTRA = {"space_" + k for k in (*ens.EXPERTS, *ens.MIXES, "reverse", "visual", "shift")}


def checks(scores):
    row = scores[MAIN]
    v = row["skill_macro"]
    flat = scores[axis.KEY + "_flat"]
    vals = [p["skill"] for p in row["people"].values()]
    worst = robustness(row)
    rules = {
        "positive_without_any_one_person": worst is not None and worst > 0,
        "majority": None not in vals and sum(z > 0 for z in vals) > len(vals) / 2,
        "beats_mean_mse": row["mse_macro"] < scores["mean"]["mse_macro"],
        "preserve_flat_mse": row["mse_macro"] <= flat["mse_macro"],
        "preserve_flat_choice": row["choice_macro"] >= flat["choice_macro"],
    }
    for other in (
        axis.MAIN,
        axis.PREVIOUS,
        axis.KEY + "_ridge",
        "space_no_grid",
        "space_center_only",
        "space_false_grid",
        "space_shift",
        "space_visual",
        "space_reverse",
    ):
        w = scores[other]["skill_macro"]
        rules["beats_" + other] = v is not None and w is not None and v > w
    return rules


class Experiment(Matched):
    EDITION = "v31"
    MAIN = MAIN
    checks = staticmethod(checks)

    @staticmethod
    def contract():
        return digest(
            [
                axis.Experiment.contract(),
                {p.name: sha(p) for p in sorted(Path(__file__).parent.glob("*.py"))},
            ]
        )

    @staticmethod
    def fit(models, people):
        return {
            k: ens.fit(models[k]["x"], models[k]["tgt"], people) for k in DIRECTIONS
        }

    @staticmethod
    def infer(fitted, x, level):
        out = {}
        details = {}
        for k, model in fitted.items():
            pred = ens.predict(model, transfer.direction(x, k))
            if k == "sync":
                out.update({"space_" + arm: level + v for arm, v in pred.items()})
                out["space_reverse"] = out[MAIN].flip(1)
            else:
                out["space_" + k] = level + pred["blend"]
            details[k] = {name: w.tolist() for name, w in model[1].items()}
        return out, details


class Quick(Experiment):
    EDITION = "v31quick"
    TRACKS = ("cpu",)
    FIT_LIMIT = 64
    SHORT = True
