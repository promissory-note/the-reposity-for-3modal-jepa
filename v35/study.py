"""Retain the V34 decision and bound the step toward the conditional forecast."""

from pathlib import Path

import torch

from v20.common import digest, sha
from v23d.audit import require
from v26 import bands
from v26.study import robustness
from v29 import transfer
from v31 import study as grid
from v31.pipeline import save_baseline
from v33 import conditional
from v34 import study as old

from . import risk

MAIN = "limited"
ARMS = {
    MAIN: "stress",
    "limited_half": "half",
    "limited_nominal": "nominal",
    "limited_strong": "strong",
}
EXTRA = set(ARMS) | {"limited_shift", "limited_visual", "limited_reverse"}


def downside(scores, key):
    ref = scores[grid.MAIN]["people"]
    rows = scores[key]["people"]
    if rows.keys() != ref.keys() or any(
        None in (rows[k]["skill"], ref[k]["skill"]) for k in rows
    ):
        return None
    gains = [rows[k]["skill"] - ref[k]["skill"] for k in rows]
    return {"worst": min(gains), "severe": sum(v < -0.05 for v in gains)}


def checks(scores, screen):
    view = {**scores, old.MAIN: scores[MAIN]}
    for k in ("shift", "visual", "reverse"):
        view["screened_" + k] = scores["limited_" + k]
    rules = old.checks(view, screen)
    for k in ("shift", "visual", "reverse"):
        rules["beats_limited_" + k] = rules.pop("beats_screened_" + k)
    here, prior = downside(scores, MAIN), downside(scores, old.MAIN)
    rules["no_severe_decline"] = here is not None and here["severe"] == 0
    rules["preserve_worst_loss"] = (
        here is not None
        and prior is not None
        and here["worst"] >= min(0.0, prior["worst"]) - 1e-12
    )
    new, old_value, base = [
        scores[k]["skill_macro"] for k in (MAIN, old.MAIN, grid.MAIN)
    ]
    rules["retain_four_fifths"] = (
        None not in (new, old_value, base)
        and new - base >= 0.8 * max(0.0, old_value - base) - 1e-12
    )
    return rules


class Experiment(old.Experiment):
    EDITION = "v35"

    @staticmethod
    def contract():
        return digest(
            [
                old.Experiment.contract(),
                {p.name: sha(p) for p in sorted(Path(__file__).parent.glob("*.py"))},
            ]
        )

    def fit(self, models, people):
        features = self._capture.finish(people)
        fitted = grid.Experiment.fit(models, people)
        adapted = {}
        self._screen = {}
        self._risk = {}
        for mode in grid.DIRECTIONS:
            x = transfer.direction(features, mode).double()
            require(torch.equal(bands.diff(x), models[mode]["x"]), "fit order changed")
            args = x, features["cue"], models[mode]["tgt"], people
            adapted[mode] = conditional.fit(*args)
            self._screen[mode], self._risk[mode] = risk.analyze(args, adapted[mode][1])
        return fitted, adapted

    def infer(self, state, x, level):
        out, details = super().infer(state, x, level)
        base = out[grid.MAIN]
        change = out["cue_force"] - base
        for name, key in ARMS.items():
            out[name] = base + self._risk["sync"][key] * change
        out["limited_reverse"] = out[MAIN].flip(1)
        for mode in ("shift", "visual"):
            g = self._calibration[mode]["gate"]
            fraction = self._risk[mode]["stress"] / g if g > 0 else 0.0
            base = out["space_" + mode]
            out["limited_" + mode] = base + fraction * (out["cue_" + mode] - base)
        return out, details

    @torch.no_grad()
    def study(self, *args, **kwargs):
        row = super().study(*args, **kwargs)
        save_baseline(row, "v34", row["main"], row["checks"])
        scores = row["scores"]
        row.update(
            main=MAIN,
            checks=checks(scores, row["screen"]),
            risk=self._risk,
            min_omit_one_person_skill=robustness(scores[MAIN]),
        )
        return row


class Quick(Experiment):
    EDITION = "v35quick"
    TRACKS = ("cpu",)
    FIT_LIMIT = 64
    SHORT = True
