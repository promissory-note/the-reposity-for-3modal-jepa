"""Use only fit-side evidence to route V33 conditional or V31 static predictions."""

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
from v33 import study as previous

from . import signs

MAIN = "screened"
ROUTES = {
    MAIN: ("sync", previous.MAIN, grid.MAIN),
    "screened_visual": ("visual", "cue_visual", "space_visual"),
    "screened_shift": ("shift", "cue_shift", "space_shift"),
    "screened_reverse": ("sync", "cue_reverse", "space_reverse"),
}


def checks(scores, screen):
    # Keep V33's conditions with each modality routed by its own fit evidence.
    view = {**scores, previous.MAIN: scores[MAIN]}
    for k in ("visual", "shift", "reverse"):
        view["cue_" + k] = scores["screened_" + k]
    rules = previous.checks(view)
    for k in ("visual", "shift", "reverse"):
        rules["beats_screened_" + k] = rules.pop("beats_cue_" + k)
    rules["fit_direction_screen"] = screen["sync"]["pass"]
    return rules


def attach(row, screen):
    """All decisions are fixed before search. Reuse exact results for identical outputs."""
    save_baseline(row, "v33", row["main"], row["checks"])
    scores = row["scores"]
    require(scores.keys().isdisjoint(ROUTES), "duplicate route")
    for name, (mode, yes, no) in ROUTES.items():
        scores[name] = scores[yes if screen[mode]["pass"] else no]
    row.update(
        main=MAIN,
        screen=screen,
        checks=checks(scores, screen),
        min_omit_one_person_skill=robustness(scores[MAIN]),
    )
    return row


class Experiment(previous.Experiment):
    EDITION = "v34"

    @staticmethod
    def contract():
        return digest(
            [
                previous.Experiment.contract(),
                {p.name: sha(p) for p in sorted(Path(__file__).parent.glob("*.py"))},
            ]
        )

    def fit(self, models, people):
        features = self._capture.finish(people)
        fitted = grid.Experiment.fit(models, people)
        adapted = {}
        self._screen = {}
        for mode in grid.DIRECTIONS:
            x = transfer.direction(features, mode).double()
            require(torch.equal(bands.diff(x), models[mode]["x"]), "fit order changed")
            args = (x, features["cue"], models[mode]["tgt"], people)
            adapted[mode] = conditional.fit(*args)
            self._screen[mode] = signs.evaluate(*args)
            evidence = adapted[mode][1]
            ref = 2 * evidence["oof_cross"] - evidence["oof_power"]
            require(
                abs(self._screen[mode]["gain"] - ref) <= 1e-10 * (1 + abs(ref)),
                "fit gain mismatch",
            )
        return fitted, adapted

    @torch.no_grad()
    def study(self, *args, **kwargs):
        row = super().study(*args, **kwargs)
        return attach(row, self._screen)


class Quick(Experiment):
    EDITION = "v34quick"
    TRACKS = ("cpu",)
    FIT_LIMIT = 64
    SHORT = True
