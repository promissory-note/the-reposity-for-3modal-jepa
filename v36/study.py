"""Append phase forecasts to V35, sharing windows, levels and all old endpoints."""

from pathlib import Path

import torch

from v20.common import digest, sha
from v23d.audit import require
from v26.study import collect, robustness
from v28.study import Experiment as Cache
from v31 import study as grid
from v31.pipeline import save_baseline
from v32.study import features as previous_features
from v33.study import FitInputs
from v35 import study as prior

from . import phase

MAIN = "phase_joint"
EXTRA = {
    "phase_" + k for k in (*phase.ARMS, "wrong", "reverse", "force", "half", "average")
}


class Recorder(FitInputs):
    """Record only history forecasts for V33's selected fit pairs."""

    def batch(self, pair, dev):
        x, y = self.data.batch(pair, dev)
        key = tuple(pair)
        if key in self.keys:
            require(key not in self._observed, "duplicate fit forecast")
            values = phase.features(x)
            self._observed[key] = {
                "period_" + k: values["period_" + k] for k in phase.ARMS
            }
        return x, y


def features(x):
    return {**previous_features(x), **phase.features(x)}


def checks(scores):
    # Keep V31's level, choice, participant and baseline criteria. The sound
    # control now breaks the period correspondence, not the absolute onset.
    view = {**scores, grid.MAIN: scores[MAIN]}
    for suffix in ("visual", "reverse", "shift"):
        arm = "permute" if suffix == "shift" else suffix
        view["space_" + suffix] = scores["phase_" + arm]
    rules = grid.checks(view)
    for key in ("visual", "reverse", "shift"):
        arm = "permute" if key == "shift" else key
        rules["beats_phase_" + arm] = rules.pop("beats_space_" + key)
    for other in (grid.MAIN, prior.MAIN, "phase_wrong", "phase_last"):
        v, q = scores[MAIN]["skill_macro"], scores[other]["skill_macro"]
        rules["beats_" + other] = None not in (v, q) and v > q
    loss = prior.downside(scores, MAIN)
    rules["no_severe_decline"] = loss is not None and loss["severe"] == 0
    return rules


class Experiment(prior.Experiment):
    EDITION = "v36"

    @staticmethod
    def contract():
        return digest(
            [
                prior.Experiment.contract(),
                {p.name: sha(p) for p in sorted(Path(__file__).parent.glob("*.py"))},
            ]
        )

    def fit(self, models, people):
        f = self._recorder.finish(people)
        self._amplitude = phase.fit(f, models["sync"]["tgt"], people)
        return super().fit(models, people)

    def _search(self, net, data, pairs, dev):
        # V33 wraps this recorder; use the original dataset as the cache key.
        require(
            data is self._capture and data.data is self._recorder, "wrong data capture"
        )
        raw = self._recorder.data
        if self._bank is not None:
            return Cache._search(self, net, raw, pairs, dev)
        self._bank = collect(net, raw, pairs, dev, "search", extra=features)
        self._key = (id(net), id(raw), str(dev), tuple(map(tuple, pairs)))
        return self._bank

    def infer(self, state, x, level):
        out, details = super().infer(state, x, level)
        new = phase.predict(self._amplitude, x, level)
        require(set(new) == EXTRA and EXTRA.isdisjoint(out), "phase endpoints")
        return {**out, **new}, details

    @torch.no_grad()
    def study(self, net, data, fit_pairs, test_pairs, dev):
        self._recorder = Recorder(data, fit_pairs)
        try:
            row = super().study(net, self._recorder, fit_pairs, test_pairs, dev)
        finally:
            self._recorder = None
        save_baseline(row, "v35", row["main"], row["checks"])
        scores = row["scores"]
        row.update(
            main=MAIN,
            checks=checks(scores),
            phase_fit=self._amplitude,
            phase_mass=self._bank[0]["period_mass"].mean(0).tolist(),
            min_omit_one_person_skill=robustness(scores[MAIN]),
        )
        return row


class Quick(Experiment):
    EDITION = "v36quick"
    TRACKS = ("cpu",)
    FIT_LIMIT = 64
    SHORT = True
