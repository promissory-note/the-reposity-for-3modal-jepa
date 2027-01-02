"""Test a predeclared, history-only correction to V31. No extra fit or data pass."""

from pathlib import Path

import torch

from v20.common import digest, sha
from v26 import bands
from v26.study import collect, robustness
from v28 import reliability
from v29 import transfer
from v31 import study as old
from v31.pipeline import save_baseline

from . import motion

MAIN = "motion_adapt"
EXTRA = {
    "motion_" + k
    for k in ("adapt", "opposite", "always", "recent", "visual", "shift", "reverse")
}


def features(x):
    return {**reliability.inputs(x), "history_cue": motion.observe(x[0])}


def checks(scores):
    candidate = scores[MAIN]
    # Apply all original V31 criteria with the corrected endpoints.
    view = {**scores, old.MAIN: candidate}
    for mode in ("visual", "shift", "reverse"):
        view["space_" + mode] = scores["motion_" + mode]
    rules = old.checks(view)
    for mode in ("visual", "shift", "reverse"):
        rules["beats_motion_" + mode] = rules.pop("beats_space_" + mode)
    for name in (old.MAIN, "motion_opposite", "motion_always"):
        a, b = candidate["skill_macro"], scores[name]["skill_macro"]
        rules["beats_" + name] = a is not None and b is not None and a > b
    return rules


class Experiment(old.Experiment):
    EDITION = "v32"

    @staticmethod
    def contract():
        return digest(
            [
                old.Experiment.contract(),
                {p.name: sha(p) for p in sorted(Path(__file__).parent.glob("*.py"))},
            ]
        )

    def _search(self, net, data, pairs, dev):
        if self._bank is not None:
            return super()._search(net, data, pairs, dev)
        self._bank = collect(net, data, pairs, dev, "search", extra=features)
        self._key = (id(net), id(data), str(dev), tuple(map(tuple, pairs)))
        return self._bank

    def infer(self, fitted, x, level):
        out, details = super().infer(fitted, x, level)
        for mode, model in fitted.items():
            delta, g = motion.adjust(
                model, transfer.direction(x, mode), x["history_cue"]
            )
            if mode == "sync":
                out.update(
                    {
                        "motion_" + k: out[old.MAIN] + bands.compose(v)
                        for k, v in delta.items()
                    }
                )
                out["motion_reverse"] = out[MAIN].flip(1)
                self._evidence = {
                    "windows": len(g),
                    "mean": g.mean(0).tolist(),
                    "nonzero": (g > 0).sum(0).tolist(),
                }
            else:
                out["motion_" + mode] = out["space_" + mode] + bands.compose(
                    delta["adapt"]
                )
        return out, details

    @torch.no_grad()
    def study(self, *args, **kwargs):
        # Superclass first computes its unchanged V31 decision with the same controls.
        row = super().study(*args, **kwargs)
        save_baseline(row, "v31", row["main"], row["checks"])
        scores = row["scores"]
        row.update(
            main=MAIN,
            checks=checks(scores),
            evidence=self._evidence,
            min_omit_one_person_skill=robustness(scores[MAIN]),
        )
        return row


class Quick(Experiment):
    EDITION = "v32quick"
    TRACKS = ("cpu",)
    FIT_LIMIT = 64
    SHORT = True
