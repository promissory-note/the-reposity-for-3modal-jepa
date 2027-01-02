"""Add a participant-calibrated spatial response without a second H4 data pass."""

from pathlib import Path

import torch

from v20.common import digest, sha
from v23d.audit import require
from v26 import bands
from v26.study import robustness
from v27 import events
from v29 import transfer
from v31 import study as grid
from v31.pipeline import save_baseline
from v32 import motion
from v32 import study as previous

from . import conditional

MAIN = "cue_learned"
EXTRA = {
    "cue_" + s
    for s in (
        "learned",
        "force",
        "average",
        "swap",
        "zero",
        "invert",
        "shift",
        "visual",
        "reverse",
    )
}


class FitInputs:
    """Observe selected fit inputs as V31 reads them. Never retain labels or other pairs."""

    def __init__(self, data, pairs):
        self.data = data
        p = [data.rows[i]["video_id"].split("_")[0] for i, _ in pairs]
        order = transfer.balanced(p, digest(p))[:64]
        self.keys = [tuple(pairs[i]) for i in order]
        self.people = [p[i] for i in order]
        self._observed = {}
        require(
            len(set(self.keys)) == 64
            and all(data.rows[i]["fold"] == "fit" for pair in self.keys for i in pair),
            "invalid fit schedule",
        )

    def __getattr__(self, name):
        return getattr(self.data, name)

    def batch(self, pair, dev):
        x, y = self.data.batch(pair, dev)
        key = tuple(pair)
        if key in self.keys:
            require(key not in self._observed, "fit re-read")
            features = events.event_inputs(x)
            self._observed[key] = {
                "cue": motion.observe(x[0]),
                **{
                    k: features[k].detach().cpu()
                    for k in ("uniform", "soft_sync", "shifted_soft")
                },
            }
        return x, y

    def finish(self, people):
        require(
            self.people == people and len(self._observed) == 64, "unmatched fit inputs"
        )
        result = {
            k: torch.cat([self._observed[pair][k] for pair in self.keys])
            for k in self._observed[self.keys[0]]
        }
        self._observed.clear()
        return result


def checks(scores):
    candidate = scores[MAIN]
    view = {**scores, previous.MAIN: candidate}
    for mode in ("shift", "visual", "reverse"):
        view["motion_" + mode] = scores["cue_" + mode]
    rules = previous.checks(view)
    for mode in ("shift", "visual", "reverse"):
        rules["beats_cue_" + mode] = rules.pop("beats_motion_" + mode)
    for k in (previous.MAIN, "motion_recent", "cue_zero", "cue_swap", "cue_invert"):
        a, b = candidate["skill_macro"], scores[k]["skill_macro"]
        rules["beats_" + k] = a is not None and b is not None and a > b
    return rules


class Experiment(previous.Experiment):
    EDITION = "v33"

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
        fitted = super().fit(models, people)
        adapted = {}
        for k in grid.DIRECTIONS:
            x = transfer.direction(features, k).double()
            require(torch.equal(bands.diff(x), models[k]["x"]), "fit order changed")
            adapted[k] = conditional.fit(x, features["cue"], models[k]["tgt"], people)
        return fitted, adapted

    def _search(self, net, data, pairs, dev):
        return super()._search(net, data.data, pairs, dev)

    def infer(self, state, x, level):
        fitted, adapted = state
        out, details = super().infer(fitted, x, level)
        self._calibration = {k: m[1] for k, m in adapted.items()}
        for mode, model in adapted.items():
            change = conditional.changes(
                model,
                transfer.direction(x, mode),
                x["history_cue"],
                controls=mode == "sync",
            )
            weight = fitted[mode][1]["blend"][2]
            gain = model[1]["gate"]
            delta = weight * bands.compose(change["learned"])
            if mode == "sync":
                base = out[grid.MAIN]
                for k, v in change.items():
                    out["cue_" + k] = base + gain * weight * bands.compose(v)
                out["cue_force"] = base + delta
                out["cue_average"] = base + model[1]["average"] * delta
                out["cue_reverse"] = out[MAIN].flip(1)
            else:
                out["cue_" + mode] = out["space_" + mode] + gain * delta
        return out, details

    @torch.no_grad()
    def study(self, net, data, fit_pairs, test_pairs, dev):
        self._capture = FitInputs(data, fit_pairs)
        try:
            row = super().study(net, self._capture, fit_pairs, test_pairs, dev)
        finally:
            self._capture = None
        save_baseline(row, "v32", row["main"], row["checks"])
        scores = row["scores"]
        row.update(
            main=MAIN,
            checks=checks(scores),
            calibration=self._calibration,
            min_omit_one_person_skill=robustness(scores[MAIN]),
        )
        return row


class Quick(Experiment):
    EDITION = "v33quick"
    TRACKS = ("cpu",)
    FIT_LIMIT = 64
    SHORT = True
