"""Add a history reliability comparison to V27 without extra model calls."""

from pathlib import Path

import torch

from v20.common import digest, sha
from v23d.audit import require
from v26.study import checks, collect, robustness, score
from v27 import study as previous

from . import reliability


class Experiment:
    EDITION = "v28"

    def __init__(self):
        self._bank = None
        self._key = None
        self._hits = 0

    @staticmethod
    def contract():
        return digest(
            [
                previous.contract(),
                {p.name: sha(p) for p in sorted(Path(__file__).parent.glob("*.py"))},
            ]
        )

    def _search(self, net, data, pairs, dev):
        # Cache is local to a single run with one fixed D0 and immutable data.
        key = (id(net), id(data), str(dev), tuple(map(tuple, pairs)))
        if self._bank is None:
            self._bank = collect(
                net, data, pairs, dev, "search", extra=reliability.inputs
            )
            self._key = key
        else:
            require(self._key == key, "different search layout or model")
            self._hits += 1
        return self._bank

    @torch.no_grad()
    def study(self, net, data, fit_pairs, test_pairs, dev, *, on_fit=None):
        row, x, y, people, preds = previous.evaluate(
            net, data, fit_pairs, test_pairs, dev, self._search, on_fit=on_fit
        )
        extra, g = reliability.predict(x, preds)
        scores = row["scores"]
        scores.update(score(extra, y, people))
        main = "history_mix"
        rules = checks(scores, main)
        value = scores[main]["skill_macro"]
        for k in (
            "aligned",
            "silent",
            "guarded",
            "history_shift",
            "history_fixed",
            "history_reverse",
            row["v26_main"],
        ):
            other = scores[k]["skill_macro"]
            rules["beats_" + k] = (
                value is not None and other is not None and value > other
            )
        reused = len(test_pairs) if self._hits else 0
        row.update(
            v27_checks=row["checks"],
            v27_main=row["main"],
            main=main,
            checks=rules,
            v27_min_omit_one_person_skill=row["min_omit_one_person_skill"],
            min_omit_one_person_skill=robustness(scores[main]),
            reliability=reliability.detail(x, g),
            reused_search_batches=reused,
            backbone_batches=row["backbone_batches"]
            - (reused if net is not None else 0),
        )
        return row
