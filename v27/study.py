"""V27 adds aligned pooling without another backbone call or new data split."""

from pathlib import Path

import torch

from v20.common import digest, sha
from v23d.audit import require
from v26 import bands
from v26.study import checks, collect, robustness, score, validate

from . import events

EDITION = "v27"


def contract():
    return digest({p.name: sha(p) for p in sorted(Path(__file__).parent.glob("*.py"))})


@torch.no_grad()
def evaluate(net, data, fit_pairs, test_pairs, dev, load_search, *, on_fit=None):
    validate(data, fit_pairs, test_pairs)
    if net is not None:
        require(
            not net.training and not any(p.requires_grad for p in net.parameters()),
            "frozen JEPA required",
        )
    elif dev.type != "cpu":
        raise ValueError("raw track runs on CPU")
    xf, yf, pf = collect(net, data, fit_pairs, dev, "fit", extra=events.event_inputs)
    if on_fit is not None:
        on_fit(xf, yf, pf)
    base = bands.fit(xf, yf, pf)
    event = events.fit(xf, yf, pf)
    x, y, people = load_search(net, data, test_pairs, dev)
    preds = bands.predict(base, x)
    preds.update(events.predict(event, x, preds["flat"]))
    scores = score(preds, y, people)
    main = "aligned"
    stats = scores[main]
    rules = checks(scores, main)
    for other in (
        "silent",
        "misaligned",
        "event_reverse",
        "event_shuffle",
        base["main"],
    ):
        v = scores[other]["skill_macro"]
        rules["beats_" + other] = (
            v is not None
            and stats["skill_macro"] is not None
            and stats["skill_macro"] > v
        )
    row = {
        "main": main,
        "checks": rules,
        "scores": scores,
        "v26_main": base["main"],
        "v26_checks": checks(scores, base["main"]),
        "min_omit_one_person_skill": robustness(stats),
        "v26_gain": {k: g.tolist() for k, (_, g) in base["models"].items()},
        "event_gain": {k: g.tolist() for k, (_, _, g) in event[0].items()},
        "weights": {
            k: {"order": list(events.POOLS[k]), "band_weights": w.tolist()}
            for k, w in event[2].items()
        },
        "fit_fold_counts": torch.bincount(bands.folds(pf)).tolist(),
        "fit_participants": len(set(pf)),
        "search_participants": len(set(people)),
        "backbone_batches": 0 if net is None else len(fit_pairs) + len(test_pairs),
    }

    return row, x, y, people, preds


def study(net, data, fit_pairs, test_pairs, dev):
    def load_search(net, data, pairs, dev):
        return collect(net, data, pairs, dev, "search", extra=events.event_inputs)

    return evaluate(net, data, fit_pairs, test_pairs, dev, load_search)[0]
