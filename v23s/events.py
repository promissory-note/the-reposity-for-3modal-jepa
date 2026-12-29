"""CPU test on standalone annotated actions from the historical fit participants."""

import argparse
import bisect
import csv
import json
import math
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

import torch
import torch.nn.functional as F

from scripts.v20_audit import seconds
from v20.common import digest, read, sha

from .pairs import assignment, pair_indices, summarize

ROOT = Path(__file__).resolve().parents[1]
SPLIT = ROOT / "reports/v18/run_20261221_161530/train/inputs.json"


@dataclass(frozen=True, order=True)
class Event:
    start: float
    end: float
    name: str
    verb: int


@dataclass(frozen=True)
class Case:
    video: str
    t: int
    history: tuple[Event, ...]
    target: Event

    @property
    def person(self):
        return self.video.split("_")[0]


def read_inputs(csv_path, cache):
    ref = read(ROOT / "reports/HADES_V7.json")
    expected = ref["seeds"][0]["data"]
    if sha(csv_path) != expected:
        raise ValueError("expected V7 EPIC_100_train.csv")
    split = read(SPLIT)["split"]
    people = {p.removeprefix("EPIC:") for p in split["fit"]}
    if len(people) != 13 or set(split["fit"]) & set(split["search"] + split["guard"]):
        raise ValueError("invalid historical training split")
    groups = defaultdict(set)
    with csv_path.open(encoding="utf-8-sig", newline="") as f:
        for r in csv.DictReader(f):
            if r["participant_id"] not in people:
                continue
            key = r["video_id"]
            start, end = seconds(r["start_timestamp"]), seconds(r["stop_timestamp"])
            name = r["narration"].strip()
            if not key.startswith(r["participant_id"] + "_"):
                raise ValueError("participant mismatch")
            if name and start < end:
                groups[key].add(Event(start, end, name, int(r["verb_class"])))
    # This historical lookup encodes each phrase on its own, with no sequence,
    # trained projection, corpus mean, or trainable classification vocabulary.
    pack = torch.load(cache, map_location="cpu", weights_only=True)
    if (
        pack["metadata"] != ref["arc_float32"]["model"]["model"]
        or pack["data"] != expected
    ):
        raise ValueError("wrong teacher or annotation revision")
    ids = {s: i for i, s in enumerate(pack["texts"])}
    names = sorted({e.name for events in groups.values() for e in events})
    vec = pack["vectors"][[ids[s] for s in names]].float()
    if (
        vec.shape != (len(names), 896)
        or not torch.isfinite(vec).all()
        or (vec.norm(dim=1) < 1e-6).any()
    ):
        raise ValueError("invalid caption features")
    return groups, dict(zip(names, F.normalize(vec).unbind(), strict=True))


def windows(groups, horizon):
    if horizon not in (1, 4, 10):
        raise ValueError("unknown horizon")
    for k in sorted(groups):
        events = sorted(groups[k])
        starts = [e.start for e in events]
        for t in range(4, math.floor(max(e.end for e in events)) - horizon + 1, 4):
            first = bisect.bisect_left(starts, t + horizon - 1)
            if first == len(events) or events[first].start >= t + horizon:
                continue
            history = tuple(
                sorted(
                    (
                        e
                        for e in events[
                            bisect.bisect_left(starts, t - 60) : bisect.bisect_left(
                                starts, t
                            )
                        ]
                        if e.end <= t
                    ),
                    key=lambda e: e.end,
                )
            )
            if history:
                yield Case(k, t, history, events[first])


def features(rows, table):
    last, short, long = [], [], []
    for row in rows:
        if any(not row.t - 60 <= e.start < e.end <= row.t for e in row.history):
            raise ValueError("future text in history")
        z = torch.stack([table[e.name] for e in row.history])
        fresh = [i for i, e in enumerate(row.history) if e.start >= row.t - 4]
        last.append(z[-1])
        short.append(z[fresh].mean(0) if fresh else z[-1])
        long.append(z.mean(0))
    return {
        k: F.normalize(torch.stack(x))
        for k, x in zip(("last", "short", "long"), (last, short, long), strict=True)
    }


def project(x, y, test, pairs=None):
    """Primal ridge. Fix regularization by the training trace, no held-out selection."""
    mx, my = x.mean(0), y.mean(0)
    if pairs is None:
        a, b = x - mx, y - my
    else:
        i, j = pairs.T
        if not len(i):
            raise ValueError("no training contrasts")
        a, b = x[i] - x[j], y[i] - y[j]
    gram = a.T @ a
    penalty = gram.trace().clamp_min(1e-6) / 128
    gram.diagonal().add_(penalty)
    coef = torch.linalg.solve(gram.double(), (a.T @ b).double()).float()
    return (test - mx) @ coef + my


def match(rows):
    return pair_indices([r.video for r in rows], [r.t for r in rows])


def novel_mask(rows, pairs):
    # Neither candidate may occur in either history. Always apply after pairing.
    def ok(a, b):
        names = {e.name.casefold() for r in (a, b) for e in r.history}
        return (
            a.target.name.casefold() not in names
            and b.target.name.casefold() not in names
        )

    return torch.tensor(
        [ok(rows[i], rows[j]) for i, j in pairs.tolist()], dtype=torch.bool
    )


def crossfit(rows, table):
    people = sorted({r.person for r in rows})
    x = features(rows, table)
    truth = torch.stack([table[r.target.name] for r in rows])
    preds = {
        **x,
        **{
            k: torch.empty_like(truth)
            for k in (
                "constant",
                "shrink_short",
                "two_timescales",
                "ridge_short",
                "ridge_long",
                "paired_short",
            )
        },
    }
    verbs = {k: torch.zeros(len(rows)) for k in preds}
    reference = {
        k: torch.zeros(len(rows))
        for k in ("majority", "gold_caption_decoder", "direct_short", "direct_long")
    }
    folds = []
    for f in range(3):
        held = people[f::3]
        train = [i for i, r in enumerate(rows) if r.person not in held]
        test = [i for i, r in enumerate(rows) if r.person in held]
        if not train or not test:
            raise ValueError("need at least three distinct participants")
        pairs = match([rows[i] for i in train])
        y = truth[train]
        folds.append(
            {
                "held": held,
                "train": len(train),
                "test": len(test),
                "train_pairs": len(pairs),
            }
        )
        mu = y.mean(0)
        preds["constant"][test] = mu
        # Shared translation and positive scaling cannot change within-fold
        # assignments (up to numerical ties). This deliberately tests shrinkage.
        z = torch.stack([x["short"], x["long"]], -1).double()
        z = z - z[train].mean(0)
        a = z[train].reshape(-1, 2)
        gram = a.T @ a
        target = a.T @ (y - mu).double().flatten()
        scale = (target[0] / gram[0, 0].clamp_min(1e-9)).clamp(0, 1)
        coef = torch.linalg.solve(gram + 1e-8 * torch.eye(2), target)
        preds["shrink_short"][test] = mu + (z[test, :, 0] * scale).float()
        preds["two_timescales"][test] = mu + (z[test] @ coef).float()
        folds[-1].update(shrinkage=scale.item(), two_timescales=coef.tolist())
        for k, source, p in (
            ("ridge_short", "short", None),
            ("ridge_long", "long", None),
            ("paired_short", "short", pairs),
        ):
            z = x[source]
            preds[k][test] = project(z[train], y, z[test], p)
        # Only evaluation probes use action classes. Unseen verbs count as misses.
        classes, label = torch.tensor([rows[j].target.verb for j in train]).unique(
            return_inverse=True
        )
        gold = torch.tensor([rows[j].target.verb for j in test])
        for key in ("short", "long"):
            logits = project(x[key][train], F.one_hot(label).float(), x[key][test])
            reference["direct_" + key][test] = (
                classes[logits.argmax(1)] == gold
            ).float()
        readout = project(
            y,
            F.one_hot(label).float(),
            torch.cat([z[test] for z in preds.values()] + [truth[test]]),
        )
        reference["majority"][test] = (
            classes[label.bincount().argmax()] == gold
        ).float()
        reference["gold_caption_decoder"][test] = (
            classes[readout[-len(test) :].argmax(1)] == gold
        ).float()
        for name, logits in zip(
            preds, readout[: -len(test)].split(len(test)), strict=True
        ):
            verbs[name][test] = (classes[logits.argmax(1)] == gold).float()
    pairs = match(rows)
    novel = novel_mask(rows, pairs)
    who = [r.person for r in rows]
    pwho = [who[i] for i in pairs[:, 0]]
    nwho = [p for p, ok in zip(pwho, novel, strict=True) if ok]
    scores = {}
    for name, z in preds.items():
        choice, _ = assignment(z, truth, pairs)
        scores[name] = {
            "squared_distance": summarize((z - truth).square().sum(1), who),
            "assignment": summarize(choice, pwho),
            "novel": summarize(choice[novel], nwho),
            "verb_top1": summarize(verbs[name], who),
        }
    return {
        "windows": len(rows),
        "pairs": len(pairs),
        "novel": int(novel.sum()),
        "folds": folds,
        "layout": digest([(r.video, r.t) for r in rows]),
        "scores": scores,
        "decoder_controls": {k: summarize(v, who) for k, v in reference.items()},
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--csv", type=Path, required=True)
    parser.add_argument("--cache", type=Path, required=True)
    a = parser.parse_args()
    groups, table = read_inputs(a.csv, a.cache)
    result = {
        "task": "fit-only annotation simulation, no V23 checkpoint",
        "torch": str(torch.__version__),
        "csv_sha": sha(a.csv),
        "cache_sha": sha(a.cache),
        "split_sha": sha(SPLIT),
        "videos": len(groups),
        "events": sum(map(len, groups.values())),
        "captions": len(table),
        "horizons": {},
    }
    for horizon in (1, 4, 10):
        result["horizons"][horizon] = crossfit(list(windows(groups, horizon)), table)
    print(json.dumps(result, allow_nan=False, indent=2))


if __name__ == "__main__":
    main()
