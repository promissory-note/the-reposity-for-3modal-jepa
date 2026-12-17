"""Offline event-order probe. No test data, media or class information in features."""

import csv
import itertools
from bisect import bisect_right
from collections import defaultdict
from dataclasses import dataclass

import torch


def seconds(stamp):
    hh, mm, ss = stamp.split(":")
    return int(hh) * 3600 + int(mm) * 60 + float(ss)


@dataclass(frozen=True)
class Window:
    person: str
    video: str
    past: tuple
    elapsed: tuple
    now: float
    onset: float
    target: int
    action: int
    release: float


def windows(rows, people, ids, length=6):
    if length < 1 or set(people.values()) != {"train", "validation"}:
        raise ValueError("need a positive length and train/validation participants")
    clips = defaultdict(list)
    for r in rows:
        who = r["participant_id"]
        if who not in people:
            continue
        video = r["video_id"]
        a, b = seconds(r["start_timestamp"]), seconds(r["stop_timestamp"])
        verb = int(r["verb_class"])
        if not 0 <= a < b or not video.startswith(who + "_") or verb < 0:
            raise ValueError("bad event")
        clips[(who, video)].append(
            (a, r["narration_id"], b, ids[r["narration"].strip()], min(12, verb))
        )
    for (who, video), events in sorted(clips.items()):
        events.sort()
        starts = [r[0] for r in events]
        completed = sorted(events, key=lambda r: (r[2], r[1]))
        for i, r in enumerate(completed):
            now = r[2]
            if i + 1 < len(completed) and completed[i + 1][2] == now:
                continue
            j = bisect_right(starts, now)
            if j == len(events):
                continue
            # At each unique completion time issue one forecast. Two forecasts
            # can share a target. Never choose a cut using future labels.
            history = completed[max(0, i - length + 1) : i + 1]
            elapsed = [0.0] + [y[2] - x[2] for x, y in itertools.pairwise(history)]
            pad = length - len(history)
            t = events[j]
            yield Window(
                who,
                video,
                tuple([-1] * pad + [x[3] for x in history]),
                tuple([0.0] * pad + elapsed),
                now,
                t[0],
                t[3],
                t[4],
                t[2],
            )


def load_windows(path, cache):
    from .checkpoint import file_sha256

    if file_sha256(path) != cache["data"]:
        raise ValueError("mismatched data")
    people = cache["people"]
    ids = {v: i for i, v in enumerate(cache["texts"])}
    with open(path, encoding="utf-8") as f:
        return list(windows(csv.DictReader(f), people, ids))


def basis(raw, history, width=48):
    """Fit only on training observations, preserving repetitions as weights."""
    ids = history[history >= 0]
    freq = ids.bincount(minlength=len(raw)).double()
    x = raw.double()
    if len(ids) < 2 or not torch.isfinite(x).all():
        raise ValueError("insufficient or nonfinite features")
    mu = freq @ x / len(ids)
    train = (x - mu) * freq.sqrt()[:, None]
    val, vec = torch.linalg.eigh(train.T @ train / len(ids))
    eig = val.clamp_min(0).flip(0)
    if eig[0] <= 0:
        raise ValueError("constant training features")
    p = eig / eig.sum()
    # Regularization limits amplification of weak directions.
    w = vec.flip(1)[:, :width] / (eig[:width] + eig.mean() * 0.1).sqrt()
    return {
        "mu": mu.float(),
        "w": w.float(),
        "rank": float((-(p * p.clamp_min(1e-20).log()).sum()).exp()),
        "top": float(p[0]),
    }


def project(raw, frame):
    return ((raw - frame["mu"]) @ frame["w"]).clamp(-6, 6)
