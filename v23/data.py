"""Audit H4 without recoding video. Carry one detached prefix per ordered lane."""

import argparse
import random
from collections import defaultdict
from pathlib import Path

import torch

from v20.cache import BLOCK, shard
from v20.common import digest, dump
from v21.cache import Data
from v228m.history import batch_past
from v228m.run import CACHE

from .model import Bank, detached


def manifest(raw):
    return [
        [raw.rows[i]["id"], raw.rows[j]["id"]]
        for i, j in ordered(raw, 43, len(raw.pairs))
    ]


def verify_manifest(raw, path):
    from v20.common import read

    audit = read(path / "audit.json")
    plan = manifest(raw)
    if (
        audit["cache"] != raw.key
        or audit["plan_sha"] != digest(plan)
        or plan != read(path / "fit_plan.json")
    ):
        raise ValueError("different audit/cache/schedule")


def ordered(raw, seed, steps):
    """Preserve the published pairs, only shuffle whole videos between passes."""
    groups = defaultdict(list)
    for i, j in raw.pairs:
        a, b = raw.rows[i], raw.rows[j]
        if (
            a["fold"] != "fit"
            or b["fold"] != "fit"
            or a["video_id"] != b["video_id"]
            or raw.time(j) - raw.time(i) < 5
        ):
            raise ValueError("unsafe pair")
        groups[a["video_id"]].append((i, j))
    if not groups:
        raise ValueError("no fit pairs")
    for pairs in groups.values():
        pairs.sort(key=lambda ij: raw.time(ij[0]))
    keys = sorted(groups)
    rng = random.Random(seed)
    result = []
    while len(result) < steps:
        rng.shuffle(keys)
        for key in keys:
            result.extend(groups[key])
    return result[:steps]


class Carry:
    """Rolling truncated BPTT. Recompute 32–63 s suffixes under current weights.

    A detached prefix only advances on full 32 s boundaries. Lanes must never
    share states, even though the two examples are paired for the score.
    """

    def __init__(self):
        self.lanes = {}
        self.resets = 0

    @torch.no_grad()
    def prepare(self, net, data, ids, dev):
        ar = data.archive
        chunks = []
        prefixes = []
        for lane, i in enumerate(ids):
            if data.rows[i]["fold"] != "fit":
                raise ValueError("fit only")
            key, _, end = ar.bounds(i, 0)
            prev = self.lanes.get(lane)
            if prev is None or prev[0] != key or end <= prev[1]:
                start = ar.start(key, end, end)
                state = None
                self.resets += 1
            else:
                _, last, start, state = prev
                boundary = ar.start(key, end, end - last)
                if boundary > last:
                    start, state = boundary, None
                    self.resets += 1
            if state is None:
                state = net.predictor.long_term.empty(net.position[None])
            while end - start >= 64:
                if net.arm != "reset":
                    past = batch_past([ar.interval(key, start, start + 32)], dev)
                    state = detached(net.advance(past, state)[0])
                start += 32
            self.lanes[lane] = (key, end, start, state)
            prefixes.append(state)
            chunks.append(ar.interval(key, start, end))
        return Bank(
            *(torch.cat(col, 0) for col in zip(*prefixes, strict=True))
        ), batch_past(chunks, dev)


def inventory(raw):
    """Fit/search only. Read registered blocks with the upstream hash check."""
    records = []
    summary = {}
    seen = {}
    for r in raw.rows:
        subject = r["video_id"].split("_")[0]
        if seen.setdefault(subject, r["fold"]) != r["fold"]:
            raise ValueError("participant leakage")
    for fold in ("fit", "search"):
        groups = defaultdict(list)
        for i, r in enumerate(raw.rows):
            if r["fold"] == fold:
                groups[r["video_id"]].append(i)
        durations = []
        words = windows = 0
        for key, ids in sorted(groups.items()):
            if not key.replace("_", "").isalnum():
                raise ValueError("video id")
            segments = []
            parts = {
                m: {
                    int(Path(p).stem) for p in raw.checks if p.startswith(f"{m}/{key}/")
                }
                for m in ("video", "audio")
            }
            if parts["video"] != parts["audio"]:
                raise ValueError("unpaired AV shard " + key)
            for p in sorted(parts["video"]):
                n = None
                for m, width in enumerate(raw.dims[:2]):
                    z = raw.block(shard(("video", "audio")[m], key, p))
                    if (
                        z.ndim != 3
                        or z.shape[1:] != (4, width)
                        or not 0 < len(z) <= BLOCK
                        or n not in (None, len(z))
                        or not torch.isfinite(z).all()
                    ):
                        raise ValueError("invalid AV shard " + key)
                    n = len(z)
                start = p * BLOCK
                if segments and start == segments[-1][1]:
                    segments[-1][1] = start + n
                else:
                    segments.append([start, start + n])
            events = raw.events[key]
            for j in range(0, len(events), BLOCK):
                z = raw.block(shard("text", key, j // BLOCK))
                if (
                    z.shape != (min(BLOCK, len(events) - j), raw.dims[2])
                    or not torch.isfinite(z).all()
                ):
                    raise ValueError("invalid text shard " + key)
            if any(not (0 <= a < b) for a, b in events):
                raise ValueError("caption time")
            for i in ids:
                r = raw.rows[i]
                t = raw.time(i)
                if not any(a <= t - 4 and t + 4 <= b for a, b in segments):
                    raise ValueError("gap inside input/target " + r["id"])
                carry = r.get("carry_id")
                past = r["past_ids"]
                future = r["onset_ids"]
                if (
                    any(
                        j < 0 or not t - 4 <= events[j][0] < events[j][1] <= t
                        for j in past
                    )
                    or any(j < 0 or not t <= events[j][0] < t + 4 for j in future)
                    or (
                        carry is not None
                        and (
                            carry < 0
                            or past
                            or events[carry][0] < t - 60
                            or events[carry][1] > t
                        )
                    )
                ):
                    raise ValueError("caption leakage " + r["id"])
                words += bool(past or carry is not None)
                windows += 1
            durations.extend(b - a for a, b in segments)
            records.append(
                {"fold": fold, "video": key, "segments": segments, "windows": len(ids)}
            )
        summary[fold] = {
            "videos": len(groups),
            "windows": windows,
            "history_text": words,
            "seconds": sum(durations),
            "max_seconds": max(durations, default=0),
            "segments": len(durations),
            "segments_at_least": {
                str(t): sum(v >= t for v in durations) for t in (60, 300, 900, 1800)
            },
        }
    return {"cache": raw.key, "summary": summary, "records": records}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cache", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    if (
        a.out.exists()
        or a.out.is_symlink()
        or a.out.resolve().is_relative_to(a.cache.resolve())
    ):
        p.error("fresh audit directory outside cache required")
    raw = Data(a.cache)
    if raw.key != CACHE:
        p.error("use the published V21.2 H4 cache")
    report = inventory(raw)
    raw.partition([r for r in raw.rows if r["future"][0] % 4 == 0])
    plan = manifest(raw)
    report.update(stride4_pairs=len(plan), plan_sha=digest(plan))
    a.out.mkdir(parents=True)
    dump(a.out / "fit_plan.json", plan)
    dump(a.out / "audit.json", report)
    print(report["summary"], len(plan), flush=True)


if __name__ == "__main__":
    main()
