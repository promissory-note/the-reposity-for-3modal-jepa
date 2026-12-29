"""Matched H4/H10 views. Targets are fetched separately from model inputs."""

import bisect
import math
import random
from collections import defaultdict

import torch

from v20.cache import BLOCK, shard
from v20.common import digest
from v228m.run import CAP

FAR = (6, 8, 10)
GAP = 14  # two nonoverlapping [t-4,t+10) windows, not independent video sources


def paired(data, ids):
    groups = defaultdict(list)
    for i in ids:
        groups[data.rows[i]["video_id"]].append(i)
    pairs = []
    for key in sorted(groups):
        group = sorted(groups[key], key=data.time)
        stamps = [data.time(i) for i in group]
        for t, i in zip(stamps, group, strict=True):
            j = bisect.bisect_left(stamps, t + GAP)
            if j < len(group):
                pairs.append((i, group[j]))
    return pairs


class Matched:
    """Change only fit sampling. Preserve the original V23 search ids and scorer."""

    def __init__(self, windows, records, *, ages=False):
        self.windows = windows
        self.ages = ages
        bounds = {(r["fold"], r["video"]): r["segments"] for r in records}
        self.valid = set()
        self.events_by_start = {}
        fit = []
        for i, row in enumerate(self.rows):
            fold, key = row["fold"], row["video_id"]
            if fold not in ("fit", "search"):
                continue
            t = self.time(i)
            if any(a <= t - 4 and t + 10 <= b for a, b in bounds[fold, key]):
                self.valid.add(i)
                if fold == "fit":
                    fit.append(i)
            if key not in self.events_by_start:
                self.events_by_start[key] = sorted(
                    (a, j) for j, (a, b) in enumerate(self.events[key])
                )
        self.pairs = paired(self, fit)
        ids = self.evaluation("search", CAP)
        self.search = [i for i in ids if i in self.valid]
        self.contrasts = paired(self, self.search)
        if not self.pairs or not self.contrasts:
            raise ValueError(
                "H10 coverage too low: need contiguous fit and search pairs 14s apart"
            )
        self.report = {
            "cache": self.key,
            "fit_eligible": len(fit),
            "epoch_steps": len(self.pairs),
            "unique_fit": len({i for pair in self.pairs for i in pair}),
            "fit_plan": digest(self.pairs),
            "legacy_search": len(ids),
            "matched_search": len(self.search),
            "search_pairs": len(self.contrasts),
            "participants": len(
                {self.rows[i]["video_id"].split("_")[0] for i in self.search}
            ),
            "targets": digest([self.key, self.search, self.contrasts, FAR]),
        }

    def __getattr__(self, name):
        return getattr(self.windows, name)

    def schedule(self, seed, steps):
        order = self.pairs.copy()
        rng = random.Random(seed)
        for j in range(steps):
            if not j % len(order):
                rng.shuffle(order)
            yield order[j % len(order)]

    def stamp(self, x, ids):
        if not self.ages:
            return x
        # H4 skip has no side features. Use the existing three side positions
        # so V23's wrong-caption scorer also transfers the donor time metadata.
        if len(x) != 4:
            raise ValueError("expected the frozen skip front")
        z = torch.zeros(len(ids), 16, 2)
        for lane, i in enumerate(ids):
            row = self.rows[i]
            t = self.time(i)
            events = self.events[row["video_id"]]
            for j in row["past_ids"]:
                start, end = events[j]
                if not t - 4 <= start < end <= t:
                    raise ValueError("unfinished history")
                slot = math.ceil(4 * (end - (t - 4))) - 1
                z[lane, slot, 0] = max(float(z[lane, slot, 0]), t - end)
            carry = row.get("carry_id")
            if carry is not None:
                a, b = events[carry]
                if row["past_ids"] or not t - 60 <= a < b <= t:
                    raise ValueError("invalid carry")
                z[lane, -1] = torch.tensor([t - b, 1.0])
        z = z.to(x[0].device)
        return (*x, torch.zeros_like(z), torch.zeros_like(z), z)

    def batch(self, ids, dev):
        if any(self.rows[i]["fold"] not in ("fit", "search") for i in ids):
            raise ValueError("no holdout access")
        x, y = self.windows.batch(ids, dev)
        return (*self.stamp(x[:-1], ids), x[-1]), y

    def recent(self, i, dev):
        if self.rows[i]["fold"] not in ("fit", "search"):
            raise ValueError("no holdout access")
        return self.stamp(self.windows.recent(i, dev), [i])

    def far(self, ids, dev):
        """AV means over raw four bins. Text uses onset in the target second."""

        def one(i):
            if i not in self.valid:
                raise ValueError("no contiguous H10 future")
            key = self.rows[i]["video_id"]
            t = self.time(i)

            def get(m, j):
                return self.block(shard(m, key, j // BLOCK))[j % BLOCK].float()

            av = [
                torch.stack([get(m, t + h - 1).mean(0) for h in FAR])
                for m in ("video", "audio")
            ]
            text = torch.zeros(3, self.dims[2])
            mask = torch.ones(3, 3, dtype=torch.bool)
            events = self.events_by_start[key]
            for s, h in enumerate(FAR):
                lo = bisect.bisect_left(events, (t + h - 1,))
                hi = bisect.bisect_left(events, (t + h,))
                mask[s, 2] = hi > lo
                if hi > lo:
                    text[s] = torch.stack(
                        [get("text", j) for _, j in events[lo:hi]]
                    ).mean(0)
            return *av, text, mask

        return tuple(
            torch.stack(v).to(dev) for v in zip(*(one(i) for i in ids), strict=True)
        )
