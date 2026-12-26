"""Bounded lazy shard reads, participant separation and paired same-video supervision."""

import itertools
import math
import random
from collections import defaultdict
from functools import lru_cache

import torch

from .cache import BLOCK, VERSION, shard
from .common import DIMS, FOLDS, FUTURE_SECONDS, digest, load, read, sha


class Data:
    def __init__(self, root, *, allow_fixture=False):
        self.root = root
        index = read(root / "index.json")
        self.synthetic = index["synthetic"]
        if index["version"] != VERSION or (index["synthetic"] and not allow_fixture):
            raise ValueError("wrong cache")
        self.dims = tuple(index["dims"])
        if self.dims != DIMS:
            raise ValueError("encoder dimensions")
        self.key = digest(index)
        self.checks = index["checks"]
        self.events = index["events"]
        self.checked = set()
        self.partition(index["rows"])

    def partition(self, rows):
        self.rows = rows
        self.pools = {f: defaultdict(list) for f in FOLDS}
        seen = set()
        persons = {}
        for i, r in enumerate(rows):
            k = r["video_id"]
            site = k.split("_")[0]
            fold = r["fold"]
            if persons.setdefault(site, fold) != fold or r["id"] in seen:
                raise ValueError("source or window leakage")
            seen.add(r["id"])
            self.pools[fold][k].append(i)
        if not all(self.pools.values()):
            raise ValueError("empty fold")
        self.pairs = []
        for ids in self.pools["fit"].values():
            ids = sorted(ids, key=self.time)
            for j, i in enumerate(ids):
                for d in (1, 2, 3, 5, 8, 13, 21, 34):
                    if j + d < len(ids) and self.time(ids[j + d]) - self.time(i) >= 5:
                        self.pairs.append((i, ids[j + d]))
                        break
        if not self.pairs:
            raise ValueError("need nonoverlapping training pairs")

    def time(self, i):
        return self.rows[i]["future"][0]

    @lru_cache(maxsize=64)
    def block(self, name):
        path = self.root / name
        if (
            not path.resolve().is_relative_to(self.root.resolve())
            or name not in self.checks
        ):
            raise ValueError("unknown shard")
        if name not in self.checked:
            if sha(path) != self.checks[name]:
                raise ValueError("damaged shard " + name)
            self.checked.add(name)
        return load(path).float()

    def sample(self, i, *, history_only=False):
        row = self.rows[i]
        k = row["video_id"]
        t = self.time(i)

        def get(m, n):
            return self.block(shard(m, k, n // BLOCK))[n % BLOCK]

        def side(start, end, history):
            av = [
                torch.cat([get(m, n) for n in range(start, end)])
                for m in ("video", "audio")
            ]
            z = torch.zeros((end - start) * 4, self.dims[2])
            count = torch.zeros(len(z))
            for idx in row["past_ids" if history else "onset_ids"]:
                a, b = self.events[k][idx]
                if not (start <= a < end and a < b and (not history or b <= end)):
                    raise ValueError("annotation leak")
                j = math.ceil((b - start) * 4) - 1 if history else int((a - start) * 4)
                z[j] += get("text", idx)
                count[j] += 1
            if history and not row["past_ids"] and row.get("carry_id") is not None:
                # Carry the latest completed caption into the last history bin so
                # windows without a new event still receive causal text context.
                j = len(z) - 1
                z[j] += get("text", row["carry_id"])
                count[j] += 1
            mask = torch.ones(len(z), 3, dtype=torch.bool)
            mask[:, 2] = count > 0
            return (*av, z / count.clamp_min(1)[:, None], mask)

        past = side(t - 4, t, True)
        return past if history_only else (past, side(t, t + FUTURE_SECONDS, False))

    def batch(self, ids, device):
        return tuple(
            tuple(torch.stack(cols).to(device) for cols in zip(*side, strict=True))
            for side in zip(*(self.sample(i) for i in ids), strict=True)
        )

    def schedule(self, seed, steps):
        rng = random.Random(seed)
        ids = list(self.pairs)
        for j in range(steps):
            if j % len(ids) == 0:
                rng.shuffle(ids)
            yield ids[j % len(ids)]

    def evaluation(self, fold, cap):
        if fold == "fit":
            raise ValueError("held-out only")
        groups = []
        for k, ids in sorted(self.pools[fold].items()):
            order = sorted(ids, key=self.time)
            if self.time(order[-1]) - self.time(order[0]) >= 5:
                groups.append(order)
        if not groups:
            raise ValueError("need at least two windows 5s apart in " + fold)
        if cap and cap < 2 * len(groups):
            raise ValueError("increase --cap to cover every video")
        out = []
        for ids in groups:
            n = min(len(ids), cap // len(groups)) if cap else len(ids)
            out.extend(ids[round(i * (len(ids) - 1) / (n - 1))] for i in range(n))
        return out


class Demo(Data):
    def __init__(self):
        self.synthetic = True
        self.dims = (24, 16, 32)
        self.key = digest(["synthetic-20.5", self.dims])
        self.partition(
            [
                dict(
                    id=f"{f}_{g}_{i}",
                    fold=f,
                    video_id=f"{f}{g}_0",
                    future=[5 * i + 4, 5 * i + 4 + FUTURE_SECONDS],
                )
                for f, g, i in itertools.product(FOLDS, range(3), range(8))
            ]
        )
        gen = torch.Generator().manual_seed(100)
        self.maps = [torch.randn(6, d, generator=gen) for d in self.dims]

    def sample(self, i):
        g = torch.Generator().manual_seed(300 + i)
        x = torch.randn(1, 6, generator=g) + torch.linspace(-1, 1, 20)[
            :, None
        ] * torch.randn(1, 6, generator=g)
        parts = [
            x @ w + 0.1 * torch.randn(20, w.size(1), generator=g) for w in self.maps
        ]
        mask = torch.ones(20, 3, dtype=torch.bool)
        mask[:, 2] = False
        if i % 6:
            mask[3::4, 2] = True
        parts[2][~mask[:, 2]] = 0
        return tuple(z[:16] for z in parts + [mask]), tuple(
            z[16:] for z in parts + [mask]
        )
