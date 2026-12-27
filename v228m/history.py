"""One-second slices of the original H4 cache, strictly before the 4 s front end."""

import bisect
import math
from functools import lru_cache
from typing import NamedTuple

import torch

from v20.cache import BLOCK, shard
from v21.assets import DIMS


class Past(NamedTuple):
    video: torch.Tensor
    audio: torch.Tensor
    text: torch.Tensor
    live: torch.Tensor

    @property
    def lengths(self):
        return self.live.any(-1).sum(1)

    def tail(self, n):
        # Archive is right padded, so the last real second depends on the row.
        if n < 0:
            raise ValueError("negative duration")
        n = min(n, self.live.size(1))
        j = (
            torch.arange(n, device=self.live.device)[None]
            + (self.lengths - n).clamp_min(0)[:, None]
        )
        b = torch.arange(len(self.live), device=j.device)[:, None]
        return Past(*(z[b, j] for z in self))

    def shuffled(self, seed):
        # One permutation per row shared by the three modalities.
        order = []
        gen = torch.Generator().manual_seed(seed)
        for n in self.lengths.tolist():
            order.append(
                torch.cat(
                    [
                        torch.randperm(n, generator=gen),
                        torch.arange(n, self.live.size(1)),
                    ]
                )
            )
        j = torch.stack(order).to(self.live.device)
        b = torch.arange(len(j), device=j.device)[:, None]
        return Past(*(z[b, j] for z in self))


def batch_past(rows, dev):
    width = max(len(row.live) for row in rows)

    def pad(values):
        out = values[0].new_zeros((len(rows), width, values[0].shape[-1]))
        for target, value in zip(out, values, strict=True):
            target[: len(value)] = value
        return out.to(dev)

    return Past(*(pad(col) for col in zip(*rows, strict=True)))


class Archive:
    """No mutable recurrent state in the dataset. Original shards retain their hash checks."""

    def __init__(self, raw):
        self.raw = raw
        self.ends = {
            k: sorted((end, j) for j, (_, end) in enumerate(events))
            for k, events in raw.events.items()
        }
        # Cache only pooled observations, never outputs of a trainable layer.
        self.av = lru_cache(maxsize=256)(self._av)

    def _av(self, m, key, part):
        z = self.raw.block(shard(m, key, part))
        if z.ndim != 3 or z.size(1) != 4:
            raise ValueError("invalid H4 block")
        return z.float().mean(1)

    def start(self, key, end, seconds):
        # Only allow a contiguous available suffix. A damaged registered file still fails.
        start = max(0, end - seconds)
        cursor = end
        while cursor > start:
            part = (cursor - 1) // BLOCK
            if any(
                shard(m, key, part) not in self.raw.checks for m in ("video", "audio")
            ):
                break
            cursor = max(start, part * BLOCK)
        return cursor

    def interval(self, key, start, end):
        if not (0 <= start <= end):
            raise ValueError("invalid bounds")
        n = end - start
        video, audio, text = [torch.zeros(n, d) for d in DIMS]
        live = torch.zeros(n, 3, dtype=torch.bool)
        live[:, :2] = True
        for part in range(start // BLOCK, (end + BLOCK - 1) // BLOCK):
            base = part * BLOCK
            left = max(start, base)
            right = min(end, base + BLOCK)
            if left >= right:
                continue
            for m, result in (("video", video), ("audio", audio)):
                src = self.av(m, key, part)[left - base : right - base]
                if len(src) != right - left:
                    raise ValueError("truncated H4 block")
                result[left - start : right - start] = src
        # Completion time, not onset: (start, end]. Never synthesize repeated carry tokens.
        events = self.ends[key]
        lo = bisect.bisect_right(events, (start, math.inf))
        hi = bisect.bisect_right(events, (end, math.inf))
        counts = torch.zeros(n)
        for finish, j in events[lo:hi]:
            a, b = self.raw.events[key][j]
            if not 0 <= a < b == finish <= end:
                raise ValueError("invalid caption")
            slot = math.ceil(finish) - 1 - start
            text[slot] += self.raw.block(shard("text", key, j // BLOCK))[j % BLOCK]
            counts[slot] += 1
        live[:, 2] = counts > 0
        return Past(video, audio, text / counts.clamp_min(1)[:, None], live)

    def bounds(self, i, seconds):
        row = self.raw.rows[i]
        if row["fold"] not in ("fit", "search"):
            raise ValueError("not a study fold")
        key = row["video_id"]
        end = self.raw.time(i) - 4
        if end < 0:
            raise ValueError("invalid window")
        return key, self.start(key, end, seconds), end

    def get(self, i, seconds):
        return self.interval(*self.bounds(i, seconds))


class Windows:
    def __init__(self, front, archive, horizon):
        if horizon < 4:
            raise ValueError("total horizon includes the latest 4s")
        self.front = front
        self.archive = archive
        self.seconds = horizon - 4

    def __getattr__(self, key):
        return getattr(self.front, key)

    def batch(self, ids, device):
        rows = [self.archive.get(i, self.seconds) for i in ids]
        x, y = self.front.batch(ids, device)
        return (*x, batch_past(rows, device)), y

    def recent(self, i, dev):
        # Streaming read does not even load a future target.
        raw = self.archive.raw
        x = raw.sample(i, history_only=True)
        if self.front is not raw:
            x = (*x, *(self.front.extra(i, m) for m in ("video", "audio", "text")))
        return tuple(z[None].to(dev) for z in x)
