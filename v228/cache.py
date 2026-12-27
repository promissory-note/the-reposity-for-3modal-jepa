"""Additive, bounded, content-checked storage for history features only."""

import gc
import math
import shutil
from collections import defaultdict
from functools import lru_cache
from pathlib import Path

import torch

from v20.cache import BLOCK, checked, encode, shard
from v20.common import MODES, digest, dump, load, read, save, sha
from v21.assets import ASSET_KEY, verify
from v21.cache import VERSION

from .features import WIDTHS, acoustic, caption_encoder, video_encoder


def completed(data, i):
    r = data.rows[i]
    key = r["video_id"]
    t = data.time(i)
    for j in r["past_ids"]:
        a, b = data.events[key][j]
        if not t - 4 <= a < b <= t:
            raise ValueError("future or invalid text in history")
        yield j, math.ceil((b - t + 4) * 4) - 1
    j = r.get("carry_id")
    if j is not None:
        a, b = data.events[key][j]
        if r["past_ids"] or not t - 60 <= a < b <= t:
            raise ValueError("invalid carry")
        yield j, 15


def plan(data, ids):
    blocks = defaultdict(set)
    for i in sorted(set(ids)):
        row = data.rows[i]
        if row["fold"] not in ("fit", "search"):
            raise ValueError("holdout not allowed")
        k = row["video_id"]
        if not k.replace("_", "").isalnum():
            raise ValueError("unsafe video id")
        for s in range(data.time(i) - 4, data.time(i)):
            for m in MODES[:2]:
                blocks[m, k, s // BLOCK].add(s)
        for j, _ in completed(data, i):
            blocks["text", k, j // BLOCK].add(j)
    return {k: sorted(v) for k, v in sorted(blocks.items())}


def estimate(blocks):
    return sum(
        len(v) * WIDTHS[MODES.index(m)] * (1 if m == "text" else 4) * 2 + 4096
        for (m, _, _), v in blocks.items()
    )


def validate_inputs(data, audit, assets, blocks):
    # Require the exact audit used for V21, including narration types and timestamps.
    expected = digest(
        [
            VERSION,
            ASSET_KEY,
            sha(audit / "V20_DATA_INVENTORY.json"),
            sha(audit / "windows.jsonl"),
        ]
    )
    if expected != read(data.root / "identity.json"):
        raise ValueError("not the source audit for this H4 cache")
    files, rows = checked(audit)
    if rows != data.rows:
        raise ValueError("window mismatch")
    verify(assets)
    for k in sorted({b[1] for b in blocks}):
        d = files[k]
        if [x[:2] for x in d["events"]] != data.events[k] or sha(d["file"]) != d[
            "sha256"
        ]:
            raise ValueError("changed source: " + k)
    return files


def signature(data, blocks):
    return digest(
        [
            data.key,
            ASSET_KEY,
            WIDTHS,
            sha(Path(__file__)),
            sha(Path(__file__).with_name("features.py")),
            [[*key, values] for key, values in blocks.items()],
        ]
    )


@torch.no_grad()
def build(data, blocks, audit, assets, root, dev, batch=8):
    if (
        batch < 1
        or root.is_symlink()
        or any(
            root.resolve().is_relative_to(x.resolve())
            for x in (audit, assets, data.root)
        )
    ):
        raise ValueError("invalid side cache destination or batch")
    sig = signature(data, blocks)
    marker = root / "identity.json"
    if root.exists() and (not marker.is_file() or read(marker) != sig):
        raise ValueError("new directory or matching partial cache required")
    files = validate_inputs(data, audit, assets, blocks)
    root.mkdir(parents=True, exist_ok=True)
    dump(marker, sig)
    checks = {}
    for m, width in zip(MODES, WIDTHS, strict=True):
        fn = None
        for (name, k, part), indexes in blocks.items():
            if name != m:
                continue
            key = shard(m, k, part)
            path = root / key
            if not path.resolve().is_relative_to(root.resolve()) or path.is_symlink():
                raise ValueError("invalid shard path")
            side = path.with_suffix(".json")
            if path.exists() and side.exists() and read(side) == [sig, sha(path)]:
                checks[key] = read(side)[1]
                continue
            if fn is None:
                if m == "video":
                    fn = video_encoder(assets, dev)
                elif m == "text":
                    fn = caption_encoder(assets, dev)
                else:
                    fn = acoustic
            # Decode one bounded slice; retain only approved historical seconds/events.
            start = indexes[0]
            if shutil.disk_usage(root).free < 2**30:
                raise OSError("disk reserve reached")
            raw = encode(fn, m, files[k], start, indexes[-1] + 1, batch)
            subset = raw[[n - start for n in indexes]].half().contiguous()
            shape = (len(indexes), width) if m == "text" else (len(indexes), 4, width)
            if subset.shape != shape or not torch.isfinite(subset).all():
                raise ValueError("bad feature: " + key)
            save(path, subset)
            checks[key] = sha(path)
            dump(side, [sig, checks[key]])
            if len(checks) % 50 == 0:
                print("cache", m, len(checks), "/", len(blocks), flush=True)
        del fn
        gc.collect()
        if dev.type == "cuda":
            torch.cuda.empty_cache()
    for k in {b[1] for b in blocks}:
        d = files[k]
        stat = Path(d["file"]).stat()
        if (stat.st_size, stat.st_mtime_ns) != (d["bytes"], d["mtime_ns"]):
            raise ValueError("media metadata changed during extraction")
    dump(root / "index.json", {"signature": sig, "checks": checks, "cache": data.key})


class SideData:
    """Delegate all original inputs, supervision, and folds to the immutable H4 data."""

    def __init__(self, data, blocks, root, channels):
        self.data = data
        self.root = root
        self.channels = frozenset(channels)
        self.blocks = blocks
        meta = read(root / "index.json")
        if (
            meta["signature"] != signature(data, blocks)
            or meta["cache"] != data.key
            or set(meta["checks"]) != {shard(*key) for key in blocks}
        ):
            raise ValueError("different source, feature version or sample set")
        self.checks = meta["checks"]
        self.verified = set()
        self.block = lru_cache(maxsize=32)(self._block)
        self.key = data.key
        self.rows = data.rows
        self.events = data.events
        self.time = data.time
        self.schedule = data.schedule
        self.evaluation = data.evaluation

    def _block(self, m, k, part):
        key = shard(m, k, part)
        path = self.root / key
        if (
            not path.resolve().is_relative_to(self.root.resolve())
            or key not in self.checks
        ):
            raise ValueError("unlisted history")
        if key not in self.verified:
            if sha(path) != self.checks[key]:
                raise ValueError("corrupted history: " + key)
            self.verified.add(key)
        return load(path)

    def get(self, m, k, n):
        key = (m, k, n // BLOCK)
        idx = self.blocks[key].index(n)
        return self.block(*key)[idx]

    def extra(self, i, m):
        if m not in self.channels:
            return torch.empty(16, 0)
        k = self.rows[i]["video_id"]
        t = self.time(i)
        if m != "text":
            return torch.cat([self.get(m, k, s) for s in range(t - 4, t)]).float()
        z = torch.zeros(16, WIDTHS[2])
        for j, slot in completed(self, i):
            z[slot] += self.get(m, k, j)
        # Last channel stores counts per token. Normalize coincident events in the model.
        return z

    def batch(self, ids, device):
        x, y = self.data.batch(ids, device)
        extra = tuple(
            torch.stack([self.extra(i, m) for i in ids]).to(device) for m in MODES
        )
        return (*x, *extra), y
