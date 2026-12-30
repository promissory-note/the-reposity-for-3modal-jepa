"""Fit-only calibration and chronological consistency checks for the H4 cache."""

import itertools
import math
from collections import defaultdict
from pathlib import Path

import torch

from v20.cache import BLOCK, checked, frames, pcm, rgb, shard
from v20.common import digest, sha
from v20.world import unit
from v21.assets import physical

from .loss import center


def require(ok, why):
    if not ok:
        raise ValueError(why)


def sampled(data, pairs, limit=128):
    # Select deterministically within the *actual* fit schedule, round-robin by video.
    groups = defaultdict(dict)
    for pair in pairs:
        for i in pair:
            row = data.rows[i]
            require(
                row["fold"] == "fit" and i in data.valid, "calibration must stay on fit"
            )
            groups[row["video_id"]][i] = None
    iters = [iter(group) for group in groups.values()]
    ids = []
    while len(ids) < limit:
        new = [i for g in iters if (i := next(g, None)) is not None]
        if not new:
            break
        ids.extend(new)
    require(len(ids) > 0, "no calibration rows")
    return ids[:limit]


def check_layout(data, i, x, y):
    r = data.rows[i]
    key, t = r["video_id"], data.time(i)
    require(r["fold"] == "fit" and i in data.valid, "not fit")
    require(
        r["context"] == [t - 4, t] and r["future"] == [t, t + 4], "wrong time boundary"
    )
    _, left, end = data.archive.bounds(i, 60)
    require(
        end == t - 4 and 0 <= end - left <= 60 and int(x[-1].lengths[0]) == end - left,
        "bad memory cutoff",
    )
    events = data.events[key]
    for j in r["past_ids"]:
        a, b = events[j]
        require(t - 4 <= a < b <= t, "unfinished history text")
    if r.get("carry_id") is not None:
        a, b = events[r["carry_id"]]
        require(not r["past_ids"] and t - 60 <= a < b <= t, "invalid carry")
    for j in r["onset_ids"]:
        require(t <= events[j][0] < t + 4, "wrong target text onset")
    for s, start in ((x, t - 4), (y, t)):
        require(
            s[3].shape == (1, 16, 3) and s[3][:, :, :2].all(), "missing observations"
        )
        for m, name in enumerate(("video", "audio")):
            bins = torch.cat(
                [
                    data.block(shard(name, key, j // BLOCK))[j % BLOCK]
                    for j in range(start, start + 4)
                ]
            )
            require(
                torch.isfinite(bins).all() and torch.equal(s[m][0], bins),
                "AV bin order/content changed",
            )


def media_check(row, t, audio):
    """Optional raw PTS and physical audio cross-check, not a decoder of BEATs."""
    path = Path(row["file"])
    require(sha(path) == row["sha256"], "different original media")
    for kind in ("video", "audio"):
        times = [s for s, _ in frames(path, kind, t - 1, t + 1)]
        require(
            len(times) > 1 and all(b > a for a, b in itertools.pairwise(times)),
            "nonmonotonic PTS",
        )
    require(len(list(rgb(path, t - 1, t + 1))) == 2, "missing video boundary")
    feats = physical(pcm(path, t - 1, t + 1, row["hz"])).flatten(0, 1)
    require(
        torch.allclose(feats, audio[:, -32:], rtol=0.003, atol=0.002),
        "STFT differs from cache",
    )


@torch.no_grad()
def audit(data, pairs, inventory=None):
    ids = sampled(data, pairs)
    files = checked(inventory)[0] if inventory else {}
    seen = set()
    verified = set()
    energies = []
    for i in ids:
        x, y = data.batch([i], "cpu")
        check_layout(data, i, x, y)
        key = data.rows[i]["video_id"]
        seen.add(key)
        if inventory and key not in verified and len(verified) < 3:
            require(files[key]["fold"] == "fit", "raw split mismatch")
            media_check(
                files[key], data.time(i), torch.cat([x[1][0, -4:], y[1][0, :4]])
            )
            verified.add(key)
        energies.append(
            [center(unit(y[m])).double().square().mean().item() for m in (0, 1)]
        )
    scales = [math.fsum(v) / len(ids) for v in zip(*energies)]
    require(
        all(math.isfinite(v) and v > 1e-8 for v in scales),
        "no usable motion in calibration sample",
    )
    return {
        "windows": len(ids),
        "videos": len(seen),
        "ids": digest(ids),
        "energy_va": scales,
        "raw_pts_videos": len(verified),
        "raw_pts_status": "sampled" if verified else "not_checked",
    }
