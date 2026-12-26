"""Extra controls on search. They cannot affect V21 score or veto."""

import random
from collections import Counter, defaultdict
from statistics import mean

import torch
from torch.nn import functional as F

from v20.metrics import paired, rank
from v20.world import unit
from v21.model import av_error


def donors(videos, seed):
    # Rotate a grouped permutation by at least the largest group. If possible,
    # each history is used exactly once and never on its own video.
    rng = random.Random(seed)
    groups = defaultdict(list)
    for i, v in enumerate(videos):
        groups[v].append(i)
    if len(groups) < 2:
        raise ValueError("mismatch check requires captions on multiple videos")
    size = max(map(len, groups.values()))
    n = len(videos)
    if size * 2 > n:
        return [rng.choice([i for i, v in enumerate(videos) if v != k]) for k in videos]
    order = list(groups.values())
    rng.shuffle(order)
    for g in order:
        rng.shuffle(g)
    flat = [i for group in order for i in group]
    shift = rng.randint(size, n - size)
    out = [0] * n
    for j, i in enumerate(flat):
        out[i] = flat[(j + shift) % n]
    return out


def summary_by_source(keys, values):
    by = defaultdict(list)
    for key, value in zip(keys, values, strict=True):
        by[key.split("_")[0]].append(float(value))
    scores = {k: mean(v) for k, v in by.items()}
    return {
        "micro": mean(map(float, values)),
        "macro": mean(scores.values()),
        "by_source": scores,
    }


@torch.no_grad()
def mismatch(net, data, ids, dev):
    # Do not import donor mask, timing, audio, video, or any future label.
    pool = []
    for i in ids:
        past = data.sample(i, history_only=True)
        tokens = past[2][past[3][:, 2]]
        if len(tokens):
            pool.append((i, tokens))
    keys = [data.rows[i]["video_id"] for i, _ in pool]
    if len(set(keys)) < 2:
        return {"n": len(pool), "reason": "too few videos"}
    permutations = [donors(keys, s) for s in (73, 139, 211)]
    gains = []
    missing = []
    equal = 0
    repeated = []
    for start in range(0, len(pool), 4):
        group = pool[start : start + 4]
        x, y = data.batch([i for i, _ in group], dev)
        good = av_error(net(x), y)
        blank = av_error(net(x, drop=2), y)
        missing.extend((blank - good).mean(1).tolist())
        gaps = []
        for order in permutations:
            changed = x[2].clone()
            for j, (_, a) in enumerate(group):
                b = pool[order[start + j]][1]
                # Monotone resampling to preserve recipient's exact text slots.
                idx = torch.linspace(0, len(b) - 1, len(a)).round().long()
                changed[j, x[3][j, :, 2]] = b[idx].to(dev)
                equal += int(
                    F.cosine_similarity(a.mean(0), b[idx].mean(0), dim=0) > 0.99999
                )
            wrong = av_error(net((x[0], x[1], changed, x[3])), y)
            gaps.append((wrong - good).mean(1))
        repeated.append(torch.stack(gaps).cpu())
        gains.extend(torch.stack(gaps).mean(0).tolist())
    return {
        "n": len(pool),
        "distinct_donors": [len(set(p)) for p in permutations],
        "near_identical": equal,
        "comparisons": len(pool) * len(permutations),
        "wrong_minus_matched": summary_by_source(keys, gains),
        "blank_minus_matched": summary_by_source(keys, missing),
        "permutation_means": torch.cat(repeated, 1).mean(1).tolist(),
    }


@torch.no_grad()
def check(net, data, device, cap=512):
    net.eval()
    ids = data.evaluation("search", cap)
    keys = [data.rows[i]["video_id"] for i in ids]
    times = [data.time(i) for i in ids]
    rows = defaultdict(list)
    routes = Counter()
    for j in range(0, len(ids), 4):
        x, y = data.batch(ids[j : j + 4], device)
        out = net(x)
        if "router" in out:
            routes.update(out["router"].argmax(1).tolist())
        for m in (0, 1):
            for key, t in [
                ("p", out["pred"][m]),
                ("b", out["base"][m]),
                ("y", unit(y[m])),
            ]:
                rows[key, m].append(t.float().cpu())
    report = {"text_mismatch": mismatch(net, data, ids, device), "routes": dict(routes)}
    for m, name in enumerate(("video", "audio")):
        p, b, y = [torch.cat(rows[k, m]) for k in ("p", "b", "y")]
        d = p - b
        sweep = {}
        for alpha in (0.0, 0.25, 0.5, 0.75, 1.0, 1.25, 1.5):
            z = b + alpha * d
            pairs = paired(keys, times, z, y)
            sweep[str(alpha)] = {
                "pair": mean(pairs.values()),
                "mse": float((z - y).square().mean()),
            }
        by = paired(keys, times, p, y)
        ref = paired(keys, times, b.expand_as(y), y)
        report[name] = {
            "increment_rank": rank(d.mean(1)),
            "sweep": sweep,
            "pair_minus_copy": summary_by_source(
                list(by), [v - ref[k] for k, v in by.items()]
            ),
            "mse_by_second": (p - y)
            .square()
            .mean((0, 2))
            .reshape(4, -1)
            .mean(1)
            .tolist(),
        }
    return report
