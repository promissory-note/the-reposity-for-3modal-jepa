"""Offline training on paired counterfactuals. Search labels only reach the meter."""

import random
from collections import Counter, defaultdict
from statistics import mean

import torch

from v20.world import unit
from v23s.frozen import design
from v23s.pairs import pair_indices
from v228m.train import safety

from .metrics import Meter, references, screen
from .reader import (
    CHANNELS,
    center,
    enumerate_reads,
    examples,
    intervene,
    pick,
    select,
    train_reader,
)


def schedule(data, seed, n):
    ids = sorted(i for i in data.valid if data.rows[i]["fold"] == "fit")
    videos = [data.rows[i]["video_id"] for i in ids]
    times = [data.time(i) for i in ids]
    pairs = []
    for i, j in pair_indices(videos, times).tolist():
        if not any(
            times[i] <= a < times[i] + 10 and b > times[j] - 64
            for a, b in data.events[videos[i]]
        ):
            pairs.append([ids[i], ids[j]])
    if len(pairs) < n:
        raise ValueError(f"only {len(pairs)} eligible fit pairs for {n}")
    random.Random(seed).shuffle(pairs)
    return pairs[:n]


def search(data):
    layout, info = design(data)
    if not len(layout):
        raise ValueError("no strict pairs")
    return [[data.search[k] for k in pair] for pair in layout.tolist()], info


def batch(data, pair, dev, fold):
    if len(pair) != 2 or any(
        i not in data.valid or data.rows[i]["fold"] != fold for i in pair
    ):
        raise ValueError("split violation")
    keys = [data.rows[i]["video_id"] for i in pair]
    if keys[0] != keys[1] or data.time(pair[1]) - data.time(pair[0]) < 74:
        raise ValueError("overlapping or different-video pair")
    x, y = data.batch(pair, dev)
    if len(x) != 5 or not y[3][:, :, :2].all():
        raise ValueError("unexpected H4 layout")
    return x, y, keys[0].split("_")[0]


def ceiling(stack, y, valid, m):
    """Exact 1..36 combination oracle on a pair. Fit diagnostics only."""
    p = stack[:, :, 12:16].double()
    t = unit(y[m][:, 12:16]).double()
    truth = center(t[0] - t[1])
    diff = center(p[0, :, None] - p[1, None])
    loss = (diff - truth).square().mean((-1, -2))
    legal = valid[0, :, None] & valid[1, None]
    energy = truth.square().mean().item()
    return {
        "energy": energy,
        "reverse_gap": (truth - truth.flip(0)).square().mean().item(),
        "reach": (diff[legal] - diff[0, 0]).square().mean((-1, -2)).max().item(),
        "oracle_reduction": (loss[0, 0] - loss[legal].min()).item(),
        "auto_error": loss[0, 0].item(),
    }


@torch.no_grad()
def collect(net, data, pairs, dev):
    rows = []
    stats = defaultdict(list)
    counts = Counter()
    for i, pair in enumerate(pairs):
        x, y, _ = batch(data, pair, dev, "fit")
        f = []
        orig = intervene(net, x, capture=f)
        for src in (1, 0, 2):
            a, v, stacks = enumerate_reads(net, x, orig, src)
            counts[CHANNELS[src] + "_movable"] += int((v.sum(1) > 1).sum())
            counts["backbone_batches"] += a.shape[1] - 1
            m = 1 if src == 0 else 0
            stats[CHANNELS[src] + "_to_" + CHANNELS[m]].append(
                ceiling(stacks[m], y, v, m)
            )
            rows.extend(examples(f[0], a, v, stacks, y, src))
        counts["backbone_batches"] += 1
        counts["text_bins"] += int(y[3][:, :, 2].sum())
        safety(dev)
        if (i + 1) % 32 == 0:
            print("fit pairs", i + 1, len(pairs), flush=True)
    result = {"counts": dict(counts), "pairs": len(pairs), "examples": len(rows)}
    for k, vals in stats.items():
        z = {key: mean(v[key] for v in vals) for key in vals[0]}
        z["oracle_skill_gain"] = z["oracle_reduction"] / max(z["energy"], 1e-12)
        result[k] = z
    z = result["audio_to_video"]
    # A simultaneous hindsight gain alone may have no single-window teacher.
    usable = sum(
        1 for r in rows if r[3].tolist() == [1, 0, 1] and r[-1].abs().max() > 1e-9
    )
    result["primary_labels"] = usable
    result["readable"] = bool(
        usable
        and counts["audio_movable"]
        and z["energy"] > 1e-10
        and z["reverse_gap"] > 1e-10
        and z["reach"] > 1e-16
        and z["oracle_skill_gain"] > 1e-9
    )
    return rows, result


def fit(rows, seed, steps, dev):
    policies, logs = {}, {}
    for name in ("query", "fixed", "self"):
        p, logs[name] = train_reader(rows, seed, steps, name)
        policies[name] = p.to(dev)
    return policies, logs


def decisions(models, f, a, v, src, m, h, rng):
    """Only inputs available at test time. All choices keep exact per-row quotas."""
    s = models["query"].scores
    ix = {
        "auto": torch.zeros(len(a), device=a.device, dtype=torch.long),
        "random_draw": torch.tensor(
            [rng.randrange(n) for n in v.sum(1).tolist()], device=a.device
        ),
        "recent": select((a * f[:, :, 19][:, None]).sum(-1), v),
        "movement": select((a * f[:, :, 4 * src + 1][:, None]).sum(-1), v),
        "spread": select((a * f[:, :, 4 * src + 2][:, None]).sum(-1), v),
        "query": select(s(f, a, src, m, h), v),
        "wrong_target": select(s(f, a, src, src, h), v),
        "wrong_h": select(s(f, a, src, m, 5 - h), v),
        "fixed": select(models["fixed"].scores(f, a, src, m, 1), v),
        "self": select(models["self"].scores(f, a, src, src, h), v),
    }
    return ix


@torch.no_grad()
def evaluate(net, models, data, dev, seed):
    pairs, info = search(data)
    meter = Meter()
    rng = random.Random(seed)
    counts = Counter()
    for pair in pairs:
        x, y, who = batch(data, pair, dev, "search")
        f = []
        base = intervene(net, x, capture=f)
        d = base["attention"]
        for name, pred in references(x, y).items():
            meter.measure(name, pred, y, who)
        for policy in ("full", "coarse"):
            meter.measure(policy, net(x, policy=policy)["pred"], y, who)
        meter.measure("no_memory", net(x, ablate="memory")["pred"], y, who)
        counts["backbone_batches"] += 4
        counts["auto_tokens"] += int(d["tokens"].sum())
        union = d["fine"].clone()
        for src, m, tag in ((1, 0, ""), (0, 1, "v_to_a_"), (2, 0, "t_to_v_")):
            a, v, stacks = enumerate_reads(net, x, base, src)
            counts["backbone_batches"] += a.size(1) - 1
            counts[tag + "movable"] += int((v.sum(1) > 1).sum())
            meter.uniform(tag + "random", stacks, v, y, who)
            ids = decisions(models, f[0], a, v, src, m, 4, rng)
            union[:, :, src] |= pick(a, ids["query"])
            for name, idx in ids.items():
                counts[tag + name + "_changed"] += int((idx != 0).sum())
                meter.measure(tag + name, [pick(z, idx) for z in stacks], y, who)
        counts["union_with_auto_tokens"] += int(4 * 3 * len(x[0]) + 3 * union.sum())
        safety(dev)
    scores = meter.finish()
    return {
        "design": info,
        "counts": dict(counts),
        "scores": scores,
        "screen": screen(
            scores,
            controls=(
                "auto",
                "random",
                "recent",
                "movement",
                "spread",
                "fixed",
                "self",
                "wrong_h",
                "wrong_target",
            ),
        ),
    }
