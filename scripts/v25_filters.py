"""Fit tiny time-axis regressions from streaming statistics. No search-time fitting."""

from collections import Counter

import torch

from v20.common import digest
from v20.world import unit
from v23d.audit import require
from v24.metrics import Meter, references
from v24.reader import center
from v24.study import batch
from v228m.train import safety

# Each basis vector is in the original modality coordinates. One coefficient
# per time slot shared across all feature channels, never a D x D map.
SCALE = ("mean",)
SHORT = SCALE + ("tail", "last")
LONG = SHORT + ("archive",)
ORDER = LONG + ("trend", "velocity", "curve")
JEPA = ORDER + ("delta", "drift")
SELF = JEPA + ("self_gate",)
CROSS = SELF + ("cross_gate",)
ALL = CROSS + ("text_gate",)
ARMS = {
    "scale": SCALE,
    "short": SHORT,
    "long": LONG,
    "order": ORDER,
    "jepa": JEPA,
    "self": SELF,
    "cross": CROSS,
    "all": ALL,
}
FOLDS = 4
RIDGE = 0.001


def features(x, pred, m):
    require(x[3][:, :, :2].all(), "complete history required")
    z = unit(x[m])
    avg = unit(z.sum(1))
    last = z[:, -1]
    tail = unit(z[:, -4:].sum(1))
    live = x[4].live[:, :, m]
    old = unit((unit(x[4][m]) * live[..., None]).sum(1))
    old = torch.where(live.any(1, keepdim=True), old, avg)
    velocity = last - z[:, -2]
    trend = tail - unit(z[:, :4].sum(1))
    delta = pred[m].float().mean(1) - last

    def strength(i):
        e = unit(x[i]).diff(dim=1).square().mean(-1)
        return ((e[:, -3:].mean(1) - e.mean(1)) / (e.mean(1) + 0.01)).tanh()

    def gate(g):
        return torch.stack((last - avg, trend, velocity, delta), 1) * g[:, None, None]

    return {
        "mean": avg[:, None],
        "tail": (tail - avg)[:, None],
        "last": (last - tail)[:, None],
        "archive": (old - avg)[:, None],
        "trend": trend[:, None],
        "velocity": velocity[:, None],
        "curve": (velocity - z[:, -2] + z[:, -3])[:, None],
        "delta": delta[:, None],
        "drift": (pred[m][:, -4:].mean(1) - pred[m][:, :4].mean(1))[:, None],
        "self_gate": gate(strength(m)),
        "cross_gate": gate(strength(1 - m)),
        "text_gate": gate(x[3][:, :, 2].any(1).float()),
    }


def matrix(f, keys):
    return torch.cat([f[k] for k in keys], dim=1).double()


def moments(basis, target):
    """Per-window levels and paired within-second contrasts, normalized by D."""
    require(basis.size(0) == 2 and target.shape[:2] == (2, 16), "pair required")
    z = torch.cat([basis, unit(target).double()], dim=1)
    delta = z[0] - z[1]
    return torch.stack([(z @ z.mT).mean(0), delta @ delta.mT]) / z.size(-1)


def solve(grams, size):
    # Every prefix of ALL is a nested design. Target columns always come last.
    xx = grams[:, :size, :size]
    xy = grams[:, :size, -16:]
    eye = torch.eye(size, dtype=xx.dtype, device=xx.device)
    weights = torch.linalg.solve(xx + RIDGE * eye, xy)
    level = weights[0].reshape(size, 4, 4).mean(-1, keepdim=True)
    motion = center(weights[1].reshape(size, 4, 4).transpose(1, 2)).transpose(1, 2)
    return level.expand(-1, -1, 4).flatten(1), motion.flatten(1)


def calibrate(folds, counts, size):
    """Estimate per-second shrinkage only from held-out fit videos."""
    require(len(counts) == FOLDS and min(counts) > 0, "empty fit fold")
    total = folds.sum(0)
    n = sum(counts)
    cross = power = 0
    for gram, count in zip(folds, counts, strict=True):
        _, w = solve((total - gram) / (n - count), size)
        xx = gram[1, :size, :size]
        xy = gram[1, :size, -16:]
        cross = cross + (w * xy).sum(0).reshape(4, 4).sum(1)
        power = power + (w * (xx @ w)).sum(0).reshape(4, 4).sum(1)
    gain = (cross / power.clamp_min(1e-12)).clamp(0, 1)
    level, motion = solve(total / n, size)
    return level, motion, gain


def fit(net, data, pairs, dev):
    counts = [0] * FOLDS
    sums = [None, None]
    widths = []
    videos = sorted({data.rows[i]["video_id"] for i, _ in pairs}, key=digest)
    folds = {k: i % FOLDS for i, k in enumerate(videos)}
    for step, pair in enumerate(pairs):
        x, y, _ = batch(data, pair, dev, "fit")
        pred = net(x)["pred"]
        fold = folds[data.rows[pair[0]]["video_id"]]
        counts[fold] += 1
        for m in range(2):
            f = features(x, pred, m)
            gram = moments(matrix(f, ALL), y[m])
            if sums[m] is None:
                widths.append(
                    {k: sum(f[j].size(1) for j in keys) for k, keys in ARMS.items()}
                )
                sums[m] = gram.new_zeros(FOLDS, *gram.shape)
            sums[m][fold].add_(gram)
        if step % 32 == 0:
            safety(dev)
    require(min(counts) > 0, "need at least four fit videos")
    models = []
    for g, sizes in zip(sums, widths, strict=True):
        if not torch.isfinite(g).all():
            raise FloatingPointError("nonfinite fit moments")
        models.append({k: calibrate(g, counts, s) for k, s in sizes.items()})
    return models, counts


def apply(f, model):
    a = matrix(f, ALL)
    result = {}
    for name, (level, motion, gain) in model.items():
        z = a[:, : level.size(0)]
        b = level.T @ z
        d = motion.T @ z
        shift = d * gain.repeat_interleave(4)[None, :, None]
        result[name] = (b + shift).float()
        if name == "all":
            result["level_only"] = b.float()
            result["unshrunk"] = (b + d).float()
            result["reverse"] = (
                b + shift.unflatten(1, (4, 4)).flip(2).flatten(1, 2)
            ).float()
    return result


def predict(x, pred, models):
    rows = [apply(features(x, pred, m), models[m]) for m in range(2)]
    return {k: [rows[0][k], rows[1][k], pred[2]] for k in rows[0]}


def checks(scores):
    def item(k, arm, field):
        return scores[k + "/" + arm][field + "_macro"]

    def skill(arm):
        return item("video4", arm, "skill")

    c = scores["video4/all"]
    others = ["auto", "level_only", "reverse"]
    people = list(c["people"].values())
    return {
        "v4_better_than_mean_and_auto": all(
            item("video4", "all", "mse") < item("video4", k, "mse")
            for k in ("mean", "auto")
        ),
        "v4_positive_beats_controls": all(
            skill(k) is not None for k in ["all", *others]
        )
        and skill("all") > max(0, *(skill(k) for k in others)),
        "majority_positive": all(p["skill"] is not None for p in people)
        and sum(p["skill"] > 0 for p in people) > len(people) / 2,
        "preserve_other_mse": all(
            item(k, "all", "mse") <= item(k, "auto", "mse")
            for k in ("audio1", "audio4", "video1")
        ),
        "preserve_choice": all(
            item(k, "all", "choice") >= item(k, "auto", "choice")
            for k in ("video4", "audio4")
        ),
        "preserve_audio_skill": item("audio4", "all", "skill") is not None
        and item("audio4", "auto", "skill") is not None
        and item("audio4", "all", "skill") >= item("audio4", "auto", "skill"),
    }


@torch.no_grad()
def experiment(net, data, pairs, search_pairs, dev):
    require(not net.training, "eval mode required")
    fit_ids = {i for pair in pairs for i in pair}
    require(len(fit_ids) == 2 * len(pairs), "reused fit ID")
    fit_people = {data.rows[i]["video_id"].split("_")[0] for i in fit_ids}
    people = Counter(data.rows[i]["video_id"].split("_")[0] for i, _ in search_pairs)
    require(people and fit_people.isdisjoint(people), "participant leakage")
    models, counts = fit(net, data, pairs, dev)
    meter = Meter()
    for pair in search_pairs:
        x, y, who = batch(data, pair, dev, "search")
        pred = net(x)["pred"]
        results = predict(x, pred, models)
        refs = references(x, y)
        results.update(mean=refs["mean"], copy=refs["copy"], auto=pred)
        for k, p in results.items():
            meter.measure(k, p, y, who)
        safety(dev)
    scores = meter.finish()
    return {
        "scores": scores,
        "gain": [{k: g.tolist() for k, (_, _, g) in row.items()} for row in models],
        "fit_counts": counts,
        "search_counts": dict(people),
        "backbone_batches": len(pairs) + len(search_pairs),
        "checks": checks(scores),
    }
