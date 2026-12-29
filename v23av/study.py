"""Grouped out-of-fold stacking on frozen, past-only features."""

from itertools import combinations

import numpy as np
import torch
from scipy.optimize import minimize
from torch.nn import functional as F

from v23s.dynamics import temporal
from v23s.pairs import assignment

INPUTS = ("raw_audio", "raw_video", "state_audio", "state_video", "forecast")
SLICES = {"audio": slice(0, 64), "video": slice(64, 112), "phrase": slice(112, 118)}
STAGES = {"raw": 2, "context": 4, "full": 5}


def kernel(train, test, targets):
    """A fixed kernel ridge probe, using training-only centering and a bias."""
    a, b = train.double().flatten(1), test.double().flatten(1)
    mx, my = a.mean(0), targets.mean(0)
    u = F.normalize(a - mx, dim=1)
    k = u @ u.T
    k.diagonal().add_(0.5)
    return my + (F.normalize(b - mx, dim=1) @ u.T) @ torch.linalg.solve(k, targets - my)


def candidates(x, y, fit, test):
    if not len(fit) or not len(test) or torch.isin(fit, test).any():
        raise ValueError("disjoint nonempty folds required")
    t = y[fit].double()
    bank = {"prior": t.mean(0).expand(len(test), -1)}
    for name in INPUTS:
        bank[name] = kernel(x[name][fit], x[name][test], t)
    h = x["history"][test].double()
    for name, z in (("copy", h[:, -1]), ("mean", h.mean(1))):

        def tile(a):
            return a.repeat(1, 4)

        bank[name] = torch.cat(
            (tile(z[:, :16]), tile(z[:, 16:]), bank["prior"][:, -6:]), 1
        )
    return bank


def center(z):
    """Subtract the mean within one actor and one performance type (six scripts)."""
    g = z.unflatten(0, (-1, 6))
    return (g - g.mean(1, keepdim=True)).flatten(0, 1)


def blend(error, contrast):
    """Convex calibration. The added term is proportional to all pairwise errors."""
    if error.ndim != 3 or not torch.isfinite(error).all():
        raise ValueError("expected a finite [clip,feature,model] tensor")
    flat = error.flatten(0, 1)
    gram = flat.T @ flat
    if contrast:
        diff = center(error).flatten(0, 1)
        gram += diff.T @ diff
    n = len(gram)
    gram = gram / gram.trace().clamp_min(1e-12) + torch.eye(n, dtype=gram.dtype) * 1e-6
    q = gram.double().numpy()
    result = minimize(
        lambda w: float(w @ q @ w),
        np.full(n, 1 / n),
        jac=lambda w: 2 * q @ w,
        method="SLSQP",
        bounds=[(0.0, 1.0)] * n,
        constraints=[
            {
                "type": "eq",
                "fun": lambda w: w.sum() - 1,
                "jac": lambda w: np.ones_like(w),
            }
        ],
        options={"ftol": 1e-12, "maxiter": 300},
    )
    if not result.success or not np.isfinite(result.x).all():
        raise ValueError("weight solver failed")
    weights = torch.from_numpy(result.x).clamp_min(0)
    return weights / weights.sum()


def fold(x, y, people, held):
    """Nested three-way fit. Test speaker supplies neither scores nor weights."""
    groups = sorted(set(people.tolist()) - {held})
    if len(groups) < 3 or held not in people:
        raise ValueError("need at least four speakers")
    outer = torch.where(people != held)[0]
    test = torch.where(people == held)[0]
    inner = {}
    seen = torch.zeros(len(y), dtype=torch.long)
    for f in range(3):
        valid = outer[torch.isin(people[outer], torch.tensor(groups[f::3]))]
        fit = outer[~torch.isin(outer, valid)]
        seen[valid] += 1
        for key, val in candidates(x, y, fit, valid).items():
            inner.setdefault(key, torch.zeros_like(y, dtype=torch.float64))[valid] = val
    if not torch.equal(seen, (people != held).long()):
        raise ValueError("overlapping or incomplete inner folds")
    bank = candidates(x, y, outer, test)
    records, weights = {}, {}
    for channel, sl in SLICES.items():
        valid_y = y[outer, sl].double()
        direct = (
            ["prior", *INPUTS]
            if channel == "phrase"
            else ["prior", "copy", "mean", *INPUTS]
        )
        out = {k: bank[k][:, sl] for k in direct}
        if channel != "phrase":
            # A common change template can lower change MSE without predicting
            # any sample-specific variation. It is never a fitted mixture input.
            out["copy_trend"] = out["copy"] + temporal(out["prior"])[1]
        weights[channel] = {}
        for stage, limit in STAGES.items():
            keys = [k for k in direct if k not in INPUTS[limit:]]
            error = torch.stack([inner[k][outer, sl] - valid_y for k in keys], 2)
            z = torch.stack([bank[k][:, sl] for k in keys], 2)
            for contrast in (False, True):
                name = stage + ("_pair" if contrast else "")
                w = blend(error, contrast)
                weights[channel][name] = dict(zip(keys, w.tolist(), strict=True))
                out[name] = z @ w
                if stage == "full" and contrast:
                    # Negative control, permute learned features at inference only.
                    ix = [keys.index(k) for k in INPUTS[2:]]
                    shifted = z.clone()
                    shifted[:, :, ix] = (
                        z[:, :, ix].unflatten(0, (-1, 6)).roll(1, 1).flatten(0, 1)
                    )
                    out["misaligned"] = shifted @ w
            if channel != "phrase":
                # Orthogonal decomposition: optimize each part on held-out inner
                # predictions. No test-time centering statistics from other clips.
                constant, change = temporal(error)
                wa, wb = blend(constant, False), blend(change, False)
                for suffix, coeff in (("_level", wa), ("_change", wb)):
                    weights[channel][stage + suffix] = dict(
                        zip(keys, coeff.tolist(), strict=True)
                    )
                a, b = temporal(z)
                out[stage + "_split"] = a @ wa + b @ wb
                # Subtract shared within-take variation in the calibration
                # loss only. Inference uses one clip and a training-fold bias.
                wp = blend(center(change), False)
                bias = change.mean(0) @ wp
                weights[channel][stage + "_paired_change"] = dict(
                    zip(keys, wp.tolist(), strict=True)
                )
                out[stage + "_paired_split"] = a @ wa + b @ wp - bias
        records[channel] = out
    return test, records, weights


def stats(pred, y):
    """Each 12 consecutive rows comprise two sets of six utterances by one actor."""
    if not torch.isfinite(pred).all() or len(pred) % 12 or pred.shape != y.shape:
        raise ValueError("invalid prediction block")

    def per_person(x):
        return x.double().reshape(len(y) // 12, -1).mean(1)

    def describe(x):
        score = per_person(x)
        return {"mean": score.mean().item(), "speakers": score.tolist()}

    err = pred - y
    if pred.size(1) == 6:
        # Fractional credit for tied maxima, including a uniform predictor.
        tied = pred >= pred.max(1, keepdim=True).values - 1e-10
        hit = (tied * y).sum(1) / tied.sum(1)
        return {
            "accuracy": describe(hit),
            "squared_class_error": describe(err.square().sum(1)),
        }
    pairs = torch.tensor(
        [
            (j + a, j + b)
            for j in range(0, len(y), 6)
            for a, b in combinations(range(6), 2)
        ]
    )
    hit, _ = assignment(pred, y, pairs, eps=1e-10)
    level, change = temporal(err)
    p = temporal(pred)[1]
    t = temporal(y)[1]
    motion, _ = assignment(p, t, pairs, eps=1e-10)
    i, j = pairs.T
    residue = p - t
    relative = (residue[i] - residue[j]).square().sum(1)
    energy = (t[i] - t[j]).square().sum(1)
    return {
        "mse": describe(err.square()),
        "level_mse": describe(level.square()),
        "change_mse": describe(change.square()),
        "change_matching": describe(motion),
        "change_pair_skill": 1 - relative.sum().item() / energy.sum().item()
        if energy.sum() > 1e-12
        else None,
        "within_mse": describe(center(err).square()),
        "matching": describe(hit),
    }


def evaluate(streams, people, labels):
    if (
        len(people) % 12
        or len(people) != len(labels)
        or not torch.equal(people, torch.unique(people).repeat_interleave(12))
        or not torch.equal(labels, torch.arange(6).repeat(len(people) // 6))
    ):
        raise ValueError("need the fixed balanced participant and phrase layout")
    target = streams["target"]
    y = torch.cat(
        (
            target[:, :, :16].flatten(1),
            target[:, :, 16:].flatten(1),
            F.one_hot(labels, 6),
        ),
        1,
    ).double()
    x = {k: streams[k] for k in (*INPUTS, "history")}
    outputs = {k: {} for k in SLICES}
    weights = []
    for person in torch.unique(people).tolist():
        ids, rows, fitted = fold(x, y, people, person)
        weights.append(fitted)
        for channel, values in rows.items():
            for key, z in values.items():
                dst = outputs[channel].setdefault(
                    key, torch.empty_like(y[:, SLICES[channel]])
                )
                dst[ids] = z
    scores = {
        c: {k: stats(z, y[:, SLICES[c]]) for k, z in values.items()}
        for c, values in outputs.items()
    }
    avg = {
        c: {
            stage: {
                k: sum(row[c][stage][k] for row in weights) / len(weights)
                for k in values
            }
            for stage, values in w.items()
        }
        for c, w in weights[0].items()
    }
    return {
        "scores": scores,
        "mean_weights": avg,
        "folds": len(weights),
        "pair_count": len(y) // 6 * 15,
        "held_group": "speaker",
        "inner_folds": 3,
    }
