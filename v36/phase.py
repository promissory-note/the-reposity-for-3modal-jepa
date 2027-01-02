"""Predict bins 28..31 from bins 0..15 only. No persistent per-user state."""

import torch

from v20.world import unit
from v26 import bands
from v31 import ensemble

PERIODS = (3, 4, 5, 6, 7, 8)
ARMS = ("joint", "visual", "permute", "prefix", "last")


def center(z):
    return z - z.mean(-2, keepdim=True)


def repeat_index(end, start, *, wrong=False):
    """Last available cycle before exclusive end, at four requested phases."""
    p = torch.tensor(PERIODS)[:, None]
    t = torch.arange(start, start + 4) + (p // 2 if wrong else 0)
    return end - 1 - (end - 1 - t) % p


def cosine(x, y):
    a, b = x.flatten(-2), y.flatten(-2)
    denom = a.norm(dim=-1) * b.norm(dim=-1)
    return ((a * b).sum(-1) / denom.clamp_min(1e-10)).clamp(-1, 1)


def evidence(z):
    """Confirm a lag inferred from 0..11 by forecasting observed bins 12..15."""
    dif = z[:, :12].diff(dim=1)
    prefix = torch.stack(
        [cosine(dif[:, p:], dif[:, :-p]) for p in PERIODS], dim=1
    ).relu()
    forecast = center(z[:, repeat_index(12, 12)])
    observed = center(z[:, None, 12:16])
    confirm = cosine(forecast, observed).relu()
    return prefix, torch.minimum(prefix, confirm)


def weights(v, a):
    # Sound can change the relative vote but cannot invent a visual candidate.
    votes = (v * (1.0 + a)).pow(3)
    return v.amax(1, keepdim=True) * votes / votes.sum(1, keepdim=True).clamp_min(1e-12)


def features(x):
    v, a = [unit(t.detach().cpu()).double() for t in x[:2]]
    if (
        v.ndim != 3
        or a.ndim != 3
        or v.shape[:2] != a.shape[:2]
        or v.size(1) != 16
        or x[3].shape != (*v.shape[:2], 3)
        or not x[3][:, :, :2].all()
        or not torch.isfinite(v).all()
        or not torch.isfinite(a).all()
    ):
        raise ValueError("need complete finite audiovisual histories")
    v0, v1 = evidence(v)
    a0, a1 = evidence(a)
    gates = {
        "joint": weights(v1, a1),
        "visual": weights(v1, 0.0),
        "permute": weights(v1, a1.roll(3, 1)),
        "prefix": weights(v0, a0),
    }

    def cycles(wrong):
        idx = repeat_index(16, 28, wrong=wrong)
        prev = idx - torch.tensor(PERIODS)[:, None]
        return center(0.5 * (v[:, idx] + v[:, prev]))

    right = cycles(False)

    def mix(w, z):
        return torch.einsum("bp,bptd->btd", w, z)

    return {
        **{"period_" + k: mix(w, right) for k, w in gates.items()},
        "period_wrong": mix(gates["joint"], cycles(True)),
        "period_last": center(v[:, 12:]),
        "period_mass": gates["joint"],
    }


def policy(rows):
    if (
        rows.ndim != 2
        or rows.size(1) != 2
        or len(rows) < 2
        or not torch.isfinite(rows).all()
        or (rows[:, 1] < 0).any()
        or (rows[:, 0].abs() > rows[:, 1].sqrt() + 1e-10).any()
    ):
        raise ValueError("invalid participant moments")

    def ratio(m):
        return (m[..., 0] / m[..., 1].clamp_min(1e-12)).clamp(0, 1)

    total = rows.sum(0)
    # Explicit omission avoids cancellation if just one person has a rhythm.
    keep = ~torch.eye(len(rows), dtype=torch.bool)
    reduced = keep.double() @ rows
    nominal = float(ratio(total))
    return {"average": nominal, "gate": min(nominal, float(ratio(reduced).min()))}


def fit(feat, target, people):
    """A single amplitude per variant, calibrated on paired fit contrasts only."""
    if target.ndim != 3 or target.shape[:2] != (len(people), 3):
        raise ValueError("invalid paired target")
    labels = sorted(set(people))
    ids = torch.tensor([labels.index(k) for k in people])
    w = ensemble.weights(target, people)
    out = {}
    for k in ARMS:
        d = bands.diff(bands.decompose(feat["period_" + k]))
        if d.shape != target.shape:
            raise ValueError("invalid feature layout")
        row = torch.stack(((d * target).sum((1, 2)), d.square().sum((1, 2))), 1)
        m = row.new_zeros(len(labels), 2).index_add_(0, ids, row * w[:, None])
        anonymous = sorted(m.tolist())
        out[k] = {"moments": anonymous, **policy(m.new_tensor(anonymous))}
    return out


def predict(cal, x, level):
    out = {"phase_" + k: level + cal[k]["gate"] * x["period_" + k] for k in ARMS}
    d = x["period_joint"]
    return {
        **out,
        "phase_wrong": level + cal["joint"]["gate"] * x["period_wrong"],
        "phase_reverse": out["phase_joint"].flip(1),
        "phase_force": level + d,
        "phase_half": level + 0.5 * d,
        "phase_average": level + cal["joint"]["average"] * d,
    }
