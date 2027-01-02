"""Pool visual displacements using synchronized acoustic novelty. No labels."""

import torch
from torch.nn.functional import normalize

from v20.world import unit
from v23d.audit import require
from v26 import bands as b

VISUAL = ("uniform", "visual_peak", "recent")
ARMS = (*VISUAL, "audio_peak", "soft_sync", "shifted", "shifted_soft", "opposite")
POOLS = {
    "silent": VISUAL,
    "aligned": (*VISUAL, "audio_peak", "soft_sync"),
    "smooth_mix": (*VISUAL, "soft_sync"),
    "misaligned": (*VISUAL, "shifted", "shifted_soft"),
}


def event_inputs(x):
    """Return per-window summaries. A constant cue reduces to uniform attention."""
    require(x[3].shape[1:] == (16, 3) and x[3][:, :, :2].all(), "complete AV required")
    v, a = (unit(z).diff(dim=1) for z in x[:2])

    def weights(z):
        power = z.square().mean(-1)
        # A bounded log ratio avoids hard argmax and preserves scale invariance
        # above the numerical floor.
        return (power + 1e-5).log().softmax(1)

    def pool(w):
        return normalize((w[:, :, None] * v).sum(1), dim=1)

    wa = weights(a)
    recent = torch.arange(15, device=v.device, dtype=v.dtype).div(2).softmax(0)
    slow = (wa + wa.roll(1, 1) + wa.roll(-1, 1)) / 3
    # Do not wrap the endpoints of the smoothing kernel.
    slow[:, 0] += (wa[:, 0] - wa[:, -1]) / 3
    slow[:, -1] += (wa[:, -1] - wa[:, 0]) / 3
    # Positive coincidence above the uniform reference, capped at half trust.
    align = (15 * ((slow - 1 / 15) * (weights(v) - 1 / 15)).sum(1, keepdim=True)).clamp(
        0, 1
    )
    return {
        "trust": 0.5 * align,
        "uniform": normalize(v.mean(1), dim=1),
        "recent": pool(recent[None].expand(len(v), -1)),
        "visual_peak": pool(weights(v)),
        "audio_peak": pool(wa),
        "shifted": pool(wa.roll(7, 1)),
        "shifted_soft": pool(slow.roll(7, 1)),
        "opposite": pool(wa.flip(1)),
        "soft_sync": pool(slow),
    }


def stack(oof, target):
    """Nonnegative fit-only regression per temporal mode, with unit L1 cap."""
    n = len(oof)
    bank = torch.stack(oof, dim=0).transpose(1, 2).transpose(0, 1).flatten(2)
    t = target.transpose(0, 1).flatten(1)
    scale = t.square().sum(1).clamp_min(1e-12)
    gram = (bank @ bank.mT) / scale[:, None, None]
    gram += 0.001 * torch.eye(n, dtype=gram.dtype)
    rhs = (bank @ t.unsqueeze(-1)).squeeze(-1) / scale[:, None]
    # Projected gradient descent onto the simplex with a zero-output slack option.
    rate = 1 / torch.linalg.eigvalsh(gram)[:, -1:]
    weights = torch.zeros_like(rhs)
    for _ in range(128):
        trial = weights + rate * (rhs - (gram @ weights.unsqueeze(-1)).squeeze(-1))
        ordered = trial.sort(dim=1, descending=True).values
        tau = (
            ((ordered.cumsum(1) - 1) / torch.arange(1, n + 1))
            .amax(1, keepdim=True)
            .clamp_min(0)
        )
        weights = (trial - tau).clamp_min(0)
    return weights


def fit(features, y, people):
    """Estimate combination weights on cross-fitted predictions, not search."""
    target = b.diff(b.decompose(y.double()))
    group = b.folds(people)
    params = {}
    oof = {}
    for name in ARMS:
        z = b.diff(features[name].double())
        gram = z @ z.T
        w = b.crossfit(gram, group)
        oof[name] = (w @ target.flatten(1)).reshape_as(target)
        gain = b.calibrate(w, target)
        params[name] = (z, b.inverse_reg(gram), gain)
    mixes = {
        name: stack([oof[k] for k in keys], target) for name, keys in POOLS.items()
    }
    return params, target, mixes


def predict(model, features, flat):
    """Predict each endpoint separately before comparing against a paired target."""
    params, target, mixes = model
    preds = {}
    raw = {}
    coeffs = {}
    for name, (z, inv, gain) in params.items():
        coeff = (features[name].double() @ z.T) @ inv
        coeffs[name] = coeff
        values = (coeff @ target.flatten(1)).reshape(len(coeff), 3, -1)
        raw[name] = values
        preds[name] = flat + b.compose(values * gain[None, :, None])
    for name, keys in POOLS.items():
        w = mixes[name]
        mix = sum(raw[k] * w[:, j, None] for j, k in enumerate(keys))
        preds[name] = flat + b.compose(mix)
        if name == "aligned":
            preds["event_reverse"] = flat + b.compose(mix).flip(1)
            shuffled = target.roll(1, 0).flatten(1)
            wrong = sum(
                (coeffs[k] @ shuffled).reshape_as(mix) * w[:, j, None]
                for j, k in enumerate(keys)
            )
            preds["event_shuffle"] = flat + b.compose(wrong)
    trust = features["trust"].double()[:, :, None]
    preds["guarded"] = preds["silent"] + trust * (preds["smooth_mix"] - preds["silent"])
    preds["half"] = 0.5 * (preds["silent"] + preds["smooth_mix"])
    return preds
