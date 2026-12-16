"""Participant cross-fitted causal baselines in the fixed descriptor space.

All coefficients are shared across horizons. No validation objective enters fitting.
History and label summaries are independently masked, so missing text is not a zero label.
"""

from dataclasses import dataclass

import torch
from torch import Tensor

from .observations import descriptors

EXPERTS = ("mean", "slot", "past_mean", "window", "recent", "last")


@dataclass
class Samples:
    past: Tensor
    observed: Tensor
    target: Tensor
    valid: Tensor
    participants: list[str]
    split: str

    def subset(self, mask):
        return Samples(
            self.past[mask],
            self.observed[mask],
            self.target[mask],
            self.valid[mask],
            [p for p, b in zip(self.participants, mask.tolist(), strict=True) if b],
            self.split,
        )


def summaries(s):
    if s.split != "train" or not s.valid.any():
        raise ValueError("need observed training labels")
    mean = s.target[s.valid].double().mean(0).float()
    n = s.valid.sum(0)[:, None]
    slot = (s.target.masked_fill(~s.valid[..., None], 0).sum(0) + 8 * mean) / (n + 8)
    past = s.past[s.observed].mean(0) if s.observed.any() else mean
    return {"mean": mean, "slot": slot, "past_mean": past}


def experts(pack, past, mask):
    mean = pack["mean"].to(past)
    steps = torch.arange(past.shape[1], device=past.device)
    last = (steps * mask).amax(1)

    def pool(w):
        w = w * mask
        values = (past.masked_fill(~mask[..., None], 0) * w[..., None]).sum(1) / w.sum(
            1, keepdim=True
        ).clamp_min(1e-8)
        return torch.where(mask.any(1, keepdim=True), values, mean)

    results = [mean, pack["slot"].to(past), pack["past_mean"].to(past)]
    for w in (
        torch.ones_like(steps, dtype=past.dtype),
        2.0 ** ((steps - steps[-1]) / 3),
        (steps == last[:, None]).float(),
    ):
        results.append(pool(w)[:, None])
    return torch.stack([v.expand(len(past), 4, -1) for v in results], dim=-1)


def simplex(x):
    # Euclidean projection, Duchi et al. (2008).
    ordered = x.sort(descending=True).values
    offsets = (ordered.cumsum(0) - 1) / torch.arange(1, len(x) + 1, device=x.device)
    return (x - offsets[ordered > offsets][-1]).clamp_min(0)


def fit(s, penalty=0.01):
    """Fit a convex ensemble against predictions made without each training participant."""
    if s.split != "train" or penalty < 0:
        raise ValueError("training split and nonnegative penalty required")
    pack = summaries(s)
    d = len(EXPERTS)
    gram = torch.zeros(d, d, dtype=torch.float64)
    rhs = gram.new_zeros(d)
    groups = 0
    for person in sorted(set(s.participants)):
        idx = torch.tensor([p == person for p in s.participants])
        a, b = s.subset(~idx), s.subset(idx)
        if not a.valid.any() or not b.valid.any():
            continue
        v = experts(summaries(a), b.past, b.observed).double()
        # One vote per participant, then per window and per valid time slot.
        w = b.valid.double() / b.valid.sum(1, keepdim=True).clamp_min(1)
        w = w / (w.sum() * v.size(-2))
        x = (v - v[..., :1]).reshape(-1, d)
        y = (
            (b.target.double() - v[..., 0])
            .masked_fill(~b.valid[..., None], 0)
            .reshape(-1)
        )
        weighted = x * w[..., None].expand_as(b.target).reshape(-1, 1)
        gram += weighted.T @ x
        rhs += weighted.T @ y
        groups += 1
    w = gram.new_zeros(d)
    w[0] = 1.0
    if groups >= 2:
        ridge = penalty * gram.diag().mean()
        gram += ridge * torch.eye(d)
        rhs += ridge * w
        lipschitz = torch.linalg.eigvalsh(gram)[-1].clamp_min(1.0e-10)
        for _ in range(300):
            w = simplex(w - (gram @ w - rhs) / lipschitz)
    if not torch.isfinite(w).all():
        raise ValueError("invalid observation weights")
    return dict(**pack, weights=w.float(), groups=groups)


def combine(pack, past, mask):
    return experts(pack, past, mask) @ pack["weights"].to(past)


@torch.no_grad()
def calibrated(raw, context, pack):
    """Keep raw predictions available. Only present streams can supply history."""
    values, valid = descriptors(context, bins=16)
    out = dict(raw)
    for name, recipe in pack["modalities"].items():
        if name not in raw:
            continue
        beta = recipe["network_weight"]
        if not 0 <= beta <= 1:
            raise ValueError("invalid network weight")
        if name in values:
            anchor = combine(recipe, values[name], valid[name])
        else:
            z = raw[name].new_zeros(len(raw[name]), 16, raw[name].size(-1))
            anchor = combine(recipe, z, z.new_zeros(z.shape[:2], dtype=torch.bool))
        out[name] = torch.lerp(anchor.float(), raw[name].float(), beta)
    return out


def recipe(fitted, network_weight=0.25, historical=False):
    # Reassign the mass of the future marginal to the broader past marginal.
    weights = fitted["weights"].clone()
    if historical:
        weights[2] += weights[0]
        weights[0] = 0.0
    return {**fitted, "weights": weights, "network_weight": network_weight}


def save_prior(path, modalities, metadata):
    import json

    state = {
        m: {k: v.tolist() if torch.is_tensor(v) else v for k, v in pack.items()}
        for m, pack in modalities.items()
    }
    path.write_text(
        json.dumps(
            {"format": 1, "metadata": metadata, "modalities": state},
            indent=2,
            allow_nan=False,
        )
        + "\n"
    )


def load_prior(path):
    import json
    from pathlib import Path

    from .observations import FEATURES

    state = json.loads(Path(path).read_text())
    if state["format"] != 1:
        raise ValueError("unsupported prior")
    for m, params in state["modalities"].items():
        d = FEATURES[m]
        for key, shape in (
            ("weights", (len(EXPERTS),)),
            ("mean", (d,)),
            ("slot", (4, d)),
            ("past_mean", (d,)),
        ):
            v = torch.tensor(params[key], dtype=torch.float32)
            if v.shape != shape or not torch.isfinite(v).all():
                raise ValueError("bad prior parameters")
            params[key] = v
        w = params["weights"]
        if (
            (w < 0).any()
            or abs(w.sum().item() - 1) > 1e-5
            or not 0 <= params["network_weight"] <= 1
        ):
            raise ValueError("invalid convex mixture")
    return state


def residual_config(path, manifest, tokenizer, policy):
    """Embed train-only centers in a portable experiment config, never validation scores."""
    from ..training.checkpoint import file_sha256
    from .observations import FEATURES

    state = load_prior(path)
    meta = state["metadata"]
    if (
        meta.get("fit_split") != "train"
        or meta.get("manifest") != file_sha256(manifest)
        or meta.get("tokenizer") != file_sha256(tokenizer)
        or meta.get("policy") != policy
        or set(state["modalities"]) != set(FEATURES)
    ):
        raise ValueError(
            "residual heads require matching train-only AV and text statistics"
        )
    return {
        m: p["past_mean" if m == "text" else "mean"].tolist()
        for m, p in state["modalities"].items()
    }
