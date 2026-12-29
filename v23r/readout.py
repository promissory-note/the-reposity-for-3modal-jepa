"""A tiny post-hoc JEPA output adapter. No labels, search statistics or clocks at inference."""

import torch
from torch import nn
from torch.nn import functional as F

from v20.world import unit
from v23t.evaluate import forecast


def history(x):
    if x[3].shape[1:] != (16, 3) or not x[3][:, :, :2].all():
        raise ValueError("complete 4s AV context required")
    last, mean, features = [], [], []
    for raw in x[:2]:
        z = unit(raw)
        a = z[:, -1:]
        b = unit(z.mean(1, keepdim=True))
        movement = z.diff(dim=1).square().mean(2)
        summary = torch.stack(
            [
                (a - b).square().mean((1, 2)),
                movement.mean(1),
                movement[:, -3:].mean(1),
                movement.amax(1),
            ],
            1,
        )
        last.append(a)
        mean.append(b)
        features.append(summary)
    return last, mean, torch.stack(features, 1)


class Gate(nn.Module):
    """Per-modality horizon gates. Both controls see exactly the same history cues."""

    def __init__(self, far):
        super().__init__()
        self.far = far
        self.heads = nn.ModuleList(
            nn.Sequential(nn.Linear(6, 12), nn.SiLU(), nn.Linear(12, 2))
            for _ in range(2)
        )
        for head in self.heads:
            nn.init.zeros_(head[-1].weight)
            nn.init.zeros_(head[-1].bias)
        t = torch.arange(1, 17) / 4
        if far:
            t = torch.cat([t, torch.tensor([6.0, 8.0, 10.0])])
        self.register_buffer("time", torch.stack([t / 10, 1 / (1 + t)], -1))

    def forward(self, features):
        b = len(features)
        time = self.time[None].expand(b, -1, -1)
        logits = torch.stack(
            [
                head(
                    torch.cat(
                        [features[:, None, m].expand(-1, len(self.time), -1), time], -1
                    )
                )
                for m, head in enumerate(self.heads)
            ],
            2,
        )
        a, beta = logits.sigmoid().unbind(-1)
        return a, 2 * beta


def mix(last, mean, pred, a, beta):
    result = []
    for m in range(2):
        base = mean[m] + a[:, :, m, None] * (last[m] - mean[m])
        result.append(base + beta[:, :, m, None] * (pred[m] - last[m]))
    return result


def controls(x, out, gates=None):
    p = forecast(out)
    last, mean, features = history(x)
    half = features.new_full((len(features), p[0].size(1), 2), 0.5)
    zero = torch.zeros_like(half)
    one = torch.ones_like(half)
    result = {
        "copy": last,
        "mean": mean,
        "original": p,
        "half_forecast": [(u + v) / 2 for u, v in zip(p, mean, strict=True)],
        "half_base_only": mix(last, mean, p, half, zero),
        "half_base_delta": mix(last, mean, p, half, one),
        "mean_delta": mix(last, mean, p, zero, one),
    }
    if gates is not None:
        history_gate, adaptive = gates
        ref, _ = history_gate(features)
        a, b = adaptive(features)
        result.update(
            history_gate=mix(last, mean, p, ref, zero),
            adaptive_no_delta=mix(last, mean, p, a, zero),
            adaptive=mix(last, mean, p, a, b),
        )
    return result


def calibrated(x, out, gate):
    """Apply only to AV output. Shared, private, textual and memory outputs stay intact."""
    if gate.far != ("far" in out):
        raise ValueError("horizon mismatch")
    last, mean, features = history(x)
    a, b = gate(features)
    pred = mix(last, mean, forecast(out), a, b)
    result = {
        **out,
        "pred": [*(v[:, :16] for v in pred), out["pred"][2]],
        "alpha": a,
        "beta": b,
    }
    if gate.far:
        result["far"] = {
            **out["far"],
            "pred": [*(v[:, 16:] for v in pred), out["far"]["pred"][2]],
        }
    return result


def coefficients(last, mean, pred, target):
    """Six inner products exactly reconstruct squared errors for any alpha, beta."""
    cols = []
    for l, m, p, y in zip(last, mean, pred, target, strict=True):
        u = m - y
        v = (l - m).expand_as(u)
        r = p - l
        cols.append(
            torch.stack(
                [
                    (i * j).mean(-1)
                    for i, j in ((u, u), (v, v), (r, r), (u, v), (u, r), (v, r))
                ],
                -1,
            )
        )
    return torch.stack(cols, 2)


def costs(c, a, b):
    uu, vv, rr, uv, ur, vr = c.unbind(-1)
    e = uu + a * a * vv + b * b * rr + 2 * (a * uv + b * ur + a * b * vr)
    return torch.cat([e[:, :16].unflatten(1, (4, 4)).mean(2), e[:, 16:]], 1)


def fit_gates(features, right, wrong, far, updates=120):
    """CPU full batch, deterministic initialization, identical AV targets for each head."""
    if not all(torch.isfinite(t).all() for t in (features, right, wrong)):
        raise ValueError("non-finite fit inputs")
    if (
        not len(features)
        or right.shape != wrong.shape
        or right.shape != (len(features), 19 if far else 16, 2, 6)
    ):
        raise ValueError("unmatched fit data")
    weights = right.new_tensor(
        [0.12, 0.16, 0.24, 0.28, 0.06, 0.06, 0.08] if far else [0.15, 0.2, 0.3, 0.35]
    )
    trained = []
    for use_delta in (False, True):
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(2307)
            model = Gate(far)
        opt = torch.optim.AdamW(model.parameters(), lr=0.02, weight_decay=0.001)
        for _ in range(updates):
            opt.zero_grad(set_to_none=True)
            a, b = model(features)
            if not use_delta:
                b = torch.zeros_like(b)
            good = costs(right, a, b)
            bad = costs(wrong, a, b)
            # A softer ranking term penalizes losing the correct same-video future.
            objective = good + 0.025 * F.softplus((good - bad) / 0.05)
            loss = (weights * objective.mean((0, 2))).sum()
            if not torch.isfinite(loss):
                raise FloatingPointError("invalid readout loss")
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
            opt.step()
        trained.append(model.eval().requires_grad_(False))
    return tuple(trained)
