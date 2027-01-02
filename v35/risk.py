"""Per-participant quadratic skill gains from grouped fit-only moments."""

import torch

from v31 import spatial
from v34 import signs

RATE = 0.125
BUDGET = 0.25


def moments(folds, layers):
    """Return [person, nominal/flip, cross/power]. Flip only the held-out cue."""
    if folds.unique().numel() < 2:
        raise ValueError("need distinct fit folds")
    out = torch.zeros(len(folds), 2, 2, dtype=torch.double)
    for gram, rhs in layers:
        for group in folds.unique():
            test = folds == group
            g = gram[~test].sum(0)
            b = rhs[~test].sum(0)
            lam = spatial.PENALTY * g.diag()[:9].mean().clamp_min(1e-15)
            penalized = g + lam * torch.eye(17, dtype=g.dtype)
            beta = torch.linalg.solve(penalized, b)
            base = torch.zeros_like(beta)
            base[:9] = torch.linalg.solve(penalized[:9, :9], b[:9])
            residual = rhs[test] - gram[test] @ base
            for j, sign in enumerate((1, -1)):
                # Keep training fixed. Invert only the eight interaction columns.
                delta = beta - base
                delta[9:] *= sign
                out[test, j, 0] += (residual * delta).sum((1, 2))
                out[test, j, 1] += ((gram[test] @ delta) * delta).sum((1, 2))
    if not torch.isfinite(out).all() or out[:, :, 1].min() < -1e-12:
        raise ValueError("invalid fit moments")
    out[:, :, 1].clamp_min_(0)
    return out


def gain(curve, g):
    a, b = curve.unbind(-1)
    return g * (2 * a - g * b)


def bound(curve, allowance):
    """Largest g in [0,1] with 2ag - bg² >= -allowance. Stable at negative a."""
    if allowance < 0 or (curve[..., 1] < 0).any():
        raise ValueError("invalid limit")
    a, b = curve.unbind(-1)
    root = (a.square() + b * allowance).sqrt()
    # Only solve rows for which a unit step is infeasible. For those rows
    # a>=0 implies positive power, and a<0 implies root-a is positive.
    out = torch.ones_like(a)
    active = gain(curve, 1.0) < -allowance
    positive = active & (a >= 0)
    negative = active & (a < 0)
    out[positive] = (a[positive] + root[positive]) / b[positive]
    out[negative] = allowance / (root[negative] - a[negative])
    return out.clamp(0, 1)


def policy(rows, base):
    """Choose the largest beneficial correction within the observed stress limits."""
    if (
        rows.ndim != 3
        or rows.shape[1:] != (2, 2)
        or len(rows) < 2
        or not 0 <= base <= 1
    ):
        raise ValueError("invalid risk layout")
    if not torch.isfinite(rows).all() or (rows[:, :, 1] < 0).any():
        raise ValueError("invalid curves")
    observed, flip = rows.unbind(1)
    nominal = float(gain(observed, base).mean())
    allowance = BUDGET * max(nominal, 0.0)

    def limit(rate):
        scenarios = torch.stack((observed, observed.lerp(flip, rate)))
        mean = scenarios.mean(1)
        optimal = mean[:, 0] / mean[:, 1].clamp_min(1e-15)
        return max(
            0.0,
            min(base, float(optimal.min()), float(bound(scenarios, allowance).min())),
        )

    g = limit(RATE)
    adverse = observed.lerp(flip, RATE)
    return {
        "screened": base,
        "nominal": limit(0.0),
        "stress": g,
        "strong": limit(2 * RATE),
        "half": base * 0.5,
        "allowance": allowance,
        "fit_mean_before": nominal,
        "fit_mean_after": float(gain(observed, g).mean()),
        "worst_before": float(gain(observed, base).min()),
        "worst_after": float(gain(observed, g).min()),
        "worst_stress": float(gain(adverse, g).min()),
    }


def analyze(args, calibration):
    folds, layers = signs.aggregate(*args)
    v = signs.gains(folds, layers, signs.patterns(len(folds))).tolist()
    screen = {**signs.decision(v), "controls": sorted(v[1:])}
    rows = moments(folds, layers)
    if not torch.allclose(
        rows[:, 0].mean(0),
        rows.new_tensor([calibration["oof_cross"], calibration["oof_power"]]),
        atol=1e-12,
        rtol=1e-9,
    ):
        raise ValueError("fit moments disagree with V33 calibration")
    g = calibration["gate"] if screen["pass"] else 0.0
    # Keep the four normalized scalars together but discard participant identity.
    anonymous = sorted(rows.flatten(1).tolist())
    return screen, {"curves": anonymous, **policy(rows, g)}
