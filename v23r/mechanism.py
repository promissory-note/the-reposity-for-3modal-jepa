"""Synthetic positive and null controls for the estimator. No JEPA weights or video."""

import json

import torch

from v20.world import unit
from v23t.evaluate import mse

from .readout import coefficients, fit_gates, history, mix


def sample(seed, n, informative):
    gen = torch.Generator().manual_seed(seed)

    def noise(*shape):
        return torch.randn(n, *shape, generator=gen)

    # Both modalities contain latent history cues. The hypothetical forecaster
    # knows the cross-modal cue but has the wrong persistence anchor.
    x = (
        noise(16, 32),
        noise(16, 32),
        noise(16, 32),
        torch.ones(n, 16, 3, dtype=torch.bool),
    )
    last, mean, features = history(x)
    pred = []
    truth = []
    for m in (0, 1):
        cue = unit(x[1 - m][:, -1:]) * 0.25
        delta = cue if informative else noise(1, 32) * 0.25
        t = torch.linspace(0, 1, 16)[None, :, None]
        pred.append(last[m] + delta.expand(-1, 16, -1))
        y = (
            (0.85 - 0.65 * t) * last[m]
            + (0.15 + 0.65 * t) * mean[m]
            + cue
            + 0.12 * noise(16, 32)
        )
        truth.append(unit(y))
    return last, mean, pred, truth, features


def trial(seed, informative):
    last, mean, pred, truth, features = sample(seed, 128, informative)
    right = coefficients(last, mean, pred, truth)
    wrong = coefficients(last, mean, pred, [y.flip(0) for y in truth])
    ref, adaptive = fit_gates(features, right, wrong, False)
    last, mean, pred, truth, features = sample(seed + 100, 128, informative)
    a, b = adaptive(features)
    r, _ = ref(features)
    zero = torch.zeros_like(b)

    def loss(alpha, beta):
        return float(mse(mix(last, mean, pred, alpha, beta), truth).mean())

    return {
        "seed": seed,
        "history_gate": loss(r, zero),
        "adaptive_no_delta": loss(a, zero),
        "adaptive": loss(a, b),
        "mean_beta": float(b.mean()),
    }


def demo():
    torch.set_num_threads(1)
    result = {
        "kind": "synthetic readout sensitivity only, no evidence of JEPA performance"
    }
    for flag, label in ((True, "informative"), (False, "noise")):
        result[label] = [trial(seed, flag) for seed in (42, 43, 44)]
    return result


if __name__ == "__main__":
    print(json.dumps(demo(), indent=2, allow_nan=False))
