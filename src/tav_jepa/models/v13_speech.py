"""Short-prefix readout. Keep formant structure that disappears in coarse descriptors."""

from math import sqrt

import torch
from torch.nn import functional as F


def acoustic(mel):
    """Per-utterance centering, two temporal scales and local spectral contrast."""
    if mel.ndim != 3 or mel.shape[1:] != (80, 40):
        raise ValueError("expected 800 ms log-mel")
    x = mel.float()
    v = x - x.mean(-1, keepdim=True)
    v = v / (v.square().mean((-2, -1), keepdim=True) + 1.0e-4).sqrt()
    contrast = v - F.avg_pool1d(
        F.pad(v.transpose(1, 2), (5, 5), mode="replicate"), 11, 1
    ).transpose(1, 2)

    def pool(a, f, t):
        return F.normalize(F.adaptive_avg_pool2d(a[:, None], (f, t)).flatten(1), dim=1)

    return F.normalize(
        torch.cat(
            [
                pool(v, 32, 16),
                pool(contrast, 32, 16),
                pool(v, 48, 8),
                pool(contrast, 48, 8),
            ],
            1,
        ),
        dim=1,
    )


def design(net, x, available, mel, mode):
    if available[:, :, 0].any() or not available[:, :, 1:].any(1).all():
        raise ValueError("need audio and video without transcript")
    if mode == "mel":
        return acoustic(mel)
    if mode == "raw":
        return F.normalize((mel - mel.mean(2, keepdim=True)).flatten(1), dim=1)
    z = ((x.float() - net.mu) / net.scale).clamp(-6, 6)
    seq = F.normalize(z[:, :, 1:], dim=-1) * available[:, :, 1:, None]
    if mode == "time":
        return F.normalize(seq.flatten(1), dim=1)
    a, v = [F.normalize(u.flatten(1), dim=1) for u in seq.unbind(2)]
    if mode == "audio":
        return a
    if mode == "video":
        return v
    if mode == "audio_mel":
        return torch.cat([sqrt(0.3) * a, sqrt(0.7) * acoustic(mel)], 1)
    if mode == "fusion":
        # Pair adjacent channels before concatenation. No data-dependent projection.
        if seq.shape[-1] % 2:
            raise ValueError("fusion requires an even feature width")
        compact = F.normalize(
            seq.unflatten(-1, (seq.shape[-1] // 2, 2)).mean(-1).flatten(1), dim=1
        )
        return torch.cat([sqrt(0.35) * compact, sqrt(0.65) * acoustic(mel)], 1)
    raise ValueError("bad mode")


def readout(net, bundle, x, available, mel):
    features = design(net, x, available, mel, bundle["mode"])
    w = bundle["weight"]
    if w.shape != (features.size(1), 6) or not torch.isfinite(w).all():
        raise ValueError("bad readout")
    return features @ w.to(features.device)
