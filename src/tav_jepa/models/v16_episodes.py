"""Small, external bank of completed training episodes. No test-time writes."""

import torch
from torch.nn import functional as F

from .observations import descriptors


def features(c):
    # Acoustic shape (remove per-band bias) plus a coarse image layout.
    mel = c["audio"]["mel"].float()
    shape = F.adaptive_avg_pool2d((mel - mel.mean(-1, keepdim=True))[:, None], (24, 16))
    frames = c["video"]["frames"].float().mean(1)
    layout = F.adaptive_avg_pool2d(frames, 4)
    return torch.cat([F.normalize(t.flatten(1), dim=1) for t in (shape, layout)], 1)


@torch.no_grad()
def episode(net, context, future):
    if net.training:
        raise ValueError("use a frozen world")
    z = net.encode_targets(**future)
    fields, ok = descriptors(future)
    if not z.unified_mask.all() or not all(ok[m].all() for m in ("audio", "video")):
        raise ValueError("need complete future observations")
    return dict(
        key=features(context),
        latent=z.unified,
        audio=fields["audio"],
        video=fields["video"],
    )


def bank(episodes):
    return {k: torch.cat([r[k] for r in episodes]).detach() for k in episodes[0]}


@torch.no_grad()
def forecast(net, context, memory, gains):
    """Feed only context at inference. A zero gain is exactly the original forecast."""
    if net.training:
        raise ValueError("use a frozen world")
    past = features(context)
    z = net(context, compute_loss=False).predictions.unified
    obs = net.observations(z)
    base = dict(latent=z, audio=obs["audio"], video=obs["video"])
    result = {}
    for k, value in base.items():
        gain = gains[k]
        if not 0 <= gain <= 1:
            raise ValueError("invalid gain")
        # Compare spectra for acoustic events and layout for appearance.
        sl = (
            slice(384, None)
            if k == "video"
            else slice(0, 384)
            if k == "audio"
            else slice(None)
        )
        sim = past[:, sl] @ memory["key"][:, sl].T
        weights = (sim * (15 if k == "latent" else 25)).softmax(1)
        neighbor = (weights @ memory[k].flatten(1)).view_as(value)
        result[k] = torch.lerp(value, neighbor, gain)
    return result


@torch.no_grad()
def recall(net, context, pack):
    if pack["world_sha"] != net.checkpoint_hash:
        raise ValueError("wrong world for these episodes")
    policy = pack["policy"]
    pred = forecast(net, context, pack["memory"], policy["gains"])
    past, ok = descriptors(context)
    for k in policy["copy"]:
        if k not in ("audio", "video") or not ok[k][:, -1].all():
            raise ValueError("need a valid recent bin")
        pred[k] = past[k][:, -1:].expand_as(pred[k])
    return pred
