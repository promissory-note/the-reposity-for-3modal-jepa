"""Evidence from one window only. Never take labels, participant IDs or batch stats."""

import torch

from v20.world import unit
from v23d.audit import require
from v27.events import event_inputs


def history(past):
    """AV novelty correlation over complete one-second transitions in the archive."""
    live = past.live[:, :, :2].all(-1)
    ok = live[:, 1:] & live[:, :-1]
    size = ok.sum(1, keepdim=True)

    def novelty(z):
        # Mask before arithmetic, since padding may contain arbitrary values.
        h = unit(torch.where(live[..., None], z, 0))
        power = h.diff(dim=1).square().mean(-1)
        log_power = (power + 1e-5).log() * ok
        avg = log_power.sum(1, keepdim=True) / size.clamp_min(1)
        return (log_power - avg) * ok

    v, a = novelty(past.video), novelty(past.audio)
    if not torch.isfinite(v).all() or not torch.isfinite(a).all():
        raise FloatingPointError("bad archive")
    # A circular negative control wraps only live transitions, not padding.
    idx = ok.cumsum(1) - 1
    rank = (idx + size // 2) % size.clamp_min(1)
    packed = (
        torch.where(ok, torch.arange(ok.size(1), device=ok.device), ok.size(1))
        .sort(1)
        .values
    )
    other = a.gather(1, packed.gather(1, rank).clamp_max(max(0, ok.size(1) - 1))) * ok
    denom = v.norm(dim=1, keepdim=True) * a.norm(dim=1, keepdim=True)
    valid = (size >= 8) & (denom > 1e-6)

    def evidence(sound):
        corr = (v * sound).sum(1, keepdim=True) / denom.clamp_min(1e-6)
        # Shrink away small positive correlations in short noisy archives.
        floor = size.clamp_min(8).float().rsqrt()
        return ((corr - floor) / (1 - floor)).clamp(0, 1) * valid

    return {
        "sync_evidence": evidence(a),
        "shift_evidence": evidence(other),
        "support": ((size - 7) / 24).clamp(0, 1) * valid,
        "transitions": size,
    }


def inputs(x):
    return {**event_inputs(x), **history(x[4])}


def predict(feat, pred):
    """A fixed rule, without optimizing any parameter on development videos."""
    guard = feat["trust"].double()[:, :, None]
    q = feat["support"].double()[:, :, None]
    prior = feat["sync_evidence"].double()[:, :, None]
    placebo = feat["shift_evidence"].double()[:, :, None]
    silent = pred["silent"]
    change = pred["smooth_mix"] - silent

    def combine(r):
        return (1 - q) * guard + q * (r * (0.25 + 1.5 * guard))

    g = combine(prior)
    # Limit changes to the local gate when older evidence is stale.
    capped = guard + q * (prior - 0.5) * guard * 0.5
    out = {
        "history_capped": silent + capped * change,
        "history_mix": silent + g * change,
        "history_shift": silent + combine(placebo) * change,
        "history_only": silent + ((1 - q) * guard + q * prior) * change,
        "history_fixed": silent + combine(torch.full_like(prior, 0.5)) * change,
    }
    out["history_reverse"] = out["history_mix"].flip(1)
    return out, g


def detail(feat, g):
    require(
        torch.isfinite(g).all() and (g >= 0).all() and (g <= 1).all(), "invalid trust"
    )
    return {
        "windows": len(g),
        "supported": int((feat["support"] > 0).sum()),
        "mean_transitions": feat["transitions"].double().mean().item(),
        "mean_sync": feat["sync_evidence"].mean().item(),
        "mean_placebo": feat["shift_evidence"].mean().item(),
        "mean_gate": g.mean().item(),
        "mean_local_gate": feat["trust"].mean().item(),
    }
