"""Same timestamps, same valid bins, no semantic payload."""

import torch
from torch.nn import functional as F

from .metrics import masked_latent_error


def clock_context(context):
    # Deliberately omit all text and action metadata, even label availability.
    # Retain decoded frame PTS and AV padding. Keep invalid samples masked to zero.
    out = {}
    if context.get("video") is not None:
        v = context["video"]
        frames = torch.full_like(v["frames"], 0.5)
        if v.get("attention_mask") is not None:
            frames.masked_fill_(~v["attention_mask"][:, :, None, None, None], 0.0)
        out["video"] = {**v, "frames": frames}
    if context.get("audio") is not None:
        a = context["audio"]
        mel = torch.full_like(a["mel"], -8.0)
        if a.get("attention_mask") is not None:
            mel.masked_fill_(~a["attention_mask"][:, None, :], 0.0)
        out["audio"] = {**a, "mel": mel}
    return out


@torch.no_grad()
def clock_control(model, context, pred, target, valid):
    if model.training:
        raise ValueError("clock control requires eval()")
    neutral = clock_context(context)
    if not neutral:
        return [None] * len(pred)
    output = model(neutral, compute_loss=False)
    reference = output.predictions.unified
    rows = []
    for i in range(len(pred)):
        if not output.context.joint_mask[i].any() or not valid[i].any():
            rows.append(None)
            continue
        u = masked_latent_error(pred[i], target[i], valid[i])[0]
        uc = masked_latent_error(reference[i], target[i], valid[i])[0]
        cosine = F.cosine_similarity(reference[i].float(), pred[i].float(), dim=-1)
        rows.append(
            {
                "clock_U": uc,
                "clock_minus_full_U": uc - u,
                "clock_cosine": float(cosine[valid[i]].mean()),
            }
        )
    return rows


def content_evidence(report):
    """Conservative screening heuristic only. A positive difference alone can be tiny."""
    gap = report["clock_minus_full_U"]["participant"]["means"]
    sim = report["clock_cosine"]["participant"]["means"]
    expected = set(report["U"]["participant"]["means"])
    if not expected or set(gap) != expected or set(sim) != expected:
        raise ValueError("incomplete clock control coverage")
    if report["clock_cosine"]["participant"]["n"] != report["U"]["participant"]["n"]:
        raise ValueError("clock and full model need identical validation coverage")
    useful = sum(gap[k] > 0 and sim[k] < 0.99 for k in expected)
    wins = [
        m
        for m in ("text", "audio", "video")
        if report["mse_" + m]["participant"]["macro"]
        < report["constant_" + m]["participant"]["macro"]
    ]
    return {
        "content_votes": useful,
        "participants": len(expected),
        "beats_constant": wins,
        "passes_clock": 2 * useful > len(expected),
    }
