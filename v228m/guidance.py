"""Differentiable fit-only comparisons for pairs of windows from one video.

The legacy search score, ranks and interventions are never inputs to this loss.
Targets and copy anchors are fixed. Only the predictions receive gradients.
"""

import torch

from v20.world import average, unit

WEIGHTS = {"copy": 0.50, "delta": 0.30, "text": 0.20}
MAX_WEIGHT = 0.20
FLOOR = 0.02


def _mse(x, y):
    return (x - y).square().flatten(1).mean(1)


def _skill(error, reference):
    # Center at a tie. Stabilize both the score and its gradient in still scenes.
    return 0.5 + 0.5 * (reference - error) / (reference + error + FLOOR)


def _choice(pred, target, valid, partner):
    """Compare to the other window's target, not to a different video."""
    other = target[partner]
    eligible = valid & valid[partner] & (_mse(target, other) > 1e-6)
    return _skill(_mse(pred, target), _mse(pred, other)), eligible


def _mean(scores, mask):
    eligible = mask.sum()
    # Keep a missing component neutral, with zero gradient and no weight transfer.
    return 0.5 + ((scores - 0.5) * mask).sum() / eligible.clamp_min(1), eligible


def training_score(out, y):
    """One signed training signal, plus per-component coverage for the audit log."""
    mask = y[3]
    n = len(mask)
    if n == 0 or n % 2:
        raise ValueError("need consecutive pairs of fit windows")
    partner = torch.arange(n, device=mask.device) ^ 1
    copies, changes = [], []
    for i in (0, 1):
        # Do not take credit for beating a zero anchor during modality dropout.
        valid = out["present"][:, i] & mask[:, :, i].all(1)
        pred = out["pred"][i].float()
        base = out["base"][i].detach().float()
        target = unit(y[i].detach())
        # A zero output can beat copying in unrelated windows. Use the stronger
        # of both fixed comparators, and require content AND residual matching.
        reference = torch.minimum(
            _mse(base, target), target.square().flatten(1).mean(1)
        )
        copies.append((_skill(_mse(pred, target), reference), valid))
        content, ok = _choice(pred, target, valid, partner)
        change, moving = _choice(pred - base, target - base, valid, partner)
        changes.append((torch.minimum(content, change), ok & moving))

    terms = {}
    for name, component in (("copy", copies), ("delta", changes)):
        terms[name], terms[name + "_n"] = _mean(
            torch.stack([s for s, _ in component]),
            torch.stack([v for _, v in component]),
        )

    # Same pooling as the V21 evaluation. No negative if the caption is absent,
    # repeated or degenerate. Future timestamps are not given to the predictor.
    live = mask[:, :, 2]
    label = average(unit(y[2].detach()), live)
    valid = live.any(1) & (label.square().mean(1) > 1e-6)
    # Bound the normalization gradient when predictions cancel across time.
    text = out["pred"][2].float().mean(1)
    text = text / text.square().mean(1, keepdim=True).clamp_min(0.01).sqrt()
    terms["text"], terms["text_n"] = _mean(*_choice(text, unit(label), valid, partner))
    score = sum(w * terms[k] for k, w in WEIGHTS.items())
    return score, terms


def augment(loss, terms, out, y, weight):
    if not 0 <= weight <= MAX_WEIGHT:
        raise ValueError("invalid guide coefficient")
    with torch.set_grad_enabled(torch.is_grad_enabled() and weight > 0):
        score, parts = training_score(out, y)
    terms.update({f"guide_{key}": value.detach() for key, value in parts.items()})
    terms.update(
        original_loss=loss.detach(),
        fit_score=score.detach(),
        guide_weight=loss.new_tensor(weight),
    )
    if weight == 0:
        return loss
    return loss + weight * (0.5 - score)
