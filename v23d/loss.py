"""Center AV errors per window and per second. No additional forward or parameters."""

import math

import torch

from v20.world import unit
from v23.loss import TIME
from v23t.loss import Step

WEIGHT = 0.10
FLOOR = 0.02


def center(x):
    """[B,4*S,D] -> [B,S,4,D]. Keep the time order and each second separate."""
    if x.ndim != 3 or not x.size(1) or x.size(1) % 4:
        raise ValueError("four bins per second required")
    x = x.float().unflatten(1, (-1, 4))
    return x - x.mean(2, keepdim=True)


def temporal(pred, target, scales, weights):
    """Return two equally important losses, calibrated only on fit data."""
    if len(scales) != 2 or any(not math.isfinite(s) or s <= 0 for s in scales):
        raise ValueError("bad energy calibration")
    losses = []
    for m in range(2):
        p, y = pred[m], target[m].detach()
        if p.shape != y.shape or p.size(1) != 4 * len(weights):
            raise ValueError("misaligned forecast")
        error = center(p) - center(unit(y))
        per_second = error.square().mean((0, 2, 3))
        losses.append(
            per_second @ per_second.new_tensor(weights) / max(scales[m], FLOOR)
        )
    return torch.stack(losses)


class DynamicStep(Step):
    """Inherit all T0 probes, masks, supervision, scheduling and bookkeeping."""

    def __init__(self, steps, scales):
        super().__init__(steps)
        self.scales = tuple(scales)

    def weighted(self, net, x, y, step, probe_text=False):
        if net.experiment != "t0" or not net.training:
            raise ValueError("D1 requires T0 in training mode")
        captured = []

        def observe(module, args, out):
            # T0 also makes no-grad contribution probes. Never use those here.
            if module.training and torch.is_grad_enabled():
                captured.append(tuple(out["pred"][:2]))

        handle = net.register_forward_hook(observe)
        try:
            base, log = super().weighted(net, x, y, step, probe_text)
        finally:
            handle.remove()
        if len(captured) != 1 or not all(t.requires_grad for t in captured[0]):
            raise RuntimeError("need exactly one differentiable T0 forecast")
        if not y[3][:, :, :2].all():
            raise ValueError("incomplete AV target")
        av = temporal(captured[0], y, self.scales, TIME["ramp"])
        add = WEIGHT * av.mean()
        log.update(
            d0_loss=base.detach(),
            dyn_video=av[0].detach(),
            dyn_audio=av[1].detach(),
            r_motion=av.detach().mean(),
            w_motion=av.new_tensor(WEIGHT),
            c_motion=add.detach(),
        )
        return base + add, log
