"""Read out change from JEPA, with no extra trainable parameters."""

import math

import torch
import torch.nn.functional as F
from torch import nn

from .recovery import MODES, pooled


def fold(x, width):
    n = math.ceil(x.shape[-1] / width)
    chunks = F.pad(x, (0, n * width - x.shape[-1])).unflatten(-1, (n, width))
    return chunks[..., ::2, :].sum(-2) - chunks[..., 1::2, :].sum(-2)


def unit(x):
    return F.normalize(x.float(), dim=-1, eps=0.25)


class LatentBridge(nn.Module):
    def __init__(self, width, private):
        super().__init__()
        if width % 4:
            raise ValueError("width must divide into quarters")
        self.width = width
        for key, shape in (
            ("history", (3, width + private)),
            ("prediction", (4, width)),
        ):
            self.register_buffer(key + "_mean", torch.zeros(shape))
            self.register_buffer(key + "_std", torch.ones(shape))
        self.register_buffer("enabled", torch.tensor(False))
        self.register_buffer("ready", torch.tensor(False))

    @torch.no_grad()
    def calibrate(self, x, valid, pred, enabled):
        if len(x) < 2 or not valid.any() or len(x) != len(pred):
            raise ValueError("empty fit")
        self.history_mean.zero_()
        self.history_std.fill_(1)
        for j in range(3):
            vals = x[:, :, j][valid[:, :, j]].float()
            if len(vals) > 1:
                self.history_mean[j].copy_(vals.mean(0))
                self.history_std[j].copy_(vals.std(0, unbiased=False).clamp_min(1e-3))
        self.prediction_mean.copy_(pred.float().mean(0))
        self.prediction_std.copy_(pred.float().std(0, unbiased=False).clamp_min(1e-3))
        self.enabled.fill_(enabled)
        self.ready.fill_(True)

    def features(self, x, valid, pred, mode=None):
        if not self.ready:
            raise RuntimeError("fit calibration first")
        if (
            valid.shape != x.shape[:-1]
            or x.shape[1:3] != (8, 3)
            or pred.shape != (len(x), 4, self.width)
        ):
            raise ValueError("wrong temporal layout")
        p = ((pred.float() - self.prediction_mean) / self.prediction_std).clamp(-5, 5)
        if not self.enabled:
            return dict.fromkeys(
                MODES, unit(p) * 0 if mode == "no_prediction" else unit(p)
            )
        d = self.width // 4
        h = ((x.float() - self.history_mean) / self.history_std).clamp(-5, 5)
        h = h.masked_fill(~valid[..., None], 0)
        mu = h.sum(1) / valid.sum(1).clamp_min(1)[..., None]
        recent = h[:, 4:].sum(1) / valid[:, 4:].sum(1).clamp_min(1)[..., None]
        recent = torch.where(valid[:, 4:].any(1)[..., None], recent, mu)
        dt = torch.linspace(0.1, 0.7, 4, device=x.device)[None, :, None, None]
        track = mu[:, None] + dt * (recent - mu)[:, None]
        if mode == "no_history":
            track = track * 0
        if mode == "no_prediction":
            p = p * 0
        out = {}
        for i, m in enumerate(MODES):
            a = unit(fold(track[:, :, i], 2 * d))
            b, c = [unit(fold(track[:, :, j], d)) for j in range(3) if j != i]
            out[m] = torch.cat(
                (a, 0.5 * unit(b + c.roll(d // 2, -1)), 0.65 * unit(fold(p, d))), -1
            )
        return out

    def decode(self, heads, x, valid, pred, past, mode=None):
        feat = self.features(x, valid, pred, mode)
        if past is None:
            raise ValueError("missing past")
        out = {"text": heads["text"](pred)}
        for m, s in (("audio", slice(32, 48)), ("video", slice(48, 60))):
            out[m] = past[:, None, s].float() + heads[m](feat[m]).float()
        return out

    def event_input(self, x, valid, pred, private, mode=None):
        base = self.features(x, valid, pred, mode)["text"]
        if mode == "no_prediction":
            private = private * 0
        return torch.cat((base, 0.4 * unit(private)), dim=-1).mean(1)

    def events(self, head, context, pred, mode=None):
        x, valid = pooled(context.latents)
        return head.future(
            self.event_input(x, valid, pred.unified, pred.private["text"], mode)
        )


@torch.no_grad()
def ridge(head, x, y, reg=0.3):
    """Fit existing layers by the smaller primal or dual system."""
    x = x.flatten(0, -2).double()
    y = y.flatten(0, -2).double()
    if type(head) is not nn.Linear or reg <= 0 or len(x) != len(y) or len(x) < 2:
        raise ValueError("invalid calibration")
    mx, my = x.mean(0), y.mean(0)
    a, b = x - mx, y - my
    dual = len(x) < x.shape[1]
    g = a @ a.T if dual else a.T @ a
    g.diagonal().add_(reg)
    w = torch.linalg.solve(g, b if dual else a.T @ b)
    if dual:
        w = a.T @ w
    if not torch.isfinite(w).all():
        raise FloatingPointError("invalid fit")
    head.weight.copy_(w.T)
    head.bias.copy_(my - mx @ w)
