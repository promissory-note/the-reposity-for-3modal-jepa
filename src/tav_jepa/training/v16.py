"""V16 training-only statistics. No validation labels or future tokens enter the encoder."""

from collections import OrderedDict
import math
import random

import torch
from torch.nn import functional as F

from .v12_views import occlude


def schedule(context, step, steps, seed, strength):
    if strength == 0 or step % 4 == 0:
        return context
    ramp = min(1.0, (step + 1) / max(1, steps * 0.5))
    ratios = tuple(ramp * strength * v for v in (0.22, 0.42, 0.75))
    view = occlude(context, seed, ratios)
    return {**context, **view}


def spread(current, bank):
    """Online repulsion against past centered directions, plus a variance floor."""
    center = bank.mean(0, keepdim=True)
    a = current - center
    b = bank - center
    projection = F.normalize(a, dim=-1) @ F.normalize(b, dim=-1).T
    return projection.square().mean() + F.relu(
        0.25 - a.square().mean().clamp_min(1e-8).sqrt()
    )


class Bank:
    """ID-keyed, detached training FIFO. Replays cannot provide their own negatives."""

    def __init__(self, size):
        if size < 5:
            raise ValueError("need at least five queue slots")
        self.size, self.rows = size, OrderedDict()

    def loss(self, out, sample_id):
        p = out.predictions.unified.float()
        if p.shape[0] != 1:
            raise ValueError("V16 uses one window per microbatch")
        y, ok = out.targets.unified.float(), out.targets.unified_mask
        row = {}
        self.rows.pop(sample_id, None)
        geometry, contrast = [], p.sum() * 0.0
        for k, latent in out.context.latents.items():
            valid = latent.token_mask
            if not valid.any():
                continue
            x = latent.shared.float()[valid].mean(0, keepdim=True)
            prior = [e[k] for e in self.rows.values() if k in e]
            if len(prior) >= 4:
                geometry.append(spread(x, torch.cat(prior)))
            row[k] = x.detach()
        if ok.all():
            prior = [e["target"] for e in self.rows.values() if "target" in e]
            if len(prior) >= 4:
                bank = torch.cat(prior)
                # Same whitening map for every candidate. EMA vectors never receive gradients.
                center = bank.mean(0)
                scale = (bank.var(0, unbiased=False) + 0.1).rsqrt()

                def embed(x):
                    return F.normalize(((x - center) * scale).flatten(1), dim=-1)

                logits = embed(p) @ embed(torch.cat([y.detach(), bank])).T
                contrast = -F.log_softmax(logits / 0.15, dim=-1)[0, 0]
            row["target"] = y.detach()
        if all(torch.isfinite(x).all() for x in row.values()):
            self.rows[sample_id] = row
            if len(self.rows) > self.size:
                self.rows.popitem(last=False)
        return (torch.stack(geometry).mean() if geometry else p.sum() * 0.0), contrast


class Replay:
    """Keep only row indices and losses. At most one replay per four fresh windows."""

    def __init__(self, dataset, fraction, seed):
        self.data, self.fraction = dataset, fraction
        self.index = {r.sample_id: i for i, r in enumerate(dataset.records)}
        if len(self.index) != len(dataset):
            raise ValueError("duplicated sample id")
        self.cost, self.rng = {}, random.Random(seed)
        self.fresh = self.count = 0

    def record(self, key, value):
        if key not in self.index or not math.isfinite(value):
            raise ValueError("invalid training observation")
        self.cost[key] = 0.75 * self.cost.get(key, value) + 0.25 * value

    def draw(self):
        self.fresh += 1
        if (
            len(self.cost) < 16
            or self.count * 4 >= self.fresh
            or self.rng.random() >= self.fraction
        ):
            return None
        from ..data.dataset import collate

        hard = sorted(self.cost, key=self.cost.get, reverse=True)[
            : max(4, len(self.cost) // 4)
        ]
        key = self.rng.choice(hard if self.rng.random() < 0.6 else list(self.cost))
        self.count += 1
        return collate([self.data[self.index[key]]])


class ExtraLoss:
    """Mixin shared by device and CPU gradient accumulation."""

    def _compute_loss(self, prepared):
        loss, metrics, out = super()._compute_loss(prepared)
        if self.model.training:
            cfg = self.config["v16"]
            if not hasattr(self, "bank"):
                self.bank = Bank(cfg["queue"])
            g, r = self.bank.loss(out, prepared["sample_id"][0])
            loss = loss + cfg["geometry"] * g + cfg["retrieval"] * r
            if self.teacher and self.teacher["meta"].get("auxiliary_only"):
                teacher_row = self.teacher["labels"][prepared["sample_id"][0]]
                ok = teacher_row["onset_ok"].to(self.device)
                if ok.any():
                    with torch.autocast(
                        device_type=self.device.type,
                        dtype=self.amp_dtype,
                        enabled=self.use_amp,
                    ):
                        aux = self.model.semantic(out.predictions)[0].float()
                    target = teacher_row["onset"].to(self.device)
                    term = (1 - F.cosine_similarity(aux[ok], target[ok], dim=-1)).mean()
                    loss = loss + 0.08 * term
                    metrics["onset"] = float(term.detach())
            metrics.update(
                geometry=float(g.detach()),
                retrieval=float(r.detach()),
                total=float(loss.detach()),
            )
        return loss, metrics, out
