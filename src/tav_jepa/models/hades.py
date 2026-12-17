"""Optional V3 components. Only past latents enter the reader."""

import torch
from torch import nn
from torch.nn import functional as F

from .fusion import MODALITY_ORDER
from .transformer_utils import pool_tokens_to_bins


class HorizonReader(nn.Module):
    """One equal-size summary per available modality and forecast horizon.

    A separate temporal skip reads all valid memory slots. Neither branch touches
    private predictions. The original predictor remains an exact ablation at gain=0.
    """

    def __init__(self, d, cfg, memory):
        super().__init__()
        self.routing = cfg.get("routing", "off")
        if self.routing not in ("off", "equal", "fixed", "dynamic"):
            raise ValueError("unknown routing")
        self.floor = float(cfg.get("floor", 0.1))
        prior = torch.tensor(cfg.get("prior", [1.0, 1.0, 1.0]), dtype=torch.float32)
        if (
            not 0 <= self.floor <= 1
            or prior.shape != (3,)
            or not (torch.isfinite(prior) & (prior > 0)).all()
        ):
            raise ValueError("invalid modality gate")
        self.register_buffer("prior", prior)
        self.read_memory = memory and cfg.get("read_history", False)
        self.intervention = "normal"
        self.position = nn.Parameter(torch.randn(1, 16, d) * 0.02)
        self.query = nn.Parameter(torch.randn(1, 4, d) * 0.02)
        self.gain = nn.Parameter(torch.full((1, 1, d), 0.05))
        if self.routing == "dynamic":
            self.gate = nn.Sequential(
                nn.Linear(2 * d + 2, 32), nn.SiLU(), nn.Linear(32, 1)
            )

    def read(self, q, v, ok):
        score = (q.float() @ (v + self.position).float().transpose(1, 2)) / q.size(
            -1
        ) ** 0.5
        score = score.float().masked_fill(~ok[:, None], -1e9)
        weights = score.softmax(-1) * ok[:, None]
        return F.layer_norm((weights.to(v) @ v).float(), (v.size(-1),))

    def forward(self, pred, latents, memory, memory_gain):
        q = pred + self.query
        z = pred
        if self.routing != "off":
            vectors, stats, valid = [], [], []
            for name in MODALITY_ORDER:
                if name in latents:
                    a = latents[name]
                    v, ok = pool_tokens_to_bins(
                        a.shared, a.token_mask, a.token_positions, 16
                    )
                else:
                    v = pred.new_zeros(len(pred), 16, pred.size(-1))
                    ok = v.new_zeros(v.shape[:2], dtype=torch.bool)
                vectors.append(self.read(q, v, ok))
                recency = (ok * torch.arange(1, 17, device=ok.device)).amax(1) / 16.0
                stats.append(torch.stack([ok.float().mean(1), recency], -1))
                valid.append(ok.any(1))
            x = torch.stack(vectors, 2)
            mask = torch.stack(valid, 1)[:, None, :]
            logits = torch.zeros_like(x[..., 0])
            if self.routing != "equal":
                logits = logits + self.prior.log()
            if self.routing == "dynamic":
                features = torch.stack(stats, 1)[:, None].expand(-1, q.size(1), -1, -1)
                logits = (
                    logits
                    + self.gate(
                        torch.cat([q.unsqueeze(2).expand_as(x), x, features], -1)
                    )
                    .squeeze(-1)
                    .float()
                )
            uniform = mask.float() / mask.sum(-1, keepdim=True).clamp_min(1)
            weights = (1 - self.floor) * logits.masked_fill(~mask, -1e9).softmax(
                -1
            ) * mask + self.floor * uniform
            z = z + self.gain.tanh() * (weights[..., None] * x).sum(2)
        if self.read_memory and self.intervention != "zero":
            v, ok = memory(latents)
            if self.intervention == "reverse":
                v, ok = v.flip(1), ok.flip(1)
            z = z + memory_gain.tanh() * self.read(q, v, ok)
        return z


class WindowQueue(nn.Module):
    """Detached, checkpointed FIFO for small batches. One vector per observed window."""

    def __init__(self, d, size):
        super().__init__()
        if not 8 <= size <= 4096:
            raise ValueError("queue size outside 8..4096")
        self.register_buffer("history", torch.zeros(3, size, d))
        self.register_buffer("count", torch.zeros(3, dtype=torch.long))

    def forward(self, latents):
        from ..losses.regularization import variance_covariance_loss

        penalties = []
        for i, name in enumerate(MODALITY_ORDER):
            if name not in latents:
                continue
            a = latents[name]
            valid = a.token_mask
            x = (a.shared.float() * valid[..., None]).sum(1) / valid.sum(
                1, keepdim=True
            ).clamp_min(1)
            x = x[valid.any(1)]
            if not len(x):
                continue
            bank = self.history[i]
            joined = torch.cat([bank[: self.count[i]], x])
            if len(joined) >= 8:
                # Reference windows are detached. Rescale for live fraction.
                loss = variance_covariance_loss(
                    joined, variance_target=0.5, covariance_weight=1.0
                )[0]
                penalties.append(loss * min(16.0, len(joined) / len(x)))
            if self.training and torch.is_grad_enabled() and torch.isfinite(x).all():
                with torch.no_grad():
                    keep = joined[-len(bank) :]
                    bank[: len(keep)].copy_(keep)
                    self.count[i] = len(keep)
        return (
            torch.stack(penalties).mean()
            if penalties
            else next(iter(latents.values())).shared.sum() * 0
        )


def prototype_kl(pred, target, valid, prototypes, temperature=0.15):
    """Match relations to training phrases. Works with a single labeled time bin."""
    if (
        prototypes.ndim != 2
        or len(prototypes) < 2
        or not 0 < temperature <= 1
        or pred.shape != target.shape
        or pred.shape[:-1] != valid.shape
    ):
        raise ValueError("need matching bins and at least two training prototypes")
    with torch.autocast(device_type=pred.device.type, enabled=False):
        bank = F.normalize(prototypes.detach().to(pred.device, torch.float32), dim=-1)

        def scores(x):
            return (F.normalize(x.float(), dim=-1) @ bank.T) / temperature

        mask = valid & (target.detach().float().norm(dim=-1) > 1e-8)
        teacher = scores(target.detach()[mask]).softmax(-1)
        student = scores(pred[mask]).log_softmax(-1)
        return F.kl_div(student, teacher, reduction="sum") / mask.sum().clamp_min(1)


class SemanticHead(nn.Module):
    """Predict frozen event-space targets without changing the EMA target space."""

    def __init__(self, d, private, cfg):
        super().__init__()
        width = cfg["teacher_dim"]
        self.source = cfg.get("semantic_source", "both")
        dims = {"both": d + private, "private": private, "unified": d}
        self.future = nn.Linear(dims[self.source], width)
        self.past = nn.Linear(d, width)

    def forward(self, p):
        parts = {"unified": p.unified, "private": p.private["text"]}
        x = (
            torch.cat(list(parts.values()), -1)
            if self.source == "both"
            else parts[self.source]
        )
        return self.future(x)

    def losses(self, output, labels, prototypes=None):
        text = output.context.latents["text"]
        history, ok = pool_tokens_to_bins(
            text.shared, text.token_mask, text.token_positions, 16
        )

        def cosine(x, y, mask):
            per = 1 - F.cosine_similarity(x.float(), y.float(), dim=-1)
            return (per * mask).sum() / mask.sum().clamp_min(1)

        past = self.past(history)
        future = self(output.predictions)
        mask = ok & labels["past_ok"]
        seen = labels["future_ok"] & output.context.joint_mask.any(1, keepdim=True)
        terms = {
            "semantic_past": cosine(past, labels["past"], mask),
            "semantic_future": cosine(future, labels["future"], seen),
        }
        if prototypes is not None:
            terms["prototype_past"] = prototype_kl(
                past, labels["past"], mask, prototypes
            )
            terms["prototype_future"] = prototype_kl(
                future, labels["future"], seen, prototypes
            )
        return terms
