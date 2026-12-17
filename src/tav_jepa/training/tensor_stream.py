"""Delayed, per-stream adaptation in a fixed feature frame. No mutation of the JEPA."""

import math

import torch


class GuardedStream:
    """Track a low-dimensional correction and score it on predictions made before feedback.

    Use one instance per independent stream and output modality. Inputs are compact
    coordinates and frozen predictions. Supply original availability timestamps.
    """

    def __init__(
        self,
        metric,
        dim,
        *,
        decay=0.96,
        ridge=2.0,
        radius=0.20,
        min_feedback=8,
        max_pending=32,
        budget=256,
        short_guard=True,
    ):
        if not (
            0 < decay <= 1
            and ridge > 0
            and 0 < radius <= 2
            and min_feedback >= 1
            and max_pending >= 1
            and budget >= 1
            and dim > 0
            and math.isfinite(ridge)
        ):
            raise ValueError("invalid online budget")
        g = metric.detach().cpu().double().clone()
        if (
            g.ndim != 2
            or not 1 <= len(g) <= 56
            or g.size(1) != len(g)
            or not torch.isfinite(g).all()
            or not torch.allclose(g, g.T)
            or torch.linalg.eigvalsh(g).min() < -1e-9
        ):
            raise ValueError("invalid training metric")
        self.decay, self.ridge, self.radius = decay, ridge, radius
        self.min_feedback, self.max_pending, self.budget = (
            min_feedback,
            max_pending,
            budget,
        )
        self.dim = dim
        self.eye = torch.eye(len(g), dtype=torch.float64)
        self.metric = g + 1.0e-4 * self.eye
        self.gram = torch.zeros_like(g)
        self.delta = g.new_zeros(len(g), dim)
        self.rhs = torch.zeros_like(self.delta)
        self.pending = {}
        self.time = -math.inf
        self.count = 0
        self.serial = 0
        self.advantage = 0.0
        self.short_guard = short_guard
        self.recent = []
        self.resets = 0
        self.age = 0
        self.active = False
        self.switches = 0

    @classmethod
    def for_head(cls, artifact, name, **kwargs):
        if (
            artifact["metadata"]["policy"] != "verified"
            or artifact["metadata"]["fit_split"] != "train"
        ):
            raise ValueError("verified observations required for a live stream")
        pack = artifact["heads"][name]
        if pack["design"] is None:
            raise ValueError("search selected the prior, no active feature space")
        return cls(pack["metric"], pack["weights"].size(1), **kwargs)

    def energy(self, w):
        return (w * (self.metric @ w)).sum().clamp_min(0) / self.dim

    @torch.no_grad()
    def issue(self, now, end, x, frozen):
        if not (math.isfinite(now) and math.isfinite(end) and self.time <= now < end):
            raise ValueError("need monotone stream and future horizon")
        if len(self.pending) >= self.max_pending:
            raise BufferError("settle or expire old forecasts first")
        x = x.detach().cpu().double().clone()
        y = frozen.detach().cpu().double().clone()
        if (
            x.shape != (len(self.delta),)
            or y.shape != (4, self.dim)
            or not torch.isfinite(x).all()
            or not torch.isfinite(y).all()
            or (x.abs() > 1).any()
        ):
            raise ValueError("invalid compact forecast")
        change = x @ self.delta
        # Bound each prediction too, including off-support input directions.
        change = change * (
            self.radius / change.square().mean().sqrt().clamp_min(1.0e-12)
        ).clamp_max(1.0)
        self.serial += 1
        self.time = now
        self.pending[self.serial] = (end, x, y, change, self.resets)
        return self.serial, (y + change if self.active else y).to(frozen).clone()

    @torch.no_grad()
    def feedback(self, ticket, now, available_at, target, valid, *, approved):
        if approved is not True:
            raise ValueError("learning not authorized for this observation")
        end, x, base, change, epoch = self.pending[ticket]
        if not (
            math.isfinite(now)
            and math.isfinite(available_at)
            and self.time <= now
            and end <= available_at <= now
        ):
            raise ValueError("premature or out-of-order feedback")
        y = target.detach().cpu().double()
        ok = valid.detach().cpu()
        if (
            ok.shape != (4,)
            or ok.dtype != torch.bool
            or y.shape != base.shape
            or not torch.isfinite(y[ok]).all()
        ):
            raise ValueError("invalid feedback")
        if not ok.any() or self.count >= self.budget:
            self.time = now
            del self.pending[ticket]
            return False
        error = y[ok] - base[ok]
        # Only the saved pre-update challenger and anchor enter the gate.
        gain = float((error.square() - (error - change).square()).mean())
        # Old tickets may still be in flight after a rollback. Never let an
        # earlier model vote on the deployment of its replacement.
        if epoch != self.resets:
            gain = 0.0
        recent = (self.recent + [(gain, float(error.square().mean()))])[-4:]
        net = sum(r[0] for r in recent)
        loss = sum(r[1] for r in recent)
        if not math.isfinite(loss + net):
            raise FloatingPointError("nonfinite feedback")
        if self.short_guard and len(recent) == 4 and net < -0.25 * loss - 1.0e-8:
            self.time = now
            del self.pending[ticket]
            self.count += 1
            self.switches += int(self.active)
            self.resets += 1
            self.active = False
            self.age = 0
            self.advantage = 0.0
            self.recent = []
            self.gram.zero_()
            self.delta.zero_()
            self.rhs.zero_()
            return False
        advantage = self.decay * self.advantage + gain
        g = self.decay * self.gram + torch.outer(x, x)
        rhs = self.decay * self.rhs + torch.outer(x, error.mean(0))
        w = torch.linalg.solve(g + self.ridge * self.eye, rhs)
        w.mul_((self.radius / self.energy(w).sqrt().clamp_min(1.0e-12)).clamp_max(1.0))
        if not torch.isfinite(w).all() or not math.isfinite(advantage):
            raise FloatingPointError("discard nonfinite update")
        self.time = now
        del self.pending[ticket]
        self.count += 1
        self.gram, self.rhs, self.delta = g, rhs, w
        self.advantage = advantage
        self.recent = recent
        self.age += 1
        active = self.age >= self.min_feedback and advantage > 1.0e-8
        if self.short_guard:
            active = active and net > 0.05 * loss
        self.switches += int(active != self.active)
        self.active = active
        return True

    def expire(self, ticket):
        del self.pending[ticket]
