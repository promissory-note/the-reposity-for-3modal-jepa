"""Frozen-core V22 wrapper: only the future predictor modules are replaced/trained."""

from __future__ import annotations

import torch
from dataclasses import replace
from itertools import chain

from v20.common import FUTURE_BINS, MODES
from v20.world import Plan, average, stack, unit, pair, tri
from v21.model import Core

from .predictors import CTMForecast, TransformerForecast


class ForecastCore(Core):
    def __init__(
        self,
        profile: str,
        plan: Plan = Plan(),
        method: str = "transformer",
        predictor_kwargs: dict | None = None,
    ):
        if method not in {"transformer", "ctm"}:
            raise ValueError(method)
        super().__init__(profile, plan)
        # Remove the old V20/V21 predictor stacks; retain the frozen core, EMA,
        # encoders, fusion, output heads and all target contracts.
        del self.shared
        del self.private
        self.forecast_method = method
        w = int(self.adapters.layers[0][1].out_features)
        kwargs = dict(predictor_kwargs or {})
        self.predictor = (
            TransformerForecast(w=w, **kwargs)
            if method == "transformer"
            else CTMForecast(w=w, **kwargs)
        )
        self._first = None

    def forward(self, x, drop=None, ablate=None, one_pass=False):
        if (ablate or one_pass) and (self.training or torch.is_grad_enabled()):
            raise ValueError("evaluation only")
        original = self.plan
        self._first = None
        try:
            if one_pass and original.loops > 1:
                self.plan = replace(original, loops=1)
            return self._forward(x, drop, ablate, one_pass)
        finally:
            self.plan = original
            self._history = self._first = None

    def _forward(self, x, drop=None, ablate=None, one_pass=False):
        core_params = chain(
            self.adapters.parameters(), self.streams.parameters(),
            self.fusion.parameters(), self.edge.parameters(),
            [self.status.weight, self.subsets, self.position],
        )
        core_frozen = not any(p.requires_grad for p in core_params)
        with torch.set_grad_enabled(torch.is_grad_enabled() and not core_frozen):
            s, z, base, mask = self.encode(x, drop)
            a, b, c = s
            r = self.plan.bond
            weights = (1 + 0.25 * self.subsets.tanh()).repeat_interleave(4, dim=0)
            # Keep the original graph order (including gradient accumulation) for D4.
            explicit = getattr(self.predictor, "explicit_interactions", True)
            if explicit:
                cross = (
                    sum(
                        weights[:, j + 3, None] * unit(pair(u, v, r))
                        for j, (u, v) in enumerate(((a, b), (b, c), (c, a)))
                    )
                    / 3
                )
                triple = unit(tri(a, b, c, r)).repeat_interleave(r * r, dim=-1)
            mix = (
                sum(x * weights[:, j, None] for j, x in enumerate(s)) / 3
                + self.status(mask.float())
                + self.position
            )
            if explicit and ablate != "pairs":
                mix = mix + 0.35 * cross
            if explicit and ablate != "triple":
                mix = mix + 0.20 * weights[:, 6, None] * triple
            h = self.temporal_memory(unit(stack(self.fusion, mix)))
        if self.profile != "demo" and h.size(1) != 16:
            raise ValueError("wrong history")
        q, local = self.predictor(h, z, mask, ablate=ablate, one_pass=one_pass)
        pred = []
        for i in range(3):
            delta = self.out[i](local[i] + 0.5 * q).float()
            pred.append(delta + base[i] if i != 2 else delta)
        return dict(
            pred=pred,
            base=base,
            latent=q,
            private=local,
            context=[average(u, mask[:, :, j]) for j, u in enumerate(z)],
            present=mask.any(1),
            world_state=h,
            change=q - h[:, -1:],
            first=self._first,
        )
