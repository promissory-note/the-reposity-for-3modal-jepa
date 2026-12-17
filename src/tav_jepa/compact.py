"""Frozen deployment for unified forecasts with optional future-text semantics."""

from copy import deepcopy
from pathlib import Path

import torch
from torch import nn

from .models import JepaCore
from .models.depth_wires import install


class CompactForecast(nn.Module):
    def __init__(self, world, semantic=False, mode="dense", layouts=None):
        super().__init__()
        if (
            world.training
            or world.shared_predictor.mode != "unified"
            or world.ar_rollout
        ):
            raise ValueError("need an eval-mode parallel unified model")
        if semantic and (
            world.semantic is None
            or world.semantic.source not in {"both", "private", "unified"}
        ):
            raise ValueError("missing semantic head")
        self.semantic = bool(semantic)
        self.mode = mode
        self.config = deepcopy(world.config)
        self.core = deepcopy(world)
        m = self.core
        m.target_encoder = nn.Identity()
        m.criterion = nn.Identity()
        m.window_queue = None
        self.source = m.semantic.source if semantic else None
        if self.source in {"both", "private"}:
            m.private_predictors = nn.ModuleDict({"text": m.private_predictors["text"]})
        else:
            m.private_predictors = nn.ModuleDict()
        if not semantic:
            m.semantic = None
        else:
            m.semantic.past = None
        self.layouts = install(m, mode, layouts)
        self.eval().requires_grad_(False)

    @torch.inference_mode()
    def forward(self, context):
        if self.training or self.core.training:
            raise ValueError("inference only")
        if set(context) - {"audio", "video", "text", "actions"}:
            raise ValueError("expected past inputs only")
        m = self.core
        c = m.encode_context(**context)
        if not c.joint_mask.any(1).all():
            raise ValueError("empty context")
        z = m.shared_predictor(c.joint, c.joint_mask, m.future_positions)
        if m.residual_target:
            z = z + m._context_anchor(c)
        z = m._read(z, c.latents)
        out = {"unified": z}
        if m.observations is not None:
            out["observations"] = m.observations(z)
        if self.semantic:
            x = z
            if self.source != "unified":
                t = m.private_predictors["text"](
                    c.joint,
                    c.joint_mask,
                    c.latents.get("text"),
                    m.future_positions.to(c.joint),
                )
                x = torch.cat([z, t], -1) if self.source == "both" else t
            out["semantic"] = m.semantic.future(x)
        return out

    def save(self, path):
        with Path(path).open("xb") as f:
            torch.save(
                {
                    "version": 1,
                    "config": self.config,
                    "semantic": self.semantic,
                    "mode": self.mode,
                    "layouts": self.layouts,
                    "state": self.state_dict(),
                },
                f,
            )

    @classmethod
    def load(cls, path):
        data = torch.load(path, map_location="cpu", weights_only=True)
        if data["version"] != 1:
            raise ValueError("unknown deployment format")
        with torch.random.fork_rng(devices=[]):
            world = JepaCore(data["config"]).eval()
            reader = cls(world, data["semantic"], data["mode"], data["layouts"])
        reader.load_state_dict(data["state"], strict=True)
        return reader
