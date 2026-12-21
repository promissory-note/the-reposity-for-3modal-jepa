from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from torch import Tensor

from .shared_private import ProjectedLatents


@dataclass
class JepaContext:
    latents: dict[str, ProjectedLatents]
    joint: Tensor
    joint_mask: Tensor
    observed_history: Tensor | None = None


@dataclass
class JepaTargets:
    shared: dict[str, Tensor]
    private: dict[str, Tensor]
    mask: dict[str, Tensor]
    positions: Tensor
    unified: Tensor | None = None
    unified_mask: Tensor | None = None


@dataclass
class JepaPredictions:
    shared: dict[str, Tensor]
    private: dict[str, Tensor]
    mask: dict[str, Tensor]
    positions: Tensor
    unified: Tensor | None = None


@dataclass
class JepaOutput:
    context: JepaContext
    predictions: JepaPredictions
    targets: JepaTargets | None
    loss: dict[str, Any] | None
