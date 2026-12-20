"""ResNet-style staged unfreezing helpers for the V15 world predictor blocks."""

from __future__ import annotations

from typing import Iterable

from torch import nn


def predictor_parameters(model: nn.Module) -> list[nn.Parameter]:
    """Return all shared/private predictor parameters in deterministic order."""
    return [
        parameter
        for module in (model.shared_predictor, model.private_predictors)
        for parameter in module.parameters()
    ]


def set_predictor_trainable(model: nn.Module, trainable: bool) -> None:
    for parameter in predictor_parameters(model):
        parameter.requires_grad_(bool(trainable))


def active_parameter_count(model: nn.Module) -> int:
    return sum(
        parameter.numel()
        for parameter in model.parameters()
        if parameter.requires_grad
    )


def stage_requires_grad(
    model: nn.Module,
    *,
    optimizer: Iterable | None = None,
) -> dict[str, int]:
    """Report parameter counts for staged training after predictor toggling."""
    return {
        "active": active_parameter_count(model),
        "predictor": sum(parameter.numel() for parameter in predictor_parameters(model)),
        "total_online": model.online_parameter_count(),
    }
