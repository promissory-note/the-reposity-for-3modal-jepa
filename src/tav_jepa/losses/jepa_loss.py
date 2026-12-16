from __future__ import annotations

from itertools import combinations
from typing import Any, Mapping

import torch
from torch import Tensor, nn
import torch.nn.functional as F

from ..models.fusion import MODALITY_ORDER
from ..models.jepa_types import JepaContext, JepaPredictions, JepaTargets
from ..models.transformer_utils import pool_tokens_to_bins
from .regularization import (
    collapse_diagnostics,
    cross_covariance_penalty,
    masked_latent_features,
    variance_covariance_loss,
)


def _masked_prediction_loss(
    prediction: Tensor,
    target: Tensor,
    mask: Tensor,
) -> tuple[Tensor, int]:
    if prediction.shape != target.shape:
        raise ValueError("prediction and target shapes must match")
    if mask.shape != prediction.shape[:2]:
        raise ValueError("target mask must be [B, K]")
    if mask.dtype != torch.bool:
        raise ValueError("target mask must be bool")
    valid = mask
    count = int(valid.sum().item())
    if count == 0:
        return prediction.sum() * 0.0, 0
    selected_prediction = prediction[valid]
    selected_target = target.detach()[valid]
    prediction_norm = F.normalize(selected_prediction, dim=-1, eps=1e-6)
    target_norm = F.normalize(selected_target, dim=-1, eps=1e-6)
    cosine_loss = (1.0 - (prediction_norm * target_norm).sum(dim=-1)).mean()
    smooth_l1 = F.smooth_l1_loss(prediction_norm, target_norm)
    return cosine_loss + smooth_l1, count


def _masked_centered_prediction_loss(
    prediction: Tensor,
    target: Tensor,
    mask: Tensor,
    running_mean: Tensor | None,
    momentum: float,
    update: bool = True,
) -> tuple[Tensor, int, Tensor | None]:
    """Prediction loss after removing the running target feature mean."""
    if prediction.shape != target.shape:
        raise ValueError("prediction and target shapes must match")
    if mask.shape != prediction.shape[:2]:
        raise ValueError("target mask must be [B, K]")
    if mask.dtype != torch.bool:
        raise ValueError("target mask must be bool")
    if not bool(mask.any()):
        return prediction.sum() * 0.0, 0, running_mean
    selected = target.detach()[mask]
    batch_mean = selected.mean(dim=0)
    if not update:
        updated_mean = torch.zeros_like(batch_mean) if running_mean is None else running_mean.to(batch_mean)
    elif running_mean is None:
        updated_mean = batch_mean
    else:
        updated_mean = (
            float(momentum) * running_mean.to(batch_mean)
            + (1.0 - float(momentum)) * batch_mean
        )
    updated_mean = updated_mean.detach()
    centered_prediction = prediction - updated_mean
    centered_target = target.detach() - updated_mean
    loss, count = _masked_prediction_loss(
        centered_prediction, centered_target, mask
    )
    return loss, count, updated_mean


def _aggregate_modality_losses(
    values: Mapping[str, tuple[Tensor, int]],
    zero: Tensor,
    weights: Mapping[str, float] | None = None,
) -> tuple[Tensor, Tensor | None]:
    active: list[tuple[str, Tensor]] = [
        (name, loss)
        for name, (loss, count) in values.items()
        if count > 0
    ]
    if not active:
        return zero, None
    stacked = torch.stack([loss for _, loss in active])
    if weights is None:
        return stacked.mean(), stacked
    total_weight = 0.0
    weighted_sum = zero
    for name, loss in active:
        weight = float(weights.get(name, 1.0))
        total_weight += weight
        weighted_sum = weighted_sum + weight * loss
    if total_weight <= 0:
        return stacked.mean(), stacked
    return weighted_sum / total_weight, stacked


class JepaLoss(nn.Module):
    """JEPA prediction, alignment, anti-collapse and orthogonality losses."""

    def __init__(
        self,
        weights: Mapping[str, float],
        alignment_bins: int = 4,
        variance_target: float = 1.0,
        varcov_variance_weight: float = 1.0,
        varcov_covariance_weight: float = 0.04,
        centered_weight: float = 0.0,
        centered_momentum: float = 0.9,
        modality_weights: Mapping[str, float] | None = None,
        unified_weight: float = 0.0,
    ) -> None:
        super().__init__()
        self.weights = {
            name: float(value)
            for name, value in weights.items()
            if not isinstance(value, Mapping)
        }
        for name in ("shared", "private", "alignment", "varcov", "orthogonality"):
            if name not in self.weights:
                raise ValueError(f"missing loss weight: {name}")
        self.alignment_bins = int(alignment_bins)
        self.variance_target = float(variance_target)
        self.varcov_variance_weight = float(varcov_variance_weight)
        self.varcov_covariance_weight = float(varcov_covariance_weight)
        if centered_weight < 0 or not 0.0 <= centered_momentum < 1.0:
            raise ValueError("invalid centered loss parameters")
        self.centered_weight = float(centered_weight)
        self.centered_momentum = float(centered_momentum)
        self.unified_weight = float(unified_weight)
        self._unified_centered_mean: Tensor | None = None
        self.modality_weights = {
            str(name): float(value)
            for name, value in (modality_weights or {}).items()
        }
        for name in ("text", "audio", "video"):
            if self.modality_weights.get(name, 1.0) < 0:
                raise ValueError("modality loss weights must be non-negative")
        self._centered_means: dict[tuple[str, str], Tensor] = {}

    def get_extra_state(self):
        return dict(unified=self._unified_centered_mean, channels=self._centered_means)

    def set_extra_state(self, state):
        self._unified_centered_mean = state["unified"]
        self._centered_means = state["channels"]

    @classmethod
    def from_config(cls, config: Mapping[str, Any]) -> "JepaLoss":
        model = config["model"]
        loss = config["loss"]
        obj = cls(
            weights=loss,
            alignment_bins=int(model["alignment_bins"]),
            variance_target=float(model["variance_target"]),
            varcov_variance_weight=float(model["varcov_variance_weight"]),
            varcov_covariance_weight=float(model["varcov_covariance_weight"]),
            centered_weight=float(loss.get("centered", 0.0)),
            centered_momentum=float(loss.get("centered_momentum", 0.9)),
            modality_weights=loss.get("modality_weights", {}),
            unified_weight=float(loss.get("unified", 0.0)),
        )

        if config.get("hades", {}).get("horizon_center"):
            from .horizon import HorizonCenter

            obj.horizon = HorizonCenter(
                model["future_queries"],
                model["d_model"],
                config["hades"].get("horizon_momentum", 0.98),
                config["hades"].get("horizon_warmup", 16),
            )
        return obj

    def forward(
        self,
        predictions: JepaPredictions,
        targets: JepaTargets,
        context: JepaContext,
        context_modality_valid: Tensor | None = None,
    ) -> dict[str, Any]:
        zero = context.joint.sum() * 0.0
        masks = dict(targets.mask)
        if context_modality_valid is not None:
            for index, modality in enumerate(MODALITY_ORDER):
                if modality in masks:
                    masks[modality] = masks[modality] & context_modality_valid[
                        :, index
                    ].unsqueeze(1)
        shared_values: dict[str, tuple[Tensor, int]] = {}
        private_values: dict[str, tuple[Tensor, int]] = {}
        for modality in MODALITY_ORDER:
            if modality not in predictions.shared or modality not in targets.shared:
                continue
            shared_values[modality] = _masked_prediction_loss(
                predictions.shared[modality],
                targets.shared[modality],
                masks[modality],
            )
        for modality in MODALITY_ORDER:
            if modality not in predictions.private or modality not in targets.private:
                continue
            private_values[modality] = _masked_prediction_loss(
                predictions.private[modality],
                targets.private[modality],
                masks[modality],
            )
        shared_loss, shared_stack = _aggregate_modality_losses(
            shared_values, zero, self.modality_weights
        )
        private_loss, private_stack = _aggregate_modality_losses(
            private_values, zero, self.modality_weights
        )
        alignment_loss = self._alignment_loss(context, zero)
        varcov_loss, variance_loss, covariance_loss = self._varcov_loss(
            context, zero
        )
        orthogonality_loss = self._orthogonality_loss(context, zero)
        total = (
            self.weights["shared"] * shared_loss
            + self.weights["private"] * private_loss
            + self.weights["alignment"] * alignment_loss
            + self.weights["varcov"] * varcov_loss
            + self.weights["orthogonality"] * orthogonality_loss
        )
        unified_loss = zero
        unified_centered_loss = zero
        horizon_count = None
        if (
            self.unified_weight > 0
            and predictions.unified is not None
            and targets.unified is not None
            and targets.unified_mask is not None
        ):
            unified_loss, _ = _masked_prediction_loss(
                predictions.unified,
                targets.unified,
                targets.unified_mask,
            )
            total = total + self.unified_weight * unified_loss
            if self.centered_weight > 0:
                if hasattr(self, "horizon"):
                    unified_centered_loss, horizon_count = self.horizon(
                        predictions.unified, targets.unified, targets.unified_mask
                    )
                else:
                    (
                        unified_centered_loss,
                        _,
                        updated_unified_mean,
                    ) = _masked_centered_prediction_loss(
                        predictions.unified,
                        targets.unified,
                        targets.unified_mask,
                        self._unified_centered_mean,
                        self.centered_momentum,
                        update=self.training,
                    )
                    if self.training and updated_unified_mean is not None:
                        self._unified_centered_mean = updated_unified_mean
                total = total + self.centered_weight * unified_centered_loss
        centered_loss = zero
        centered_values: dict[str, tuple[Tensor, int]] = {}
        if self.centered_weight > 0:
            centered_loss, centered_values = self._centered_losses(
                predictions, targets, zero, masks=masks
            )
            total = total + self.centered_weight * centered_loss
        shared_features = masked_latent_features(context.latents, "shared")
        diagnostics: dict[str, Any] = {
            "variance": variance_loss.detach(),
            "covariance": covariance_loss.detach(),
        }
        if shared_features is not None:
            for name, value in collapse_diagnostics(shared_features).items():
                diagnostics[name] = value.detach()
        result: dict[str, Any] = {
            "shared": shared_loss,
            "private": private_loss,
            "unified": unified_loss,
            "unified_centered": unified_centered_loss,
            "alignment": alignment_loss,
            "varcov": varcov_loss,
            "orthogonality": orthogonality_loss,
            "centered": centered_loss,
            "total": total,
            "diagnostics": diagnostics,
        }
        if horizon_count is not None:
            result["horizon_count"] = horizon_count
        for key, (value, count) in centered_values.items():
            result[key] = value
            result[f"{key}_count"] = count
        for modality, (value, count) in shared_values.items():
            result[f"shared_{modality}"] = value
            result[f"shared_{modality}_count"] = count
        for modality, (value, count) in private_values.items():
            result[f"private_{modality}"] = value
            result[f"private_{modality}_count"] = count
        if shared_stack is not None:
            diagnostics["shared_modality_loss_std"] = shared_stack.detach().std(
                unbiased=False
            )
        if private_stack is not None:
            diagnostics["private_modality_loss_std"] = private_stack.detach().std(
                unbiased=False
            )
        return result

    def _centered_losses(
        self,
        predictions: JepaPredictions,
        targets: JepaTargets,
        zero: Tensor,
        masks: Mapping[str, Tensor] | None = None,
    ) -> tuple[Tensor, dict[str, tuple[Tensor, int]]]:
        values: dict[str, tuple[Tensor, int]] = {}
        effective_masks = dict(targets.mask) if masks is None else dict(masks)
        for field in ("shared", "private"):
            if self.weights.get(field, 0.0) <= 0:
                continue
            predicted_field = getattr(predictions, field)
            target_field = getattr(targets, field)
            for modality in MODALITY_ORDER:
                if modality not in predicted_field or modality not in target_field:
                    continue
                key = f"{field}_centered_{modality}"
                running = self._centered_means.get((modality, field))
                loss, count, updated = _masked_centered_prediction_loss(
                    predicted_field[modality],
                    target_field[modality],
                    effective_masks[modality],
                    running,
                    self.centered_momentum, update=self.training,
                )
                if self.training and updated is not None:
                    self._centered_means[(modality, field)] = updated
                values[key] = (loss, count)
        active = [loss for loss, count in values.values() if count > 0]
        if not active:
            return zero, values
        return torch.stack(active).mean(), values

    def _alignment_loss(self, context: JepaContext, zero: Tensor) -> Tensor:
        pooled: dict[str, Tensor] = {}
        masks: dict[str, Tensor] = {}
        for modality, latent in context.latents.items():
            pooled_values, pooled_mask = pool_tokens_to_bins(
                latent.shared,
                latent.token_mask,
                latent.token_positions,
                self.alignment_bins,
            )
            pooled[modality] = pooled_values
            masks[modality] = pooled_mask
        losses: list[Tensor] = []
        for left, right in combinations(MODALITY_ORDER, 2):
            if left not in pooled or right not in pooled:
                continue
            valid = masks[left] & masks[right]
            if not bool(valid.any()):
                continue
            left_vectors = pooled[left][valid]
            right_vectors = pooled[right][valid]
            left_norm = F.normalize(left_vectors, dim=-1, eps=1e-6)
            right_norm = F.normalize(right_vectors, dim=-1, eps=1e-6)
            losses.append((1.0 - (left_norm * right_norm).sum(dim=-1)).mean())
        if not losses:
            return zero
        return torch.stack(losses).mean()

    def _varcov_loss(
        self, context: JepaContext, zero: Tensor
    ) -> tuple[Tensor, Tensor, Tensor]:
        shared = masked_latent_features(context.latents, "shared")
        private = masked_latent_features(context.latents, "private")
        if shared is None:
            return zero, zero, zero
        shared_loss, variance_loss, covariance_loss = variance_covariance_loss(
            shared,
            variance_target=self.variance_target,
            variance_weight=self.varcov_variance_weight,
            covariance_weight=self.varcov_covariance_weight,
        )
        if private is None:
            return shared_loss, variance_loss, covariance_loss
        private_loss, _, _ = variance_covariance_loss(
            private,
            variance_target=self.variance_target,
            variance_weight=self.varcov_variance_weight,
            covariance_weight=self.varcov_covariance_weight,
        )
        return (
            shared_loss + 0.5 * private_loss,
            variance_loss,
            covariance_loss,
        )

    def _orthogonality_loss(self, context: JepaContext, zero: Tensor) -> Tensor:
        values: list[Tensor] = []
        for latent in context.latents.values():
            shared = latent.shared[latent.token_mask]
            private = latent.private[latent.token_mask]
            if shared.shape[0] < 2:
                continue
            values.append(cross_covariance_penalty(shared, private))
        if not values:
            return zero
        return torch.stack(values).mean()
