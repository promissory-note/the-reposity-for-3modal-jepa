from __future__ import annotations

from typing import Mapping

from torch import Tensor
import torch.nn.functional as F

from ..models.jepa_types import JepaPredictions, JepaTargets
from ..models.fusion import MODALITY_ORDER


def masked_latent_metrics(
    prediction: Tensor,
    target: Tensor,
    mask: Tensor,
) -> dict[str, float]:
    if prediction.shape != target.shape:
        raise ValueError("prediction and target shapes must match")
    if mask.shape != prediction.shape[:2]:
        raise ValueError("mask must be [B, K]")
    valid = mask
    count = int(valid.sum().item())
    if count == 0:
        return {
            "count": 0,
            "cosine_similarity": 0.0,
            "cosine_distance": 0.0,
            "normalized_l1": 0.0,
            "normalized_mse": 0.0,
        }
    selected_prediction = prediction[valid].float()
    selected_target = target[valid].float()
    prediction_norm = F.normalize(selected_prediction, dim=-1, eps=1e-6)
    target_norm = F.normalize(selected_target, dim=-1, eps=1e-6)
    cosine = (prediction_norm * target_norm).sum(dim=-1).mean()
    l1 = (selected_prediction - selected_target).abs().mean()
    mse = (selected_prediction - selected_target).pow(2).mean()
    scale_l1 = selected_target.abs().mean().clamp_min(1e-6)
    scale_mse = selected_target.pow(2).mean().clamp_min(1e-6)
    return {
        "count": count,
        "cosine_similarity": float(cosine.detach().cpu()),
        "cosine_distance": float((1.0 - cosine).detach().cpu()),
        "normalized_l1": float((l1 / scale_l1).detach().cpu()),
        "normalized_mse": float((mse / scale_mse).detach().cpu()),
    }


def masked_latent_error(
    prediction: Tensor,
    target: Tensor,
    mask: Tensor,
) -> tuple[float, int]:
    valid = mask
    count = int(valid.sum().item())
    if count == 0:
        return 0.0, 0
    prediction_norm = F.normalize(prediction[valid].float(), dim=-1, eps=1e-6)
    target_norm = F.normalize(target[valid].float(), dim=-1, eps=1e-6)
    cosine_loss = (1.0 - (prediction_norm * target_norm).sum(dim=-1)).mean()
    smooth_l1 = F.smooth_l1_loss(prediction_norm, target_norm)
    return float((cosine_loss + smooth_l1).detach().cpu()), count


def centered_prediction_error_summary(
    predictions: JepaPredictions,
    targets: JepaTargets,
    prefix: str,
) -> dict[str, float]:
    """Evaluate prediction after removing the target feature mean.

    This isolates the ability to predict sample/bucket-specific deviations from
    the shared target mean. The mean is computed over all valid target slots in
    the supplied (normally full-split) tensors, separately for every modality
    and shared/private field. The previous uncentered metrics are unchanged.
    """
    if predictions.unified is not None:
        raise ValueError("centered unified evaluation requires a frozen training center; use evaluation.paired")
    shared_errors = []
    private_errors = []
    shared_counts = []
    private_counts = []
    result: dict[str, float] = {}
    for modality in MODALITY_ORDER:
        if modality not in targets.shared:
            continue
        target_mask = targets.mask[modality]
        shared_target = targets.shared[modality]
        private_target = targets.private[modality]
        if not bool(target_mask.any()):
            result[f"{prefix}_{modality}_shared"] = 0.0
            result[f"{prefix}_{modality}_private"] = 0.0
            result[f"{prefix}_{modality}_count"] = 0
            continue
        shared_mean = shared_target[target_mask].mean(dim=0, keepdim=True)
        private_mean = private_target[target_mask].mean(dim=0, keepdim=True)
        shared_error, shared_count = masked_latent_error(
            predictions.shared[modality] - shared_mean,
            shared_target - shared_mean,
            target_mask,
        )
        private_error, private_count = masked_latent_error(
            predictions.private[modality] - private_mean,
            private_target - private_mean,
            target_mask,
        )
        result[f"{prefix}_{modality}_shared"] = shared_error
        result[f"{prefix}_{modality}_private"] = private_error
        result[f"{prefix}_{modality}_count"] = min(shared_count, private_count)
        if shared_count > 0:
            shared_errors.append(shared_error)
            shared_counts.append(shared_count)
        if private_count > 0:
            private_errors.append(private_error)
            private_counts.append(private_count)
    result[f"{prefix}_shared"] = (
        sum(shared_errors) / len(shared_errors) if shared_errors else 0.0
    )
    result[f"{prefix}_private"] = (
        sum(private_errors) / len(private_errors) if private_errors else 0.0
    )
    result[f"{prefix}_total"] = (
        result[f"{prefix}_shared"] + result[f"{prefix}_private"]
    )
    result[f"{prefix}_shared_weighted"] = (
        sum(error * count for error, count in zip(shared_errors, shared_counts))
        / sum(shared_counts)
        if shared_counts and sum(shared_counts) > 0
        else 0.0
    )
    result[f"{prefix}_private_weighted"] = (
        sum(error * count for error, count in zip(private_errors, private_counts))
        / sum(private_counts)
        if private_counts and sum(private_counts) > 0
        else 0.0
    )
    result[f"{prefix}_total_weighted"] = (
        result[f"{prefix}_shared_weighted"]
        + result[f"{prefix}_private_weighted"]
    )
    return result


def prediction_error_summary(
    predictions: JepaPredictions,
    targets: JepaTargets,
    prefix: str,
) -> dict[str, float]:
    if predictions.unified is not None:
        value, count = masked_latent_error(predictions.unified, targets.unified, targets.unified_mask)
        return {prefix+"_unified": value, prefix+"_unified_count": count, prefix+"_total": value}
    shared_errors = []
    private_errors = []
    shared_counts = []
    private_counts = []
    result: dict[str, float] = {}
    for modality in MODALITY_ORDER:
        if modality not in targets.shared:
            continue
        shared_error, shared_count = masked_latent_error(
            predictions.shared[modality],
            targets.shared[modality],
            targets.mask[modality],
        )
        private_error, private_count = masked_latent_error(
            predictions.private[modality],
            targets.private[modality],
            targets.mask[modality],
        )
        result[f"{prefix}_{modality}_shared"] = shared_error
        result[f"{prefix}_{modality}_private"] = private_error
        result[f"{prefix}_{modality}_count"] = min(shared_count, private_count)
        if shared_count > 0:
            shared_errors.append(shared_error)
            shared_counts.append(shared_count)
        if private_count > 0:
            private_errors.append(private_error)
            private_counts.append(private_count)
    result[f"{prefix}_shared"] = (
        sum(shared_errors) / len(shared_errors) if shared_errors else 0.0
    )
    result[f"{prefix}_private"] = (
        sum(private_errors) / len(private_errors) if private_errors else 0.0
    )
    result[f"{prefix}_total"] = (
        result[f"{prefix}_shared"] + result[f"{prefix}_private"]
    )
    result[f"{prefix}_shared_weighted"] = (
        sum(error * count for error, count in zip(shared_errors, shared_counts))
        / sum(shared_counts)
        if shared_counts and sum(shared_counts) > 0
        else 0.0
    )
    result[f"{prefix}_private_weighted"] = (
        sum(error * count for error, count in zip(private_errors, private_counts))
        / sum(private_counts)
        if private_counts and sum(private_counts) > 0
        else 0.0
    )
    result[f"{prefix}_total_weighted"] = (
        result[f"{prefix}_shared_weighted"]
        + result[f"{prefix}_private_weighted"]
    )
    return result


def aggregate_metrics(
    batch_metrics: list[Mapping[str, float]],
    batch_sizes: list[int],
) -> dict[str, float]:
    if len(batch_metrics) != len(batch_sizes):
        raise ValueError("metrics and batch sizes must match")
    total = sum(batch_sizes)
    if total == 0:
        return {}
    keys = set().union(*(entry.keys() for entry in batch_metrics))
    output: dict[str, float] = {}
    for key in sorted(keys):
        if key.endswith("_count"):
            output[key] = float(
                sum(entry.get(key, 0.0) for entry in batch_metrics)
            )
            continue
        numerator = sum(
            float(entry.get(key, 0.0)) * size
            for entry, size in zip(batch_metrics, batch_sizes)
        )
        output[key] = numerator / float(total)
    return output
