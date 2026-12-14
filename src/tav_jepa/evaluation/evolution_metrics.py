from __future__ import annotations

from collections import defaultdict
from typing import Iterable, Mapping, Sequence

import numpy as np
import torch
from torch import Tensor

from .metrics import masked_latent_error


def per_sample_errors(
    prediction: Tensor,
    target: Tensor,
    mask: Tensor,
) -> tuple[Tensor, Tensor]:
    errors: list[float] = []
    counts: list[int] = []
    for index in range(prediction.shape[0]):
        value, count = masked_latent_error(
            prediction[index : index + 1],
            target[index : index + 1],
            mask[index : index + 1],
        )
        errors.append(float(value))
        counts.append(int(count))
    return (
        torch.tensor(errors, dtype=torch.float64),
        torch.tensor(counts, dtype=torch.float64),
    )


def weighted_error(
    errors: Tensor,
    counts: Tensor,
    indices: Tensor | None = None,
) -> float:
    if indices is None:
        denominator = counts.sum().clamp_min(1.0)
        return float((errors * counts).sum() / denominator)
    selected = indices.to(errors.device)
    denominator = counts[selected].sum().clamp_min(1.0)
    return float((errors[selected] * counts[selected]).sum() / denominator)


def group_indices(
    sample_keys: Sequence[str],
) -> tuple[list[str], dict[str, list[int]]]:
    groups: dict[str, list[int]] = defaultdict(list)
    for index, key in enumerate(sample_keys):
        groups[str(key)].append(index)
    labels = sorted(groups)
    return labels, groups


def cluster_bootstrap(
    candidate_errors: Tensor,
    candidate_counts: Tensor,
    baseline_errors: Tensor | None,
    baseline_counts: Tensor | None,
    group_keys: Sequence[str],
    rounds: int = 2000,
    seed: int = 20261212,
) -> dict[str, float]:
    labels, groups = group_indices(group_keys)
    if len(labels) < 2:
        return {
            "mean": 0.0,
            "ci95_low": 0.0,
            "ci95_high": 0.0,
            "prob_better": 0.0,
            "groups": float(len(labels)),
        }
    rng = np.random.default_rng(seed)
    values: list[float] = []
    for _ in range(int(rounds)):
        sampled = rng.integers(0, len(labels), size=len(labels))
        indices = torch.tensor(
            [index for group in sampled for index in groups[labels[group]]],
            dtype=torch.long,
        )
        candidate = weighted_error(candidate_errors, candidate_counts, indices)
        if baseline_errors is None:
            values.append(candidate)
        else:
            baseline = weighted_error(
                baseline_errors, baseline_counts, indices
            )
            values.append(candidate - baseline)
    tensor = torch.tensor(values, dtype=torch.float64)
    better = (
        float((tensor < 0).double().mean())
        if baseline_errors is not None
        else 0.0
    )
    return {
        "mean": float(tensor.mean()),
        "ci95_low": float(tensor.quantile(0.025)),
        "ci95_high": float(tensor.quantile(0.975)),
        "prob_better": better,
        "groups": float(len(labels)),
    }


def source_metric_table(
    metrics: Mapping[str, tuple[Tensor, Tensor]],
    source_keys: Sequence[str],
) -> dict[str, dict[str, float]]:
    labels, groups = group_indices(source_keys)
    rows: dict[str, dict[str, float]] = {}
    for label in labels:
        indices = torch.tensor(groups[label], dtype=torch.long)
        rows[label] = {
            key: weighted_error(errors, counts, indices)
            for key, (errors, counts) in metrics.items()
        }
        rows[label]["samples"] = float(len(groups[label]))
    return rows
