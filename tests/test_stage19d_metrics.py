from __future__ import annotations

import torch

from tav_jepa.evaluation import (
    centered_prediction_error_summary,
    prediction_error_summary,
)
from tav_jepa.models import JepaPredictions, JepaTargets


def _targets(shared: torch.Tensor, private: torch.Tensor, mask: torch.Tensor):
    return JepaTargets(
        shared={"video": shared},
        private={"video": private},
        mask={"video": mask},
        positions=torch.tensor([0.125, 0.375, 0.625, 0.875]),
    )


def _predictions(
    shared: torch.Tensor, private: torch.Tensor, mask: torch.Tensor
):
    return JepaPredictions(
        shared={"video": shared},
        private={"video": private},
        mask={"video": mask.clone()},
        positions=torch.tensor([0.125, 0.375, 0.625, 0.875]),
    )


def test_centered_error_rewards_deviation_prediction():
    generator = torch.Generator().manual_seed(5)
    mask = torch.ones(8, 4, dtype=torch.bool)
    mean = torch.full((8, 4, 16), 3.0)
    deviation = torch.randn(8, 4, 16, generator=generator)
    target = mean + deviation
    targets = _targets(target.clone(), target.clone(), mask)
    mean_only = _predictions(mean.clone(), mean.clone(), mask)
    perfect = _predictions(target.clone(), target.clone(), mask)

    uncentered = prediction_error_summary(mean_only, targets, "probe")
    centered = centered_prediction_error_summary(mean_only, targets, "probe")
    centered_perfect = centered_prediction_error_summary(
        perfect, targets, "probe"
    )

    assert uncentered["probe_total_weighted"] < 0.2
    assert centered["probe_total_weighted"] > 1.0
    assert centered_perfect["probe_total_weighted"] < 1e-6


def test_centered_error_respects_masks_and_counts():
    mask = torch.tensor(
        [
            [True, True, False, False],
            [True, False, False, False],
            [True, True, True, True],
        ]
    )
    target = torch.randn(3, 4, 8, generator=torch.Generator().manual_seed(9))
    predictions = _predictions(target.clone(), target.clone(), mask)
    targets = _targets(target.clone(), target.clone(), mask)
    metrics = centered_prediction_error_summary(predictions, targets, "probe")
    assert metrics["probe_video_count"] == 7
    assert metrics["probe_video_shared"] < 1e-6
    assert metrics["probe_video_private"] < 1e-6
    assert metrics["probe_total_weighted"] < 1e-6
