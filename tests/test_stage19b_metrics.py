from __future__ import annotations

import torch

from tav_jepa.evaluation import (
    aggregate_metrics,
    prediction_error_summary,
    shuffled_targets,
)
from tav_jepa.losses.regularization import collapse_diagnostics, effective_rank
from tav_jepa.models import JepaPredictions, JepaTargets


def test_effective_rank_known_cases():
    generator = torch.Generator().manual_seed(7)
    rank_one = torch.randn(64, 1, generator=generator) @ torch.randn(
        1, 16, generator=generator
    )
    isotropic = torch.randn(128, 16, generator=generator)
    unique = torch.randn(4, 16, generator=generator)
    duplicated = unique.repeat(16, 1)
    assert float(effective_rank(rank_one)) < 1.1
    assert 4.0 < float(effective_rank(isotropic)) < 16.0
    assert float(effective_rank(duplicated)) < 4.1


def test_pairwise_cosine_centering_matters():
    generator = torch.Generator().manual_seed(11)
    base = torch.randn(64, 16, generator=generator)
    shifted = base + 100.0
    diagnostics = collapse_diagnostics(shifted)
    assert float(diagnostics["mean_pairwise_cosine"]) > 0.99
    assert float(diagnostics["mean_centered_pairwise_cosine"]) < 0.5
    assert float(diagnostics["effective_rank"]) > 4.0


def test_shuffled_targets_rolls_masks_and_values_together():
    shared = {"text": torch.arange(3 * 4 * 2, dtype=torch.float32).reshape(3, 4, 2)}
    private = {"text": shared["text"] + 100.0}
    mask = torch.tensor(
        [
            [True, True, False, False],
            [True, True, True, False],
            [True, True, True, True],
        ]
    )
    targets = JepaTargets(
        shared=shared,
        private=private,
        mask={"text": mask},
        positions=torch.tensor([0.125, 0.375, 0.625, 0.875]),
    )
    shuffled = shuffled_targets(targets)
    assert torch.equal(shuffled.shared["text"][0], shared["text"][2])
    assert torch.equal(shuffled.mask["text"][0], mask[2])
    assert torch.equal(shuffled.mask["text"][1], mask[0])
    assert torch.equal(shuffled.mask["text"][2], mask[1])

    single = JepaTargets(
        shared={"text": shared["text"][:1]},
        private={"text": private["text"][:1]},
        mask={"text": mask[:1]},
        positions=torch.tensor([0.125, 0.375, 0.625, 0.875]),
    )
    shuffled_single = shuffled_targets(single)
    assert torch.equal(shuffled_single.mask["text"][0], mask[0].roll(1, dims=0))


def test_prediction_error_counts_and_count_weighted_total():
    positions = torch.tensor([0.125, 0.375, 0.625, 0.875])
    zeros = torch.zeros(2, 4, 4)
    text_target = torch.randn(2, 4, 4, generator=torch.Generator().manual_seed(3))
    text_mask = torch.ones(2, 4, dtype=torch.bool)
    audio_mask = torch.tensor(
        [[True, True, False, False], [True, True, False, False]]
    )
    targets = JepaTargets(
        shared={"text": text_target.clone(), "audio": zeros.clone()},
        private={"text": text_target.clone(), "audio": zeros.clone()},
        mask={"text": text_mask, "audio": audio_mask},
        positions=positions,
    )
    predictions = JepaPredictions(
        shared={"text": text_target.clone(), "audio": torch.ones(2, 4, 4)},
        private={"text": text_target.clone(), "audio": torch.ones(2, 4, 4)},
        mask={"text": text_mask.clone(), "audio": audio_mask.clone()},
        positions=positions,
    )
    metrics = prediction_error_summary(predictions, targets, "probe")
    assert metrics["probe_text_count"] == 8
    assert metrics["probe_audio_count"] == 4
    assert abs(metrics["probe_text_shared"]) < 1e-6
    assert metrics["probe_audio_shared"] > 0.0
    assert metrics["probe_total_weighted"] < metrics["probe_total"]


def test_aggregate_metrics_weights_batches_by_size():
    metrics = aggregate_metrics(
        [{"x": 1.0, "x_count": 1.0}, {"x": 3.0, "x_count": 3.0}],
        [1, 3],
    )
    assert metrics["x"] == 2.5
    assert metrics["x_count"] == 4.0
