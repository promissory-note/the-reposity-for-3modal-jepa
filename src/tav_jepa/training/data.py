from __future__ import annotations

import random
from pathlib import Path
from typing import Any, Mapping

from torch.utils.data import Subset

from ..data.dataset import TavJepaDataset, make_dataloader


def source_holdout_indices(
    records,
    validation_fraction: float,
    seed: int,
) -> tuple[list[int], list[int]]:
    if not 0.0 < float(validation_fraction) < 1.0:
        raise ValueError("validation_fraction must be in (0, 1)")
    source_ids = sorted({record.source_id for record in records})
    if len(source_ids) < 2:
        raise ValueError("source-level holdout requires at least two sources")
    generator = random.Random(int(seed))
    generator.shuffle(source_ids)
    validation_count = max(1, int(round(len(source_ids) * validation_fraction)))
    validation_count = min(validation_count, len(source_ids) - 1)
    validation_sources = set(source_ids[:validation_count])
    train_indices: list[int] = []
    validation_indices: list[int] = []
    for index, record in enumerate(records):
        if record.source_id in validation_sources:
            validation_indices.append(index)
        else:
            train_indices.append(index)
    if not train_indices or not validation_indices:
        raise ValueError("source-level holdout produced an empty split")
    return train_indices, validation_indices


def build_evaluation_loader(
    manifest_path: str | Path,
    config: Mapping[str, Any],
    batch_size: int | None = None,
    validation_fraction: float = 0.2,
    seed: int | None = None,
):
    """Build a validation loader without granting training permission."""
    seed_value = int(
        seed if seed is not None else config["project"].get("seed", 42)
    )
    dataset = TavJepaDataset(
        manifest_path,
        config=dict(config),
        split=None,
        require_training_license=False,
    )
    validation_records = [
        record for record in dataset.records if record.split == "validation"
    ]
    if validation_records:
        indices = [
            index
            for index, record in enumerate(dataset.records)
            if record.split == "validation"
        ]
        dataset = Subset(dataset, indices)
    else:
        _, validation_indices = source_holdout_indices(
            dataset.records,
            validation_fraction,
            seed_value,
        )
        dataset = Subset(dataset, validation_indices)
    workers = int(config["runtime"].get("num_workers", 0))
    pin_memory = bool(config["runtime"].get("pin_memory", False))
    return make_dataloader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=workers,
        pin_memory=pin_memory,
    )


def build_train_validation_loaders(
    manifest_path: str | Path,
    config: Mapping[str, Any],
    batch_size: int | None = None,
    validation_batch_size: int | None = None,
    num_workers: int | None = None,
    validation_fraction: float = 0.2,
    seed: int | None = None,
):
    """Build source-isolated train/validation loaders with license gating."""
    seed_value = int(
        seed if seed is not None else config["project"].get("seed", 42)
    )
    train_dataset = TavJepaDataset(
        manifest_path,
        config=dict(config),
        split="train",
        require_training_license=True,
    )
    validation_dataset = TavJepaDataset(
        manifest_path,
        config=dict(config),
        split="validation",
        require_training_license=False,
    )
    if len(train_dataset) == 0:
        raise ValueError("training split is empty")
    if len(validation_dataset) == 0:
        train_indices, validation_indices = source_holdout_indices(
            train_dataset.records,
            validation_fraction,
            seed_value,
        )
        train_dataset = Subset(train_dataset, train_indices)
        validation_dataset = Subset(
            train_dataset.dataset, validation_indices
        )
    train_sources = {
        train_dataset.dataset.records[index].source_id
        if isinstance(train_dataset, Subset)
        else train_dataset.records[index].source_id
        for index in (
            train_dataset.indices
            if isinstance(train_dataset, Subset)
            else range(len(train_dataset))
        )
    }
    validation_sources = {
        validation_dataset.dataset.records[index].source_id
        if isinstance(validation_dataset, Subset)
        else validation_dataset.records[index].source_id
        for index in (
            validation_dataset.indices
            if isinstance(validation_dataset, Subset)
            else range(len(validation_dataset))
        )
    }
    overlap = train_sources & validation_sources
    if overlap:
        raise ValueError(
            f"train/validation source leakage detected: {sorted(overlap)[:5]}"
        )
    workers = int(
        num_workers
        if num_workers is not None
        else config["runtime"].get("num_workers", 0)
    )
    pin_memory = bool(config["runtime"].get("pin_memory", False))
    train_loader = make_dataloader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=workers,
        pin_memory=pin_memory,
    )
    validation_loader = make_dataloader(
        validation_dataset,
        batch_size=validation_batch_size or batch_size,
        shuffle=False,
        num_workers=workers,
        pin_memory=pin_memory,
    )
    return (
        train_loader,
        validation_loader,
        train_sources,
        validation_sources,
    )
