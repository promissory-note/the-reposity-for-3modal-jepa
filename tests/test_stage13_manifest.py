from __future__ import annotations

from pathlib import Path

import pytest

from tav_jepa.config import load_data_config
from tav_jepa.data.dataset import TavJepaDataset
from tav_jepa.data.epic_manifest import (
    DEFAULT_WINDOW_CSVS,
    build_stage13_manifest,
    write_jsonl,
)

PROJECT_ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def stage13_build():
    return build_stage13_manifest(
        PROJECT_ROOT,
        PROJECT_ROOT / "data/raw/nl_supervision/EPIC",
        window_csvs=[PROJECT_ROOT / name for name in DEFAULT_WINDOW_CSVS],
        test_participants=["P22", "P24", "P35", "P37"],
        excluded_participants=["P23", "P25"],
    )


def test_stage13_counts_and_split(stage13_build):
    summary = stage13_build.summary
    assert summary["video_count"] == 32
    assert summary["sample_count"] == 923
    assert summary["train_samples"] == 315
    assert summary["validation_samples"] == 85
    assert summary["test_samples"] == 342
    assert summary["excluded_samples"] == 181
    assert summary["context_text_valid"] == 842
    assert summary["context_text_missing"] == 81
    assert summary["future_text_valid"] == 923
    assert summary["strict_context_tri_modal"] == 842
    assert not (
        set(summary["train_sources"]) & set(summary["validation_sources"])
    )
    assert not (
        set(summary["train_sources"]) & set(summary["test_sources"])
    )
    assert not (
        set(summary["validation_sources"]) & set(summary["test_sources"])
    )
    assert not (
        set(summary["train_sources"]) & set(summary["excluded_sources"])
    )


def test_stage13_context_and_future_windows(stage13_build):
    for record in stage13_build.records:
        assert record.video_valid and record.audio_valid
        assert record.training_eligible
        assert record.training_license_status == "approved"
        for segment in record.context_text_segments:
            assert segment.start >= record.context_start - 1e-6
            assert segment.end <= record.context_end + 1e-6
            assert segment.text_type not in {
                "future_visual_caption",
                "future_audio_event_caption",
                "future_event_caption",
            }
        for segment in record.future_text_segments:
            assert segment.start >= record.future_start - 1e-6
            assert segment.end <= record.future_end + 1e-6
            assert segment.text_type.startswith("future_")
        assert record.future_text_valid
        assert record.extra["context_text_caveat"]


def test_stage13_missing_context_keeps_text_mask_false(stage13_build):
    missing = [record for record in stage13_build.records if not record.context_text_valid]
    assert len(missing) == 81
    for record in missing:
        assert record.context_text_segments == []
        assert record.extra["strict_context_tri_modal_eligible"] is False
        assert record.future_text_valid is True


def test_stage13_manifest_loads_through_dataset(stage13_build, tmp_path):
    manifest = write_jsonl(
        stage13_build.records[:1], tmp_path / "stage13_one.jsonl"
    )
    dataset = TavJepaDataset(
        manifest,
        config=load_data_config(),
        split="train",
        max_samples=1,
    )
    sample = dataset[0]
    assert sample["video_context"].shape == (16, 3, 160, 160)
    assert sample["video_future"].shape == (4, 3, 160, 160)
    assert sample["audio_context_mel"].shape == (80, 200)
    assert sample["audio_future_mel"].shape == (80, 50)
    assert sample["context_text_valid"] is True
    assert sample["future_text_valid"] is True
