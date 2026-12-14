from __future__ import annotations

from pathlib import Path

import pytest

from tav_jepa.data.dataset import TavJepaDataset, make_dataloader
from tav_jepa.data.manifest import (
    ManifestError,
    SampleRecord,
    write_manifest,
)
from tav_jepa.data.subtitle_parser import TextSegment, WordTimestamp


def build_manifest(
    tmp_path: Path,
    media: dict,
    count: int,
    split: str = "train",
    source_prefix: str = "source",
    missing_media: bool = False,
) -> Path:
    records = []
    for index in range(count):
        anchor = 4.0 + 2.0 * index / max(1, count - 1)
        context_segment = TextSegment(
            start=anchor - 1.0,
            end=anchor - 0.5,
            text=f"context {index}",
            language="en",
            source="synthetic",
            words=[
                WordTimestamp(anchor - 1.0, anchor - 0.75, "context"),
                WordTimestamp(anchor - 0.75, anchor - 0.5, str(index)),
            ],
        )
        future_segment = TextSegment(
            start=anchor + 0.1,
            end=anchor + 0.5,
            text=f"future {index}",
            text_type="future_transcript",
            language="en",
            source="synthetic",
            words=[
                WordTimestamp(anchor + 0.1, anchor + 0.3, "future"),
                WordTimestamp(anchor + 0.3, anchor + 0.5, str(index)),
            ],
        )
        if missing_media:
            video_path = str(tmp_path / "missing_video.mp4")
            audio_path = str(tmp_path / "missing_audio.wav")
        else:
            video_path = str(media["video"])
            audio_path = str(media["audio"])
        records.append(
            SampleRecord(
                sample_id=f"{source_prefix}_{index:06d}",
                source_id=f"{source_prefix}_{index:06d}",
                context_start=anchor - 4.0,
                context_end=anchor,
                future_start=anchor,
                future_end=anchor + 1.0,
                video_path=video_path,
                original_audio_path=audio_path,
                context_text_segments=[context_segment],
                future_text_segments=[future_segment],
                future_event_caption=f"future event {index}",
                audio_role="original_scene_audio",
                transcript_source="synthetic",
                annotation_source="synthetic",
                language="en",
                text_audio_match_status="verified",
                original_media_license="synthetic-test",
                audio_description_license="not_applicable",
                annotation_license="synthetic-test",
                training_license_status="approved",
                split=split,
                video_valid=True,
                audio_valid=True,
                speech_text_valid=True,
                visual_caption_valid=False,
                future_transcript_valid=True,
                future_event_caption_valid=True,
            )
        )
    manifest_path = tmp_path / f"{source_prefix}_{split}.jsonl"
    write_manifest(records, manifest_path)
    return manifest_path


def test_dataset_len_and_first_sample(tmp_path, synthetic_media, data_config):
    manifest = build_manifest(tmp_path, synthetic_media, 32)
    dataset = TavJepaDataset(manifest, config=data_config)
    assert len(dataset) == 32
    sample = dataset[0]
    assert sample["video_context"].shape == (16, 3, 160, 160)
    assert sample["video_future"].shape == (4, 3, 160, 160)
    assert sample["audio_context_mel"].shape == (80, 200)
    assert sample["audio_future_mel"].shape == (80, 50)
    assert sample["window_semantics"] == "half_open"
    assert sample["original_media_license"] == "synthetic-test"
    assert sample["annotation_license"] == "synthetic-test"
    assert sample["authorization_metadata_complete"] is True
    assert sample["training_license_status"] == "approved"
    assert sample["training_eligible"] is True
    assert sample["context_text_valid"] is True
    assert sample["future_text_valid"] is True
    assert sample["video_context_valid"] is True
    assert sample["video_future_valid"] is True
    assert sample["audio_context_valid"] is True
    assert sample["audio_future_valid"] is True
    assert sample["video_context_coverage"] == pytest.approx(1.0)
    assert sample["video_future_coverage"] == pytest.approx(1.0)
    assert sample["audio_context_coverage"] == pytest.approx(1.0)
    assert sample["audio_future_coverage"] == pytest.approx(1.0)
    assert sample["video_context_reason"] is None
    assert sample["video_future_reason"] is None
    assert sample["audio_context_reason"] is None
    assert sample["audio_future_reason"] is None
    assert sample["context_text_segments"][0]["text"] == "context 0"
    assert sample["future_text_segments"][0]["text"] == "future 0"
    assert sample["future_event_caption"] == "future event 0"
    assert sample["future_event_caption_valid"] is True
    assert sample["window"]["future_start"] == pytest.approx(4.0)
    timestamps = sample["video_context_timestamps"]
    future_timestamps = sample["video_future_timestamps"]
    assert float(timestamps.max()) < sample["window"]["future_start"]
    assert float(future_timestamps.min()) >= sample["window"]["future_start"]


def test_dataset_all_32_samples(tmp_path, synthetic_media, data_config):
    manifest = build_manifest(tmp_path, synthetic_media, 32)
    dataset = TavJepaDataset(manifest, config=data_config)
    for index in range(len(dataset)):
        sample = dataset[index]
        assert sample["video_context"].shape == (16, 3, 160, 160)
        assert sample["video_future"].shape == (4, 3, 160, 160)
        assert sample["audio_context_mel"].shape == (80, 200)
        assert sample["audio_future_mel"].shape == (80, 50)
        assert sample["video_context_valid"] is True
        assert sample["video_future_valid"] is True
        assert sample["audio_context_valid"] is True
        assert sample["audio_future_valid"] is True


def test_dataloader_collate(tmp_path, synthetic_media, data_config):
    manifest = build_manifest(tmp_path, synthetic_media, 4)
    dataset = TavJepaDataset(manifest, config=data_config)
    loader = make_dataloader(dataset, batch_size=2)
    batch = next(iter(loader))
    assert batch["video_context"].shape == (2, 16, 3, 160, 160)
    assert batch["video_future"].shape == (2, 4, 3, 160, 160)
    assert batch["audio_context_mel"].shape == (2, 80, 200)
    assert batch["audio_future_mel"].shape == (2, 80, 50)
    assert batch["video_context_valid"].shape == (2,)
    assert batch["video_context_valid"].all()
    assert batch["audio_future_valid"].all()
    assert len(batch["sample_id"]) == 2


def test_split_filter(tmp_path, synthetic_media, data_config):
    train_manifest = build_manifest(
        tmp_path, synthetic_media, 2, split="train", source_prefix="train"
    )
    validation_manifest = build_manifest(
        tmp_path,
        synthetic_media,
        2,
        split="validation",
        source_prefix="validation",
    )
    combined = tmp_path / "combined.jsonl"
    combined.write_text(
        train_manifest.read_text(encoding="utf-8")
        + validation_manifest.read_text(encoding="utf-8"),
        encoding="utf-8",
    )
    dataset = TavJepaDataset(
        combined,
        config=data_config,
        split="validation",
    )
    assert len(dataset) == 2
    sample = dataset[0]
    assert sample["split"] == "validation"
    assert sample["source_id"].startswith("validation")


def test_missing_media_masks(tmp_path, synthetic_media, data_config):
    manifest = build_manifest(
        tmp_path,
        synthetic_media,
        1,
        missing_media=True,
    )
    dataset = TavJepaDataset(manifest, config=data_config)
    sample = dataset[0]
    assert sample["video_context_valid"] is False
    assert sample["video_future_valid"] is False
    assert sample["audio_context_valid"] is False
    assert sample["audio_future_valid"] is False
    assert sample["video_context_reason"] == "video_file_missing"
    assert sample["audio_context_reason"] == "audio_file_missing"
    assert sample["video_context"].shape == (16, 3, 160, 160)
    assert sample["audio_context_mel"].shape == (80, 200)


def test_av_offset_alignment(
    tmp_path, synthetic_media, offset_video, data_config
):
    record = SampleRecord(
        sample_id="offset_sample",
        source_id="offset_source",
        context_start=2.0,
        context_end=6.0,
        future_start=6.0,
        future_end=7.0,
        video_path=str(offset_video["video"]),
        original_audio_path=str(synthetic_media["audio"]),
        original_media_license="synthetic-test",
        audio_description_license="not_applicable",
        annotation_license="not_applicable",
        training_license_status="approved",
        split="train",
        video_valid=True,
        audio_valid=True,
    )
    manifest_path = tmp_path / "offset_manifest.jsonl"
    write_manifest([record], manifest_path)
    dataset = TavJepaDataset(manifest_path, config=data_config)
    sample = dataset[0]
    assert sample["video_context_valid"] is True
    assert sample["video_future_valid"] is True
    assert sample["audio_context_valid"] is True
    assert sample["audio_future_valid"] is True
    assert float(sample["video_context_timestamps"].min()) >= 2.0
    assert float(sample["video_context_timestamps"].max()) < 6.0
    assert float(sample["video_future_timestamps"].min()) >= 6.0
    assert float(sample["video_future_timestamps"].max()) < 7.0
    assert sample["audio_context_mel"].shape == (80, 200)
    assert sample["audio_future_mel"].shape == (80, 50)


def test_training_license_guard(
    tmp_path, synthetic_media, data_config
):
    approved_manifest = build_manifest(
        tmp_path,
        synthetic_media,
        1,
        source_prefix="guard_approved",
    )
    approved_dataset = TavJepaDataset(approved_manifest, config=data_config)
    assert len(approved_dataset) == 1
    assert approved_dataset[0]["training_eligible"] is True

    def guard_record(sample_id: str, status: str, license_value: str):
        return SampleRecord(
            sample_id=sample_id,
            source_id=f"{sample_id}_source",
            context_start=0.0,
            context_end=4.0,
            future_start=4.0,
            future_end=5.0,
            video_path=str(synthetic_media["video"]),
            original_audio_path=str(synthetic_media["audio"]),
            original_media_license=license_value,
            audio_description_license="not_applicable",
            annotation_license="synthetic-test",
            training_license_status=status,
            split="train",
            video_valid=True,
            audio_valid=True,
        )

    unknown_path = tmp_path / "unknown_license.jsonl"
    write_manifest(
        [guard_record("unknown_license", "approved", "unknown")],
        unknown_path,
    )
    with pytest.raises(ManifestError):
        TavJepaDataset(unknown_path, config=data_config)

    unreviewed_path = tmp_path / "unreviewed_license.jsonl"
    write_manifest(
        [guard_record("unreviewed_license", "unreviewed", "synthetic-test")],
        unreviewed_path,
    )
    with pytest.raises(ManifestError):
        TavJepaDataset(unreviewed_path, config=data_config)

    relaxed = TavJepaDataset(
        unreviewed_path,
        config=data_config,
        require_training_license=False,
    )
    assert len(relaxed) == 1
    assert relaxed[0]["authorization_metadata_complete"] is True
    assert relaxed[0]["training_license_status"] == "unreviewed"
    assert relaxed[0]["training_eligible"] is False
