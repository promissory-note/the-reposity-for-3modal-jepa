from __future__ import annotations

import json

import pytest

from tav_jepa.data.sources.avc import iter_avc_samples
from tav_jepa.data.sources.queryd import iter_queryd_samples
from tav_jepa.data.sources.youcook2 import iter_youcook2_samples


def test_queryd_adapter(tmp_path):
    payload = [
        {
            "source_id": "q1",
            "video_path": "videos/q1.mp4",
            "narration_audio_path": "audio/q1.wav",
            "start": 10.0,
            "description": "a person opens a door",
            "source_url": "https://example.org/q1",
            "original_media_license": "CC-BY-4.0",
            "audio_description_license": "CC-BY-4.0",
            "annotation_license": "CC-BY-4.0",
            "training_license_status": "approved",
            "language": "en",
            "context_text_segments": [
                {"start": 7.0, "end": 8.0, "text": "context", "language": "en"}
            ],
            "future_text_segments": [
                {
                    "start": 10.2,
                    "end": 10.8,
                    "text": "future",
                    "text_type": "future_transcript",
                }
            ],
        }
    ]
    annotation_path = tmp_path / "queryd.json"
    annotation_path.write_text(json.dumps(payload), encoding="utf-8")
    records = list(
        iter_queryd_samples(
            annotation_path,
            media_root=tmp_path,
            split="train",
            original_media_license="CC-BY-4.0",
            audio_description_license="CC-BY-4.0",
            annotation_license="CC-BY-4.0",
        )
    )
    assert len(records) == 1
    record = records[0]
    assert record.source_id == "q1"
    assert record.context_start == pytest.approx(6.0)
    assert record.context_end == pytest.approx(10.0)
    assert record.future_end == pytest.approx(11.0)
    assert record.video_path == str(tmp_path / "videos/q1.mp4")
    assert record.narration_audio_path == str(tmp_path / "audio/q1.wav")
    assert record.audio_role == "narration_audio"
    assert record.extra["queryd_description"] == "a person opens a door"
    assert record.context_text_segments[0].text == "context"
    assert record.future_text_segments[0].text == "future"
    assert record.future_event_caption_valid is False
    assert record.original_media_license == "CC-BY-4.0"
    assert record.annotation_license == "CC-BY-4.0"
    assert record.authorization_metadata_complete is True
    assert record.training_license_status == "approved"
    assert record.training_eligible is True


def test_queryd_does_not_assume_license(tmp_path):
    payload = [
        {
            "source_id": "q_unknown",
            "video_path": "videos/q_unknown.mp4",
            "start": 10.0,
            "language": "en",
        }
    ]
    annotation_path = tmp_path / "queryd_unknown.json"
    annotation_path.write_text(json.dumps(payload), encoding="utf-8")
    records = list(
        iter_queryd_samples(annotation_path, media_root=tmp_path)
    )
    assert len(records) == 1
    record = records[0]
    assert record.original_media_license == "unknown"
    assert record.annotation_license == "unknown"
    assert record.audio_description_license == "not_applicable"
    assert record.authorization_metadata_complete is False
    assert record.training_license_status == "unreviewed"
    assert record.training_eligible is False


def test_queryd_complete_metadata_but_unreviewed(tmp_path):
    payload = [
        {
            "source_id": "q_unreviewed",
            "video_path": "videos/q_unreviewed.mp4",
            "start": 10.0,
            "language": "en",
            "original_media_license": "CC-BY-4.0",
            "annotation_license": "CC-BY-4.0",
        }
    ]
    annotation_path = tmp_path / "queryd_unreviewed.json"
    annotation_path.write_text(json.dumps(payload), encoding="utf-8")
    records = list(
        iter_queryd_samples(annotation_path, media_root=tmp_path)
    )
    assert len(records) == 1
    record = records[0]
    assert record.authorization_metadata_complete is True
    assert record.training_license_status == "unreviewed"
    assert record.training_eligible is False


def test_queryd_skips_early_annotation(tmp_path):
    payload = [
        {
            "source_id": "q1",
            "video_path": "videos/q1.mp4",
            "start": 1.0,
            "language": "en",
        }
    ]
    annotation_path = tmp_path / "queryd.json"
    annotation_path.write_text(json.dumps(payload), encoding="utf-8")
    with pytest.warns(RuntimeWarning):
        records = list(
            iter_queryd_samples(
                annotation_path,
                media_root=tmp_path,
                original_media_license="CC-BY-4.0",
                audio_description_license="CC-BY-4.0",
                annotation_license="CC-BY-4.0",
            )
        )
    assert records == []


def test_youcook2_adapter(tmp_path):
    payload = {
        "database": {
            "video1": {
                "video_path": "videos/video1.mp4",
                "recipe_type": "recipe",
                "source_url": "https://example.org/video1",
                "original_media_license": "CC-BY-4.0",
                "audio_description_license": "CC-BY-4.0",
                "annotation_license": "CC-BY-4.0",
                "training_license_status": "approved",
            "training_license_status": "approved",
            }
        },
        "annotations": {
            "video1": [
                {
                    "segment": ["add", "oil"],
                    "start": 10.0,
                    "end": 12.0,
                    "label": ["add", "oil"],
                }
            ]
        },
    }
    annotation_path = tmp_path / "youcook2.json"
    annotation_path.write_text(json.dumps(payload), encoding="utf-8")
    records = list(
        iter_youcook2_samples(
            annotation_path,
            media_root=tmp_path,
            split="train",
            original_media_license="CC-BY-4.0",
            audio_description_license="CC-BY-4.0",
            annotation_license="CC-BY-4.0",
        )
    )
    assert len(records) == 1
    record = records[0]
    assert record.source_id == "video1"
    assert record.context_start == pytest.approx(6.0)
    assert record.context_end == pytest.approx(10.0)
    assert record.video_path == str(tmp_path / "videos/video1.mp4")
    assert record.original_audio_path == str(tmp_path / "videos/video1.mp4")
    assert record.audio_valid is True
    assert record.extra["youcook2_label"] == "add oil"
    assert record.extra["recipe_type"] == "recipe"
    assert record.future_event_caption_valid is False
    assert record.original_media_license == "CC-BY-4.0"
    assert record.annotation_license == "CC-BY-4.0"
    assert record.authorization_metadata_complete is True
    assert record.training_license_status == "approved"
    assert record.training_eligible is True


def test_youcook2_skips_early_annotation(tmp_path):
    payload = {
        "database": {"video1": {"video_path": "videos/video1.mp4"}},
        "annotations": {
            "video1": [{"segment": ["early"], "start": 1.0, "end": 2.0}]
        },
    }
    annotation_path = tmp_path / "youcook2.json"
    annotation_path.write_text(json.dumps(payload), encoding="utf-8")
    with pytest.warns(RuntimeWarning):
        records = list(
            iter_youcook2_samples(
                annotation_path,
                media_root=tmp_path,
                original_media_license="CC-BY-4.0",
                audio_description_license="CC-BY-4.0",
                annotation_license="CC-BY-4.0",
            )
        )
    assert records == []


def test_avc_adapter_marks_ambiguous_transcript(tmp_path):
    payload = [
        {
            "source_id": "a1",
            "video_path": "videos/a1.mp4",
            "start": 10.0,
            "language": "en",
            "transcript_segments": [
                {"start": 9.5, "end": 10.5, "text": "crossing"}
            ],
            "visual_caption": "a visual caption",
            "embedding": [1.0, 2.0, 3.0],
            "original_media_license": "CC-BY-4.0",
            "audio_description_license": "CC-BY-4.0",
            "annotation_license": "CC-BY-4.0",
            "training_license_status": "approved",
        }
    ]
    annotation_path = tmp_path / "avc.json"
    annotation_path.write_text(json.dumps(payload), encoding="utf-8")
    records = list(
        iter_avc_samples(
            annotation_path,
            media_root=tmp_path,
            split="train",
            original_media_license="CC-BY-4.0",
            audio_description_license="CC-BY-4.0",
            annotation_license="CC-BY-4.0",
        )
    )
    assert len(records) == 1
    record = records[0]
    assert record.source_id == "a1"
    assert record.context_text_segments == []
    assert record.future_text_segments == []
    assert len(record.extra["avc_ambiguous_text_segments"]) == 1
    assert record.extra["avc_visual_caption"] == "a visual caption"
    assert "embedding" not in record.extra
    assert record.future_event_caption_valid is False


def test_avc_adapter_explicit_future_target(tmp_path):
    payload = [
        {
            "source_id": "a2",
            "video_path": "videos/a2.mp4",
            "start": 10.0,
            "language": "en",
            "context_text_segments": [
                {"start": 7.0, "end": 8.0, "text": "context"}
            ],
            "future_text_segments": [
                {
                    "start": 10.2,
                    "end": 10.8,
                    "text": "future",
                    "text_type": "future_transcript",
                }
            ],
            "future_event_caption": "the robot moves left",
            "future_event_caption_valid": True,
            "original_media_license": "CC-BY-4.0",
            "audio_description_license": "CC-BY-4.0",
            "annotation_license": "CC-BY-4.0",
            "training_license_status": "approved",
        }
    ]
    annotation_path = tmp_path / "avc.json"
    annotation_path.write_text(json.dumps(payload), encoding="utf-8")
    records = list(
        iter_avc_samples(
            annotation_path,
            media_root=tmp_path,
            split="train",
            original_media_license="CC-BY-4.0",
            audio_description_license="CC-BY-4.0",
            annotation_license="CC-BY-4.0",
        )
    )
    assert len(records) == 1
    record = records[0]
    assert record.future_event_caption == "the robot moves left"
    assert record.future_event_caption_valid is True
    assert record.future_text_segments[0].text == "future"
