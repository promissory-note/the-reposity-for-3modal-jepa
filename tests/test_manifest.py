from __future__ import annotations

import json
from pathlib import Path

import pytest

from tav_jepa.data.manifest import (
    ManifestError,
    SampleRecord,
    assert_training_eligible,
    load_manifest,
    manifest_stats,
    select_audio_path,
    validate_split_isolation,
    write_manifest,
)
from tav_jepa.data.subtitle_parser import TextSegment


def make_record(**overrides) -> SampleRecord:
    defaults = {
        "sample_id": "s1",
        "source_id": "src1",
        "context_start": 6.0,
        "context_end": 10.0,
        "future_start": 10.0,
        "future_end": 11.0,
        "video_path": "video.mp4",
        "original_audio_path": "audio.wav",
        "context_text_segments": [],
        "context_visual_captions": [],
        "future_text_segments": [],
        "future_visual_captions": [],
        "future_event_caption": None,
        "audio_role": "original_scene_audio",
        "transcript_source": "test",
        "annotation_source": "test",
        "language": "en",
        "text_audio_match_status": "unverified",
        "window_semantics": "half_open",
        "original_media_license": "test-media-license",
        "audio_description_license": "not_applicable",
        "annotation_license": "test-annotation-license",
        "training_license_status": "approved",
        "split": "train",
        "video_valid": True,
        "audio_valid": True,
        "speech_text_valid": False,
        "visual_caption_valid": False,
        "future_transcript_valid": False,
        "future_event_caption_valid": False,
        "extra": {},
    }
    defaults.update(overrides)
    return SampleRecord(**defaults)


def test_valid_record():
    record = make_record()
    record.validate()
    data = record.to_dict()
    assert data["sample_id"] == "s1"
    assert data["context_start"] == pytest.approx(6.0)


def test_record_jsonl_roundtrip(tmp_path):
    record = make_record(
        context_text_segments=[
            TextSegment(start=7.0, end=8.0, text="hello", language="en")
        ],
        future_text_segments=[
            TextSegment(
                start=10.2,
                end=10.8,
                text="future",
                text_type="future_transcript",
            )
        ],
        future_event_caption="a future event",
        speech_text_valid=True,
        future_transcript_valid=True,
        future_event_caption_valid=True,
        extra={"custom": "value"},
    )
    path = tmp_path / "manifest.jsonl"
    written = write_manifest([record], path)
    assert written == 1
    loaded = load_manifest(path)
    assert len(loaded) == 1
    assert loaded[0].to_dict() == record.to_dict()
    assert loaded[0].extra["custom"] == "value"


def test_invalid_context_duration():
    record = make_record(context_start=5.9)
    with pytest.raises(ManifestError):
        record.validate(expected_context_seconds=4.0)


def test_context_segment_leakage_rejected():
    with pytest.raises(ManifestError):
        make_record(
            context_text_segments=[
                TextSegment(start=9.5, end=10.5, text="leak")
            ]
        )


def test_future_segment_before_future_rejected():
    with pytest.raises(ManifestError):
        make_record(
            future_text_segments=[
                TextSegment(
                    start=9.5,
                    end=10.5,
                    text="leak",
                    text_type="future_transcript",
                )
            ]
        )


def test_future_event_caption_valid_requires_text():
    with pytest.raises(ManifestError):
        make_record(
            future_event_caption=None,
            future_event_caption_valid=True,
        )


def test_audio_and_video_valid_require_paths():
    with pytest.raises(ManifestError):
        make_record(video_path=None, video_valid=True)
    with pytest.raises(ManifestError):
        make_record(
            original_audio_path=None,
            narration_audio_path=None,
            audio_valid=True,
        )


def test_split_isolation_detects_leak():
    records = [
        make_record(sample_id="s1", source_id="src1", split="train"),
        make_record(sample_id="s2", source_id="src1", split="test"),
    ]
    with pytest.raises(ManifestError):
        validate_split_isolation(records)


def test_duplicate_sample_id_detected():
    records = [
        make_record(sample_id="s1", source_id="src1"),
        make_record(sample_id="s1", source_id="src2"),
    ]
    with pytest.raises(ManifestError):
        validate_split_isolation(records)


def test_validate_split_isolation_with_generator():
    records = [
        make_record(sample_id="s1", source_id="src1", split="train"),
        make_record(sample_id="s2", source_id="src2", split="validation"),
    ]
    result = validate_split_isolation(record for record in records)
    assert result["samples"] == 2
    assert result["split_counts"]["train"] == 1
    assert result["split_counts"]["validation"] == 1


def test_unknown_fields_go_to_extra():
    data = make_record().to_dict()
    data["custom_field"] = {"value": 3}
    record = SampleRecord.from_dict(data)
    assert record.extra["custom_field"] == {"value": 3}


def test_select_audio_path():
    original = make_record(
        original_audio_path="original.wav",
        narration_audio_path="narration.wav",
        audio_role="original_scene_audio",
    )
    assert select_audio_path(original) == "original.wav"
    narration = make_record(
        original_audio_path="original.wav",
        narration_audio_path="narration.wav",
        audio_role="narration_audio",
    )
    assert select_audio_path(narration) == "narration.wav"
    fallback = make_record(
        original_audio_path=None,
        narration_audio_path="narration.wav",
        audio_role="narration_audio",
    )
    assert select_audio_path(fallback) == "narration.wav"


def test_manifest_stats():
    records = [
        make_record(sample_id="s1", source_id="src1", split="train"),
        make_record(
            sample_id="s2",
            source_id="src2",
            split="validation",
            video_valid=False,
            audio_valid=False,
        ),
    ]
    stats = manifest_stats(records)
    assert stats["samples"] == 2
    assert stats["sources"] == 2
    assert stats["splits"]["train"] == 1
    assert stats["splits"]["validation"] == 1
    assert stats["video_valid"] == 1
    assert stats["audio_valid"] == 1


def test_invalid_jsonl_raises(tmp_path):
    path = tmp_path / "bad.jsonl"
    path.write_text("{not valid json}\n", encoding="utf-8")
    with pytest.raises(ManifestError):
        load_manifest(path)


def test_load_manifest_validates_durations(tmp_path):
    record = make_record(context_start=5.5)
    path = tmp_path / "manifest.jsonl"
    write_manifest([record], path)
    with pytest.raises(ManifestError):
        load_manifest(path)


def test_window_semantics_is_half_open():
    record = make_record()
    assert record.window_semantics == "half_open"
    assert record.to_dict()["window_semantics"] == "half_open"
    data = record.to_dict()
    data["window_semantics"] = "closed"
    with pytest.raises(ManifestError):
        SampleRecord.from_dict(data)


def test_license_separation_and_training_eligibility():
    eligible = make_record()
    assert eligible.original_media_license == "test-media-license"
    assert eligible.audio_description_license == "not_applicable"
    assert eligible.annotation_license == "test-annotation-license"
    assert eligible.authorization_metadata_complete is True
    assert eligible.training_license_status == "approved"
    assert eligible.training_eligible is True
    unreviewed = make_record(training_license_status="unreviewed")
    assert unreviewed.authorization_metadata_complete is True
    assert unreviewed.training_eligible is False
    rejected = make_record(training_license_status="rejected")
    assert rejected.authorization_metadata_complete is True
    assert rejected.training_eligible is False
    permission = make_record(training_license_status="permission_required")
    assert permission.authorization_metadata_complete is True
    assert permission.training_eligible is False
    with pytest.raises(ManifestError):
        assert_training_eligible([permission], split="train")
    permission_stats = manifest_stats([permission])
    assert permission_stats["training_license_permission_required"] == 1
    assert permission_stats["training_license_approved"] == 0
    assert permission_stats["training_eligible"] == 0
    unknown_media = make_record(original_media_license="unknown")
    assert unknown_media.authorization_metadata_complete is False
    assert unknown_media.training_eligible is False
    unknown_annotation = make_record(annotation_license="unknown")
    assert unknown_annotation.authorization_metadata_complete is False
    assert unknown_annotation.training_eligible is False
    narration_unknown = make_record(
        narration_audio_path="narration.wav",
        audio_description_license="unknown",
    )
    assert narration_unknown.authorization_metadata_complete is False
    assert narration_unknown.training_eligible is False
    narration_known = make_record(
        narration_audio_path="narration.wav",
        audio_description_license="CC-BY-4.0",
    )
    assert narration_known.authorization_metadata_complete is True
    assert narration_known.training_eligible is True


def test_legacy_license_migrates_to_media_only():
    data = make_record().to_dict()
    data.pop("original_media_license")
    data.pop("audio_description_license")
    data.pop("annotation_license")
    data["license"] = "legacy-media-license"
    record = SampleRecord.from_dict(data)
    assert record.original_media_license == "legacy-media-license"
    assert record.annotation_license == "unknown"
    assert record.training_eligible is False


def test_assert_training_eligible():
    records = [
        make_record(sample_id="s1", source_id="src1", split="train"),
        make_record(
            sample_id="s2",
            source_id="src2",
            split="train",
            original_media_license="unknown",
        ),
    ]
    with pytest.raises(ManifestError):
        assert_training_eligible(records, split="train")
    assert_training_eligible(records[:1], split="train")


def test_manifest_stats_license_counts():
    records = [
        make_record(sample_id="s1", source_id="src1"),
        make_record(
            sample_id="s2",
            source_id="src2",
            original_media_license="unknown",
            annotation_license="unknown",
        ),
    ]
    records.append(
        make_record(
            sample_id="s3",
            source_id="src3",
            training_license_status="unreviewed",
        )
    )
    stats = manifest_stats(records)
    assert stats["training_eligible"] == 1
    assert stats["authorization_metadata_complete"] == 2
    assert stats["training_license_approved"] == 2
    assert stats["training_license_unreviewed"] == 1
    assert stats["original_media_license_unknown"] == 1
    assert stats["annotation_license_unknown"] == 1


def test_approval_separate_from_metadata():
    record = make_record(training_license_status="unreviewed")
    assert record.authorization_metadata_complete is True
    assert record.training_eligible is False
    with pytest.raises(ManifestError):
        assert_training_eligible([record], split="train")
    approved = make_record(training_license_status="approved")
    assert_training_eligible([approved], split="train")


def test_audio_event_caption_is_not_future_transcript():
    context = TextSegment(
        start=7.0,
        end=8.0,
        text="speech",
        text_type="speech_transcript",
    )
    future = TextSegment(
        start=10.2,
        end=10.8,
        text="( crows cawing )",
        text_type="future_audio_event_caption",
    )
    record = make_record(
        context_text_segments=[context],
        future_text_segments=[future],
        speech_text_valid=True,
        future_transcript_valid=False,
    )
    record.validate()
    assert record.context_text_valid is True
    assert record.future_text_valid is True
    assert record.speech_text_valid is True
    assert record.future_transcript_valid is False
    data = record.to_dict()
    assert data["future_text_segments"][0]["text_type"] == (
        "future_audio_event_caption"
    )
    loaded = SampleRecord.from_dict(data)
    assert loaded.future_text_segments[0].text_type == (
        "future_audio_event_caption"
    )
    assert loaded.future_text_valid is True
    assert loaded.future_transcript_valid is False


def test_generic_future_field_reads_legacy_speech_key():
    data = make_record(
        future_text_segments=[
            TextSegment(
                start=10.2,
                end=10.8,
                text="legacy",
                text_type="future_transcript",
            )
        ],
        future_transcript_valid=True,
    ).to_dict()
    data["future_speech_segments"] = data.pop("future_text_segments")
    data["context_speech_segments"] = data.pop("context_text_segments")
    loaded = SampleRecord.from_dict(data)
    assert loaded.future_text_segments[0].text == "legacy"
    assert loaded.future_text_valid is True
    assert loaded.future_transcript_valid is True


def test_training_eligibility_flags_are_separate():
    text = [TextSegment(start=7.0, end=8.0, text="hello", language="en")]
    future = [
        TextSegment(
            start=10.0,
            end=11.0,
            text="next event",
            text_type="future_transcript",
            language="en",
        )
    ]
    full = make_record(
        context_text_segments=text,
        future_text_segments=future,
        future_event_caption="next event",
        future_event_caption_valid=True,
        speech_text_valid=True,
        future_transcript_valid=True,
    )
    assert full.training_eligible is True
    assert full.video_audio_pretrain_eligible is True
    assert full.text_supervision_available is True
    assert full.triple_modal_training_eligible is True
    assert full.decoder_supervision_eligible is True
    text_only = make_record(
        video_path=None,
        original_audio_path=None,
        video_valid=False,
        audio_valid=False,
        context_text_segments=text,
        future_text_segments=future,
        future_event_caption="next event",
        future_event_caption_valid=True,
        future_transcript_valid=True,
    )
    assert text_only.training_eligible is True
    assert text_only.video_audio_pretrain_eligible is False
    assert text_only.text_supervision_available is True
    assert text_only.triple_modal_training_eligible is False
    assert text_only.decoder_supervision_eligible is True
