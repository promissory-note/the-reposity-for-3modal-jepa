from __future__ import annotations

import csv
import json
import zipfile
from pathlib import Path

import pytest
import torch
from torch.utils.data import Subset

from tav_jepa.config import DATA_CONFIG_PATH, load_config, resolve_path
from tav_jepa.data.dataset import TavJepaDataset, make_dataloader
from tav_jepa.data.sources.perception_test import (
    build_perception_test_sample_records,
    write_perception_test_sample_manifest,
)
from tav_jepa.data.audio_processor import compute_log_mel, decode_audio_window, probe_audio
from tav_jepa.data.text_tokenizer import TextTokenizer
from tav_jepa.data.video_processor import decode_video_window, probe_video
from tav_jepa.training.batch import prepare_batch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SAMPLE_ROOT = PROJECT_ROOT / "data/raw/perception_test_sample/extracted"
ANNOTATIONS = SAMPLE_ROOT / "annotations/sample.json"
VIDEOS = SAMPLE_ROOT / "videos/videos"
AUDIOS = SAMPLE_ROOT / "audios/audios"
ARCHIVES = {
    "sample_videos.zip": 225370639,
    "sample_audios.zip": 87980282,
    "sample_annotations.zip": 2305618,
}


def _require_sample():
    if not ANNOTATIONS.is_file():
        pytest.skip("Perception Test sample is not present")
    if not VIDEOS.is_dir() or not AUDIOS.is_dir():
        pytest.skip("Perception Test sample media is not extracted")


@pytest.fixture(scope="module")
def stage9_config():
    return load_config(DATA_CONFIG_PATH)


@pytest.fixture(scope="module")
def annotations():
    _require_sample()
    return json.loads(ANNOTATIONS.read_text(encoding="utf-8"))


@pytest.fixture(scope="module")
def tokenizer(stage9_config):
    path = resolve_path(stage9_config["paths"]["tokenizer_model"])
    if not path.is_file():
        pytest.skip("Stage 2 tokenizer is not available")
    return TextTokenizer(path)


@pytest.fixture(scope="module")
def records(stage9_config):
    _require_sample()
    return build_perception_test_sample_records(
        ANNOTATIONS,
        VIDEOS,
        AUDIOS,
        context_seconds=float(stage9_config["data"]["context_seconds"]),
        future_seconds=float(stage9_config["data"]["future_seconds"]),
        future_bin_seconds=float(stage9_config["data"]["future_bin_seconds"]),
        stride_seconds=1.0,
    )


@pytest.fixture(scope="module")
def manifest(tmp_path_factory, records):
    path = tmp_path_factory.mktemp("stage9") / "perception_test_windows.jsonl"
    return write_perception_test_sample_manifest(records, path)


@pytest.fixture(scope="module")
def coverage_rows():
    path = PROJECT_ROOT / "STAGE9_MODALITY_COVERAGE.csv"
    if not path.is_file():
        pytest.skip("Stage 9 coverage CSV has not been generated")
    with path.open("r", encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def test_official_sample_files_and_zip_integrity():
    _require_sample()
    zips = PROJECT_ROOT / "data/raw/perception_test_sample/zips"
    for name, expected in ARCHIVES.items():
        path = zips / name
        assert path.is_file(), name
        assert path.stat().st_size == expected, name
        with zipfile.ZipFile(path) as archive:
            assert archive.testzip() is None, name
    assert len(list(VIDEOS.glob("*.mp4"))) == 8
    assert len(list(AUDIOS.glob("*.wav"))) == 8


def test_annotation_types_and_video_association(annotations):
    assert len(annotations) == 8
    total_action = 0
    total_sound = 0
    total_mc = 0
    total_grounded = 0
    for video_id, annotation in annotations.items():
        assert annotation["metadata"]["video_id"] == video_id
        assert (VIDEOS / f"{video_id}.mp4").is_file()
        assert (AUDIOS / f"{video_id}.wav").is_file()
        assert not any(
            "speech_transcript" in json.dumps(item)
            for item in annotation.get("mc_question") or []
        )
        action = annotation.get("action_localisation") or []
        sound = annotation.get("sound_localisation") or []
        mc = annotation.get("mc_question") or []
        grounded = annotation.get("grounded_question") or []
        total_action += len(action)
        total_sound += len(sound)
        total_mc += len(mc)
        total_grounded += len(grounded)
        for event in action + sound:
            assert len(event["timestamps"]) == 2
            start, end = event["timestamps"]
            assert 0 <= start < end
            assert end / 1_000_000.0 <= annotation["metadata"]["num_frames"] / max(
                1.0, annotation["metadata"]["frame_rate"]
            ) + 0.2
        for question in mc:
            assert "question" in question and "options" in question
            assert 0 <= int(question["answer_id"]) < len(question["options"])
            assert "timestamps" not in question
        for question in grounded:
            assert "question" in question
            assert "answers" in question
            assert "timestamps" not in question
        assert annotation.get("future_event_caption") is None
    assert (total_action, total_sound, total_mc, total_grounded) == (
        71,
        20,
        36,
        1,
    )


def test_modality_coverage_and_av_alignment(coverage_rows):
    assert len(coverage_rows) == 8
    for row in coverage_rows:
        assert row["mp4_present"] == "True"
        assert row["wav_present"] == "True"
        assert row["annotation_video_id_match"] == "True"
        assert row["mp4_audio_stream"] == "True"
        assert row["wav_rate"] == "48000"
        assert row["wav_channels"] == "2"
        assert row["has_speech_transcript"] == "False"
        assert row["has_future_event_caption"] == "False"
        assert float(row["av_zero_lag_correlation"]) > 0.99
        assert abs(float(row["av_best_lag_ms"])) <= 1.0
        assert float(row["mp4_video_start_s"]) == pytest.approx(0.0)
        assert float(row["mp4_audio_start_s"]) == pytest.approx(0.0)
    assert sum(int(row["action_localisation_segments"]) for row in coverage_rows) == 71
    assert sum(int(row["sound_localisation_segments"]) for row in coverage_rows) == 20
    assert sum(int(row["mc_questions"]) for row in coverage_rows) == 36
    assert sum(int(row["grounded_questions"]) for row in coverage_rows) == 1


def test_manifest_windows_and_future_bins(records, manifest):
    assert len(records) == 220
    assert len({record.source_id for record in records}) == 8
    assert {record.split for record in records} == {"train", "validation"}
    assert len(list(manifest.read_text().splitlines())) == 220
    for record in records:
        assert record.context_end == pytest.approx(record.future_start)
        assert record.future_end - record.context_end == pytest.approx(1.0)
        assert record.context_end - record.context_start == pytest.approx(4.0)
        assert record.context_text_valid is False
        assert record.future_text_valid is False
        assert record.speech_text_valid is False
        assert record.future_transcript_valid is False
        assert record.future_event_caption_valid is False
        info = record.extra["perception_test"]
        assert len(info["future_action_bin_labels"]) == 4
        assert len(info["future_sound_bin_labels"]) == 4
        assert all(
            isinstance(values, list)
            for values in info["future_action_bin_labels"]
            + info["future_sound_bin_labels"]
        )


def test_dataset_dataloader_and_batch_shapes(
    stage9_config, tokenizer, manifest
):
    dataset = TavJepaDataset(
        manifest,
        config=stage9_config,
        split="train",
        max_samples=2,
        require_training_license=True,
    )
    assert len(dataset) == 2
    loader = make_dataloader(dataset, batch_size=2, shuffle=False)
    raw = next(iter(loader))
    device = torch.device("cpu")
    prepared = prepare_batch(raw, tokenizer, device, stage9_config)
    assert prepared["context"]["text"]["input_ids"].shape == (2, 96)
    assert prepared["future"]["text"]["input_ids"].shape == (2, 96)
    assert not prepared["context"]["text"]["attention_mask"].any()
    assert not prepared["future"]["text"]["attention_mask"].any()
    assert prepared["context"]["audio"]["mel"].shape == (2, 80, 200)
    assert prepared["future"]["audio"]["mel"].shape == (2, 80, 50)
    assert prepared["context"]["video"]["frames"].shape == (2, 16, 3, 160, 160)
    assert prepared["future"]["video"]["frames"].shape == (2, 4, 3, 160, 160)
    assert prepared["context"]["audio"]["attention_mask"].all()
    assert prepared["future"]["audio"]["attention_mask"].all()
    assert prepared["context"]["video"]["attention_mask"].all()
    assert prepared["future"]["video"]["attention_mask"].all()
    assert not prepared["caption"]["valid"].any()
    assert not prepared["caption"]["label_mask"].any()
    assert prepared["training_eligible"].all()
    assert prepared["future"]["text"]["input_ids"].eq(0).all()
    assert "future_event_caption" not in prepared
    assert "accuracy" not in prepared


def test_missing_audio_modality_mask(stage9_config, tokenizer, records, tmp_path):
    record = records[0].to_dict()
    record["sample_id"] = "pt_missing_audio"
    record["original_audio_path"] = None
    record["audio_valid"] = False
    record["audio_description_license"] = "not_applicable"
    manifest = tmp_path / "missing_audio.jsonl"
    manifest.write_text(json.dumps(record) + "\n", encoding="utf-8")
    dataset = TavJepaDataset(
        manifest,
        config=stage9_config,
        split="train",
        max_samples=1,
        require_training_license=True,
    )
    loader = make_dataloader(dataset, batch_size=1, shuffle=False)
    raw = next(iter(loader))
    prepared = prepare_batch(raw, tokenizer, torch.device("cpu"), stage9_config)
    assert not prepared["context"]["audio"]["attention_mask"].any()
    assert not prepared["future"]["audio"]["attention_mask"].any()
    assert prepared["context"]["video"]["attention_mask"].all()
    assert prepared["future"]["video"]["attention_mask"].all()
    assert not prepared["caption"]["valid"].any()


def test_future_label_isolation_for_qa_and_event_labels(
    stage9_config, tokenizer, records
):
    info = records[0].extra["perception_test"]
    qa_text = json.dumps(
        [item.get("question") for item in info["mc_questions"]],
        ensure_ascii=False,
    )
    assert qa_text
    assert records[0].context_text_valid is False
    assert records[0].future_text_valid is False
    assert records[0].future_event_caption is None
    assert info["has_speech_transcript"] is False
    assert info["has_future_event_caption"] is False
    assert all(
        not values
        for values in records[0].future_text_segments
    )
    assert records[0].extra["perception_test"]["source_note"].startswith(
        "labels and QA are metadata"
    )


def test_wav_decode_resample_and_log_mel():
    _require_sample()
    wav = sorted(AUDIOS.glob("*.wav"))[0]
    info = probe_audio(wav)
    assert info.sample_rate == 48000
    assert info.channels == 2
    decoded = decode_audio_window(
        wav, 0.0, 4.0, sample_rate=16000, seek_preroll_seconds=0.0
    )
    assert decoded.sample_rate == 16000
    assert decoded.valid is True
    assert len(decoded.samples) == 64000
    mel = compute_log_mel(decoded)
    assert mel.valid is True
    assert mel.mel.shape[0] == 80
    assert mel.mel.shape[1] in {199, 200}
    assert torch.isfinite(torch.from_numpy(mel.mel)).all()


def test_future_bin_label_mapping(records):
    record = next(
        item
        for item in records
        if item.extra["perception_test"]["future_action_events"]
    )
    info = record.extra["perception_test"]
    assert len(info["future_action_bin_labels"]) == 4
    assert any(
        label
        for labels in info["future_action_bin_labels"]
        for label in labels
    )
    assert all(
        label
        for labels in info["future_action_bin_labels"]
        for label in labels
    )
    assert all(
        event["start_s"] < record.future_end
        and event["end_s"] > record.future_start
        for event in info["future_action_events"]
    )


def test_each_sample_video_decodes_through_dataset(stage9_config, tokenizer, manifest):
    dataset = TavJepaDataset(
        manifest,
        config=stage9_config,
        split=None,
        require_training_license=True,
    )
    seen = set()
    indices = []
    for index, record in enumerate(dataset.records):
        if record.source_id in seen:
            continue
        seen.add(record.source_id)
        indices.append(index)
    assert len(indices) == 8
    subset = Subset(dataset, indices)
    loader = make_dataloader(subset, batch_size=8, shuffle=False)
    raw = next(iter(loader))
    prepared = prepare_batch(raw, tokenizer, torch.device("cpu"), stage9_config)
    assert prepared["context"]["audio"]["attention_mask"].all()
    assert prepared["future"]["audio"]["attention_mask"].all()
    assert prepared["context"]["video"]["attention_mask"].all()
    assert prepared["future"]["video"]["attention_mask"].all()
    assert prepared["context"]["video"]["frames"].shape == (8, 16, 3, 160, 160)
    assert prepared["future"]["video"]["frames"].shape == (8, 4, 3, 160, 160)
    assert not prepared["context"]["text"]["attention_mask"].any()


def test_aspect_preserving_letterbox_geometry():
    _require_sample()
    for name, expected_source in (
        ("video_10993.mp4", (1920, 1080)),
        ("video_874.mp4", (1280, 720)),
    ):
        path = VIDEOS / name
        info = probe_video(path)
        assert info.width == expected_source[0]
        assert info.height == expected_source[1]
        assert info.rotation_degrees == 0
        assert info.display_aspect_ratio == "16/9"
        window = decode_video_window(
            path,
            0.0,
            min(4.0, info.duration),
            fps=4.0,
            width=160,
            height=160,
            mode="context",
        )
        assert window.frames.shape == (16, 160, 160, 3)
        assert window.rotation_degrees == 0
        assert window.source_width == expected_source[0]
        assert window.source_height == expected_source[1]
        assert window.display_width == 160
        assert window.display_height == 90
        assert window.content_bbox == (0, 35, 160, 90)
        assert window.letterboxed is True
        assert window.content_bbox[2] / window.content_bbox[3] == pytest.approx(
            expected_source[0] / expected_source[1], abs=0.02
        )
        assert window.frames[0, :35].max() == 0
        assert window.frames[0, 125:].max() == 0


def test_training_eligibility_split_for_perception_sample(records):
    for record in records:
        assert record.training_eligible is True
        assert record.video_audio_pretrain_eligible is True
        assert record.text_supervision_available is False
        assert record.triple_modal_training_eligible is False
        assert record.decoder_supervision_eligible is False
        data = record.to_dict()
        assert data["video_audio_pretrain_eligible"] is True
        assert data["text_supervision_available"] is False
        assert data["triple_modal_training_eligible"] is False
        assert data["decoder_supervision_eligible"] is False


def test_window_overlap_and_source_isolation(records):
    assert len(records) == 220
    by_source = {}
    split_by_source = {}
    for record in records:
        by_source.setdefault(record.source_id, []).append(record)
        split_by_source.setdefault(record.source_id, set()).add(record.split)
    assert len(by_source) == 8
    assert all(len(splits) == 1 for splits in split_by_source.values())
    assert sum(1 for values in by_source.values() if values[0].split == "train") == 4
    assert sum(1 for values in by_source.values() if values[0].split == "validation") == 4
    for values in by_source.values():
        values = sorted(values, key=lambda record: record.context_end)
        context_starts = [record.context_start for record in values]
        for previous, current in zip(context_starts, context_starts[1:]):
            assert current - previous == pytest.approx(1.0)
        assert max(record.context_end for record in values) - min(
            record.context_start for record in values
        ) > 0
    adjacent_overlap = (4.0 - 1.0) / 4.0
    whole_window_overlap = (5.0 - 1.0) / 5.0
    assert adjacent_overlap == pytest.approx(0.75)
    assert whole_window_overlap == pytest.approx(0.8)


def test_last_window_and_250ms_bin_boundaries(records, coverage_rows):
    coverage = {row["video_id"]: row for row in coverage_rows}
    for source_id in {record.source_id for record in records}:
        values = sorted(
            [r for r in records if r.source_id == source_id],
            key=lambda record: record.context_end,
        )
        last = values[-1]
        row = coverage[source_id]
        media_limit = min(
            float(row["mp4_video_duration_s"]),
            float(row["mp4_audio_duration_s"]),
            float(row["wav_duration_s"]),
        )
        assert last.future_end <= media_limit + 1e-6
        assert last.future_end - last.future_start == pytest.approx(1.0)
        bins = last.extra["perception_test"]["future_action_bin_labels"]
        assert len(bins) == 4
        assert last.future_start + 4 * 0.25 == pytest.approx(last.future_end)


def test_missing_video_modality_mask(stage9_config, tokenizer, records, tmp_path):
    record = records[0].to_dict()
    record["sample_id"] = "pt_missing_video"
    record["video_path"] = None
    record["video_valid"] = False
    manifest = tmp_path / "missing_video.jsonl"
    manifest.write_text(json.dumps(record) + "\n", encoding="utf-8")
    dataset = TavJepaDataset(
        manifest,
        config=stage9_config,
        split="train",
        max_samples=1,
        require_training_license=True,
    )
    loader = make_dataloader(dataset, batch_size=1, shuffle=False)
    raw = next(iter(loader))
    prepared = prepare_batch(raw, tokenizer, torch.device("cpu"), stage9_config)
    assert not prepared["context"]["video"]["attention_mask"].any()
    assert not prepared["future"]["video"]["attention_mask"].any()
    assert prepared["context"]["audio"]["attention_mask"].all()
    assert prepared["future"]["audio"]["attention_mask"].all()
    assert not prepared["video_audio_pretrain_eligible"].any()
    assert not prepared["triple_modal_training_eligible"].any()
