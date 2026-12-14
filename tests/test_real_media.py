from __future__ import annotations

from pathlib import Path

import pytest

from tav_jepa.config import load_data_config
from tav_jepa.data.dataset import TavJepaDataset
from tav_jepa.data.manifest import load_manifest

PROJECT_ROOT = Path(__file__).resolve().parents[1]
REAL_MANIFEST = PROJECT_ROOT / "data/processed/stage1_real.jsonl"
REAL_MEDIA = PROJECT_ROOT / "data/raw/BigBuckBunny_320x180.mp4"

pytestmark = pytest.mark.skipif(
    not (REAL_MANIFEST.is_file() and REAL_MEDIA.is_file()),
    reason="legal real-media validation asset is not present",
)


def test_real_media_manifest():
    records = load_manifest(REAL_MANIFEST)
    assert len(records) == 1
    assert records[0].window_semantics == "half_open"
    assert records[0].original_media_license == "CC-BY-3.0"
    assert records[0].audio_description_license == "not_applicable"
    assert records[0].annotation_license == "not_applicable"
    assert records[0].authorization_metadata_complete is True
    assert records[0].training_license_status == "unreviewed"
    assert records[0].training_eligible is False
    assert records[0].video_valid is True
    assert records[0].audio_valid is True


def test_real_media_decodes_without_leakage():
    dataset = TavJepaDataset(REAL_MANIFEST, config=load_data_config())
    assert len(dataset) == 1
    sample = dataset[0]
    assert sample["video_context"].shape == (16, 3, 160, 160)
    assert sample["video_future"].shape == (4, 3, 160, 160)
    assert sample["audio_context_mel"].shape == (80, 200)
    assert sample["audio_future_mel"].shape == (80, 50)
    assert sample["video_context_valid"] is True
    assert sample["video_future_valid"] is True
    assert sample["audio_context_valid"] is True
    assert sample["audio_future_valid"] is True
    assert sample["video_context_coverage"] == pytest.approx(1.0)
    assert sample["video_future_coverage"] == pytest.approx(1.0)
    assert sample["audio_context_coverage"] == pytest.approx(1.0)
    assert sample["audio_future_coverage"] == pytest.approx(1.0)
    assert float(sample["video_context"].mean()) > 0.0
    assert float(sample["audio_context_mel"].abs().mean()) > 0.0
    context_start = sample["window"]["context_start"]
    future_start = sample["window"]["future_start"]
    future_end = sample["window"]["future_end"]
    assert float(sample["video_context_timestamps"].max()) < future_start
    assert float(sample["video_context_timestamps"].min()) >= context_start
    assert float(sample["video_future_timestamps"].min()) >= future_start
    assert float(sample["video_future_timestamps"].max()) < future_end
    assert float(sample["audio_context_frame_times"].max()) < future_start
    assert float(sample["audio_context_frame_times"].min()) >= context_start
    assert float(sample["audio_future_frame_times"].max()) < future_end
