from __future__ import annotations

from pathlib import Path

import pytest
import torch

from tav_jepa.config import load_data_config, resolve_path
from tav_jepa.data.dataset import TavJepaDataset
from tav_jepa.models import AudioEncoder, TextEncoder, VideoEncoder

PROJECT_ROOT = Path(__file__).resolve().parents[1]
REAL_MANIFEST = PROJECT_ROOT / "data/processed/stage1_real_three_modality.jsonl"
REAL_MEDIA = PROJECT_ROOT / "data/raw/Sintel_movie_4K.240p.vp9.webm"

pytestmark = pytest.mark.skipif(
    not (REAL_MANIFEST.is_file() and REAL_MEDIA.is_file()),
    reason="legal real three-modality validation asset is not present",
)


def test_encoders_on_real_stage1_sample(device, small_text_tokenizer):
    config = load_data_config()
    dataset = TavJepaDataset(
        REAL_MANIFEST,
        config=config,
        require_training_license=False,
    )
    sample = dataset[0]
    text_batch = small_text_tokenizer.encode_batch(
        [
            sample["context_text_segments"] + sample["future_text_segments"],
        ],
        windows=[
            (
                sample["window"]["context_start"],
                sample["window"]["future_end"],
            )
        ],
        max_length=96,
    ).to(device)
    text_encoder = TextEncoder.from_config(config).to(device).eval()
    audio_encoder = AudioEncoder.from_config(config).to(device).eval()
    video_encoder = VideoEncoder.from_config(config).to(device).eval()
    with torch.no_grad():
        text_output = text_encoder(
            text_batch.input_ids,
            text_batch.attention_mask,
            text_batch.type_ids,
            text_batch.language_ids,
            text_batch.time_values,
        )
        audio_context_output = audio_encoder(
            sample["audio_context_mel"].unsqueeze(0).to(device)
        )
        audio_future_output = audio_encoder(
            sample["audio_future_mel"].unsqueeze(0).to(device)
        )
        video_context_output = video_encoder(
            sample["video_context"].unsqueeze(0).to(device)
        )
        video_future_output = video_encoder(
            sample["video_future"].unsqueeze(0).to(device)
        )
    outputs = [
        text_output,
        audio_context_output,
        audio_future_output,
        video_context_output,
        video_future_output,
    ]
    for output in outputs:
        assert output.hidden_states.shape[0] == 1
        assert output.hidden_states.shape[-1] == 128
        assert torch.isfinite(output.hidden_states).all()
    assert text_output.hidden_states.shape == (1, 96, 128)
    assert audio_context_output.hidden_states.shape == (1, 25, 128)
    assert audio_future_output.hidden_states.shape == (1, 7, 128)
    assert video_context_output.hidden_states.shape == (1, 16, 128)
    assert video_future_output.hidden_states.shape == (1, 4, 128)
    assert text_output.token_mask.any()
