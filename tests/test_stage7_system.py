from __future__ import annotations

import json
import subprocess
from pathlib import Path

import pytest

from tav_jepa.config import DATA_CONFIG_PATH, load_config, resolve_path
from tav_jepa.data.text_tokenizer import TextTokenizer
from tav_jepa.inference import (
    MediaAnalysisError,
    MediaInput,
    TavJepaSystem,
)
from tav_jepa.models import JepaCore
from tav_jepa.training import seed_everything


@pytest.fixture(scope="module")
def system_config():
    return load_config(DATA_CONFIG_PATH)


@pytest.fixture(scope="module")
def system_tokenizer(system_config):
    return TextTokenizer(
        resolve_path(system_config["paths"]["tokenizer_model"])
    )


def _system(system_config, system_tokenizer, device):
    seed_everything(int(system_config["project"]["seed"]))
    model = JepaCore(system_config).to(device).eval()
    return TavJepaSystem(
        model=model,
        decoder=None,
        tokenizer=system_tokenizer,
        config=system_config,
        device=device,
    )


def test_text_only_end_to_end_and_multiturn(
    system_config, system_tokenizer, device
):
    system = _system(system_config, system_tokenizer, device)
    observation = system.analyze_media(
        MediaInput(
            transcript="the robot moves forward and opens the door",
            language="en",
        ),
        session_id="text_session",
    )
    assert observation.modalities == ["text"]
    assert observation.session_id == "text_session"
    assert observation.validity["all_outputs_finite"] is True
    assert "context [" in observation.observed_context["window"]
    first = system.ask("接下来会发生什么？")
    assert first.observation_used is True
    assert first.media_session_id == "text_session"
    assert first.external_llm_connected is False
    assert "TAV-JEPA 模型预测" in first.text
    followup = system.ask("你确定吗？")
    assert followup.observation_used is True
    assert len(system.brain.history()) == 4
    assert system.brain.history()[0].media_session_id == "text_session"


def test_audio_only_missing_video(
    system_config, system_tokenizer, synthetic_media, device
):
    system = _system(system_config, system_tokenizer, device)
    observation = system.analyze_media(
        MediaInput(
            audio_path=synthetic_media["audio"],
            context_start=0.0,
        ),
        session_id="audio_session",
    )
    assert "audio" in observation.modalities
    assert "video" not in observation.modalities
    assert observation.validity["audio_context_tokens"] > 0
    response = system.ask("当前音频里有什么？")
    assert response.observation_used is True
    assert response.media_session_id == "audio_session"


def test_video_only_without_valid_audio_stream(
    system_config, system_tokenizer, synthetic_media, device
):
    system = _system(system_config, system_tokenizer, device)
    observation = system.analyze_media(
        MediaInput(
            video_path=synthetic_media["video"],
            context_start=0.0,
        ),
        session_id="video_session",
    )
    assert "video" in observation.modalities
    response = system.ask("当前画面里有什么？")
    assert response.observation_used is True
    assert "TAV-JEPA" in response.text


def test_bad_media_raises_controlled_error(
    system_config, system_tokenizer, tmp_path, device
):
    empty = tmp_path / "empty.mp4"
    empty.write_bytes(b"")
    system = _system(system_config, system_tokenizer, device)
    with pytest.raises(MediaAnalysisError):
        system.analyze_media(
            MediaInput(video_path=empty, context_start=0.0),
            session_id="bad_session",
        )


def test_real_sintel_end_to_end(
    system_config, system_tokenizer, project_root, device
):
    sintel = project_root / "data/raw/Sintel_movie_4K.240p.vp9.webm"
    if not sintel.is_file():
        pytest.skip("Sintel validation media is not available")
    system = _system(system_config, system_tokenizer, device)
    media = MediaInput(
        video_path=sintel,
        context_start=147.55,
        transcript="Shaman: A DANGEROUS QUEST FOR A LONE HUNTER.",
        future_event_caption="( crows cawing )",
        language="en",
    )
    observation = system.analyze_media(media, session_id="sintel_session")
    assert set(observation.modalities) == {"text", "audio", "video"}
    assert observation.validity["all_outputs_finite"] is True
    assert observation.validity["video_context_tokens"] == 16
    assert observation.validity["audio_context_tokens"] == 25
    assert observation.media_sources == [str(sintel)]
    window = observation.metadata["window"]
    assert window["window_semantics"] == "half_open"
    assert window["future_start"] == pytest.approx(151.55)
    assert window["future_end"] == pytest.approx(152.55)
    response = system.ask("接下来会发生什么？")
    assert response.observation_used is True
    assert sintel.name in response.text or str(sintel) in response.text
    assert "不是已经发生的事实" in response.text


def test_unified_cli_text_mode(project_root):
    python = Path(
        "/home/promissory/miniconda3/envs/tav-jepa-c/bin/python"
    )
    if not python.is_file():
        python = Path(__import__("sys").executable)
    completed = subprocess.run(
        [
            str(python),
            str(project_root / "scripts" / "chat.py"),
            "--transcript",
            "the robot moves forward",
            "--question",
            "接下来会发生什么？",
            "--json",
            "--device",
            "cpu",
        ],
        cwd=project_root,
        capture_output=True,
        text=True,
        timeout=300,
    )
    assert completed.returncode == 0, completed.stderr
    payload = json.loads(completed.stdout)
    assert payload["observation"]["session_id"] == "media_session"
    assert payload["response"]["external_llm_connected"] is False
    assert payload["response"]["observation_used"] is True
    assert "TAV-JEPA 模型预测" in payload["response"]["text"]
