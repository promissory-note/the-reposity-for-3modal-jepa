from __future__ import annotations

import importlib.util

import torch

from tav_jepa.config import load_config
from tav_jepa.conversation import (
    ConversationBrain,
    ConversationContextManager,
    JepaAdapter,
    JepaObservation,
    Message,
    StoredJepaProvider,
    parse_intent,
)
from tav_jepa.data.subtitle_parser import TextSegment
from tav_jepa.models import JepaCore


def _observation(session_id="session_a") -> JepaObservation:
    return JepaObservation(
        session_id=session_id,
        modalities=["text", "audio", "video"],
        media_sources=["media/example.mp4", "annotation/example.srt"],
        observed_context={
            "transcript": "the robot moves forward",
            "context_seconds": 4.0,
        },
        predicted_events={
            "text": ["crows cawing"],
            "audio": ["a door closes"],
            "video": ["the camera pans left"],
        },
        latent_summary={"audio_predicted_shared_norm": 3.2},
        validity={"audio_context_tokens": 25, "outputs_finite": True},
        uncertainties={"persistence_total": 1.5},
        prediction_source="jepa_predictor+decoder",
        decoder_attached=True,
    )


def _text_bundle(tokenizer, window, text, text_type, device):
    tokenized = tokenizer.encode_batch(
        [
            [
                TextSegment(
                    start=window[0] + 0.1,
                    end=window[0] + 0.6,
                    text=text,
                    text_type=text_type,
                    language="en",
                )
            ]
        ],
        windows=[window],
        max_length=96,
    ).to(device)
    return {
        "input_ids": tokenized.input_ids,
        "attention_mask": tokenized.attention_mask,
        "type_ids": tokenized.type_ids,
        "language_ids": tokenized.language_ids,
        "time_values": tokenized.time_values,
    }


def test_context_manager_truncation_save_load_and_clear(tmp_path):
    manager = ConversationContextManager(max_messages=4, max_characters=1000)
    for index in range(6):
        manager.add_message(
            Message(role="user", content=f"message {index}")
        )
    assert len(manager.messages) == 4
    manager.attach_media(
        "session_a",
        ["video.mp4", "subtitle.srt"],
        metadata={"license": "test"},
    )
    assert manager.active_session().session_id == "session_a"
    path = manager.save(tmp_path / "conversation.json")
    loaded = ConversationContextManager.load(path)
    assert len(loaded.messages) == 4
    assert loaded.active_session_id == "session_a"
    assert loaded.active_session().referenced_media == [
        "video.mp4",
        "subtitle.srt",
    ]
    loaded.clear()
    assert loaded.messages == []
    assert loaded.media_sessions == {}
    assert loaded.active_session_id is None


def test_intent_parser_and_modalities():
    assert parse_intent("请清空当前对话").intent == "clear"
    assert parse_intent("你有哪些能力？").intent == "capabilities"
    parsed = parse_intent("接下来音频会发生什么？")
    assert parsed.intent == "future"
    assert parsed.requested_modalities == ["audio"]
    parsed_video = parse_intent("当前画面里有什么")
    assert parsed_video.intent == "current"
    assert parsed_video.requested_modalities == ["video"]
    assert parse_intent("总结一下").intent == "summary"


def test_template_fallback_without_media_is_honest():
    brain = ConversationBrain()
    response = brain.ask("接下来会发生什么？")
    assert response.backend == "template_fallback"
    assert response.external_llm_connected is False
    assert "离线模板" in response.text
    assert "外部语言模型未连接" in response.text
    assert "没有可用的媒体观测" in response.text
    assert len(brain.history()) == 2
    capabilities = brain.capabilities()
    assert capabilities["external_llm_connected"] is False
    assert capabilities["conversation_backend"] == "template_fallback"


def test_external_llm_backend_is_removed():
    assert importlib.util.find_spec("tav_jepa.conversation.external_api") is None
    brain = ConversationBrain()
    assert brain.backend.name == "template_fallback"
    assert not hasattr(brain, "external_backend")
    assert brain.capabilities()["external_llm_connected"] is False


def test_jepa_adapter_real_model_and_conversation_observation(device, small_text_tokenizer):
    config = load_config()
    model = JepaCore(config).to(device).eval()
    adapter = JepaAdapter(model, device=device)
    context = {
        "text": _text_bundle(
            small_text_tokenizer,
            (0.0, 4.0),
            "the robot moves forward",
            "speech_transcript",
            device,
        )
    }
    future = {
        "text": _text_bundle(
            small_text_tokenizer,
            (4.0, 5.0),
            "crows cawing",
            "future_audio_event_caption",
            device,
        )
    }
    observation = adapter.analyze(
        context,
        future,
        session_id="real_session",
        media_sources=["synthetic_video.avi", "synthetic_audio.wav"],
        observed_context={"transcript": "the robot moves forward"},
    )
    assert observation.session_id == "real_session"
    assert observation.modalities == ["text"]
    assert observation.decoder_attached is False
    assert observation.prediction_source == "jepa_predictor_latent_only"
    assert observation.validity["all_outputs_finite"] is True
    assert observation.latent_summary["text_predicted_shared_norm"] > 0
    provider = StoredJepaProvider()
    provider.store(observation)
    brain = ConversationBrain(provider=provider)
    brain.attach_media(
        "real_session",
        ["synthetic_video.avi", "synthetic_audio.wav"],
    )
    response = brain.ask("接下来会发生什么？")
    assert response.observation_used is True
    assert response.backend == "template_fallback"
    assert response.external_llm_connected is False
    assert "TAV-JEPA 模型预测" in response.text
    assert "不是已经发生的事实" in response.text
    assert "synthetic_video.avi" in response.text
    assert response.sources == [
        "synthetic_video.avi",
        "synthetic_audio.wav",
    ]


def test_multiturn_followup_and_modality_filtering():
    provider = StoredJepaProvider()
    provider.store(_observation())
    brain = ConversationBrain(provider=provider)
    brain.attach_media(
        "session_a", ["media/example.mp4", "annotation/example.srt"]
    )
    first = brain.ask("接下来会发生什么？")
    assert first.observation_used is True
    assert "a door closes" in first.text
    assert "the camera pans left" in first.text
    second = brain.ask("音频接下来会怎样？")
    assert second.intent == "future"
    assert second.requested_modalities == ["audio"]
    assert second.media_session_id == "session_a"
    assert "a door closes" in second.text
    assert "the camera pans left" not in second.text
    history = brain.history()
    assert len(history) == 4
    assert history[0].role == "user"
    assert history[1].role == "assistant"
    assert history[0].referenced_media == [
        "media/example.mp4",
        "annotation/example.srt",
    ]
    assert history[1].source == "template_fallback"
    cleared = brain.ask("清空当前会话")
    assert cleared.intent == "clear"
    assert brain.history() == []
    assert brain.context.media_sessions == {}
