from __future__ import annotations

import pytest
import torch

from tav_jepa.config import resolve_path
from tav_jepa.data.subtitle_parser import TextSegment
from tav_jepa.data.text_tokenizer import (
    LANGUAGE_TO_ID,
    TEXT_TYPE_TO_ID,
    TextTokenizer,
    load_text_tokenizer,
)


def test_tokenizer_train_and_load(small_text_tokenizer):
    tokenizer = small_text_tokenizer
    assert tokenizer.vocab_size > 0
    assert tokenizer.pad_id == 0
    assert tokenizer.unk_id == 1
    loaded = TextTokenizer(tokenizer.model_path)
    assert loaded.vocab_size == tokenizer.vocab_size


def test_encode_segments_shapes_and_metadata(small_text_tokenizer):
    context = TextSegment(
        start=0.5,
        end=1.5,
        text="the robot moves forward",
        text_type="speech_transcript",
        language="en",
    )
    future = TextSegment(
        start=3.2,
        end=3.8,
        text="( crows cawing )",
        text_type="future_audio_event_caption",
        language="en",
    )
    tokenized = small_text_tokenizer.encode_segments(
        [context, future],
        window_start=0.0,
        window_end=4.0,
        max_length=64,
    )
    assert tokenized.input_ids.shape == (64,)
    assert tokenized.attention_mask.shape == (64,)
    assert tokenized.input_ids.dtype == torch.long
    assert tokenized.attention_mask.dtype == torch.bool
    assert tokenized.attention_mask.any()
    assert tokenized.time_values.min() >= 0.0
    assert tokenized.time_values.max() <= 1.0
    valid_types = set(tokenized.type_ids[tokenized.attention_mask].tolist())
    assert TEXT_TYPE_TO_ID["speech_transcript"] in valid_types
    assert TEXT_TYPE_TO_ID["future_audio_event_caption"] in valid_types
    valid_languages = set(
        tokenized.language_ids[tokenized.attention_mask].tolist()
    )
    assert LANGUAGE_TO_ID["en"] in valid_languages
    padding_ids = tokenized.input_ids[~tokenized.attention_mask]
    assert torch.all(padding_ids == small_text_tokenizer.pad_id)
    assert torch.all(tokenized.time_values[~tokenized.attention_mask] == 0.0)


def test_truncation_and_empty_sequence(small_text_tokenizer):
    long_text = "the robot moves forward and the camera pans left " * 40
    tokenized = small_text_tokenizer.encode_text(long_text, max_length=16)
    assert tokenized.input_ids.shape == (16,)
    assert tokenized.attention_mask.all()
    assert int(tokenized.input_ids.max()) < small_text_tokenizer.vocab_size
    empty = small_text_tokenizer.encode_segments(
        [], window_start=0.0, window_end=1.0, max_length=16
    )
    assert not empty.attention_mask.any()
    assert torch.all(empty.input_ids == small_text_tokenizer.pad_id)
    assert torch.all(empty.type_ids == 0)
    assert torch.all(empty.language_ids == 0)
    assert torch.all(empty.time_values == 0.0)


def test_encode_batch(small_text_tokenizer):
    first = [
        TextSegment(
            start=0.0,
            end=1.0,
            text="a person opens the door",
            language="en",
        )
    ]
    second = [
        TextSegment(
            start=2.0,
            end=2.5,
            text="the camera pans left",
            language="en",
            text_type="visual_caption",
        )
    ]
    batch = small_text_tokenizer.encode_batch(
        [first, second],
        windows=[(0.0, 4.0), (2.0, 3.0)],
        max_length=32,
    )
    assert batch.batch_size == 2
    assert batch.sequence_length == 32
    assert batch.input_ids.shape == (2, 32)
    assert batch.attention_mask.shape == (2, 32)
    assert batch.type_ids.shape == (2, 32)
    assert batch.language_ids.shape == (2, 32)
    assert batch.time_values.shape == (2, 32)
    moved = batch.to("cpu")
    assert moved.input_ids.device.type == "cpu"


def test_language_and_type_ids(small_text_tokenizer):
    assert small_text_tokenizer.language_id("EN") == LANGUAGE_TO_ID["en"]
    assert small_text_tokenizer.language_id(None) == 0
    assert small_text_tokenizer.language_id("xx-custom") == LANGUAGE_TO_ID["other"]
    assert (
        small_text_tokenizer.text_type_id("future_audio_event_caption")
        == TEXT_TYPE_TO_ID["future_audio_event_caption"]
    )
    assert small_text_tokenizer.text_type_id("unknown-type") == 0


def test_config_tokenizer_loads(data_config):
    path = resolve_path(data_config["paths"]["tokenizer_model"])
    if not path.is_file():
        pytest.skip("local Stage 2 smoke tokenizer is not present")
    tokenizer = load_text_tokenizer(data_config)
    assert tokenizer.vocab_size > 0
    encoded = tokenizer.encode_text(
        "the robot moves forward", max_length=16
    )
    assert encoded.attention_mask.any()
    assert encoded.input_ids.shape == (16,)
