from __future__ import annotations

import json

import pytest

from tav_jepa.data.subtitle_parser import (
    SubtitleParseError,
    TextSegment,
    WordTimestamp,
    parse_json_subtitles,
    parse_srt,
    parse_subtitle_file,
    parse_timestamp,
    parse_vtt,
    segments_overlapping_window,
    split_segment_at,
)


def test_parse_timestamp_formats():
    assert parse_timestamp("00:01:02,500") == pytest.approx(62.5)
    assert parse_timestamp("01:02.500") == pytest.approx(62.5)
    assert parse_timestamp("62.5") == pytest.approx(62.5)
    assert parse_timestamp("00:00:00.000") == pytest.approx(0.0)
    assert parse_timestamp(3.25) == pytest.approx(3.25)


def test_parse_timestamp_invalid():
    with pytest.raises(SubtitleParseError):
        parse_timestamp("00:99:00,000")
    with pytest.raises(SubtitleParseError):
        parse_timestamp("abc")
    with pytest.raises(SubtitleParseError):
        parse_timestamp(-1)
    with pytest.raises(SubtitleParseError):
        parse_timestamp("00:00:01,000:extra")


def test_parse_srt_multiline_and_tags():
    text = (
        "1\n"
        "00:00:01,000 --> 00:00:02,500\n"
        "Hello <i>world</i>\n"
        "\n"
        "2\n"
        "00:00:03,000 --> 00:00:04,000\n"
        "Second\n"
        "line\n"
    )
    segments = parse_srt(text, language="en", source="human_subtitle")
    assert len(segments) == 2
    assert segments[0].start == pytest.approx(1.0)
    assert segments[0].end == pytest.approx(2.5)
    assert segments[0].text == "Hello world"
    assert segments[0].language == "en"
    assert segments[0].source == "human_subtitle"
    assert segments[0].text_type == "speech_transcript"
    assert segments[1].text == "Second line"


def test_parse_vtt_with_settings_and_notes():
    text = (
        "WEBVTT\n\n"
        "NOTE this is a comment\n\n"
        "cue-1\n"
        "00:01.000 --> 00:02.000 align:start position:0%\n"
        "Hi there\n\n"
        "00:03.000 --> 00:04.000\n"
        "Second cue\n"
    )
    segments = parse_vtt(text)
    assert len(segments) == 2
    assert segments[0].start == pytest.approx(1.0)
    assert segments[0].end == pytest.approx(2.0)
    assert segments[0].text == "Hi there"
    assert segments[1].text == "Second cue"


def test_parse_json_subtitles():
    payload = {
        "segments": [
            {
                "start": "00:01.000",
                "end": "00:02.000",
                "text": "Json",
                "language": "en",
                "source": "annotation",
                "confidence": 0.9,
            },
            {
                "start": 2.0,
                "end": 3.0,
                "text": "Second",
                "text_type": "visual_caption",
            },
        ]
    }
    segments = parse_json_subtitles(payload)
    assert len(segments) == 2
    assert segments[0].text == "Json"
    assert segments[0].confidence == pytest.approx(0.9)
    assert segments[1].text_type == "visual_caption"


def test_parse_subtitle_files(tmp_path):
    srt_path = tmp_path / "sample.srt"
    srt_path.write_text(
        "1\n00:00:01,000 --> 00:00:02,000\nHello\n", encoding="utf-8"
    )
    vtt_path = tmp_path / "sample.vtt"
    vtt_path.write_text(
        "WEBVTT\n\n00:01.000 --> 00:02.000\nHello\n", encoding="utf-8"
    )
    json_path = tmp_path / "sample.json"
    json_path.write_text(
        json.dumps(
            [{"start": 1.0, "end": 2.0, "text": "Hello", "language": "en"}]
        ),
        encoding="utf-8",
    )
    jsonl_path = tmp_path / "sample.jsonl"
    jsonl_path.write_text(
        "\n".join(
            [
                json.dumps({"start": 1.0, "end": 2.0, "text": "One"}),
                json.dumps({"start": 3.0, "end": 4.0, "text": "Two"}),
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    assert parse_subtitle_file(srt_path)[0].text == "Hello"
    assert parse_subtitle_file(vtt_path)[0].text == "Hello"
    assert parse_subtitle_file(json_path)[0].language == "en"
    assert len(parse_subtitle_file(jsonl_path)) == 2


def test_text_segment_validation():
    with pytest.raises(SubtitleParseError):
        TextSegment(start=1.0, end=2.0, text="", validity_mask=True)
    with pytest.raises(SubtitleParseError):
        TextSegment(start=2.0, end=1.0, text="bad")
    with pytest.raises(SubtitleParseError):
        TextSegment(start=1.0, end=2.0, text="bad", confidence=1.5)


def test_split_segment_by_words():
    words = [
        WordTimestamp(1.0, 1.5, "one"),
        WordTimestamp(1.5, 2.0, "two"),
        WordTimestamp(2.0, 2.5, "three"),
    ]
    segment = TextSegment(
        start=1.0, end=2.5, text="one two three", words=words
    )
    left, right = split_segment_at(segment, 2.0)
    assert left.text == "one two"
    assert left.start == pytest.approx(1.0)
    assert left.end == pytest.approx(2.0)
    assert left.boundary_status == "split_by_words"
    assert right.text == "three"
    assert right.start == pytest.approx(2.0)
    assert right.end == pytest.approx(2.5)


def test_split_segment_without_words_is_ambiguous():
    segment = TextSegment(start=1.0, end=3.0, text="crossing")
    parts = split_segment_at(segment, 2.0)
    assert len(parts) == 1
    assert parts[0].validity_mask is False
    assert parts[0].boundary_status == "crosses_ambiguous"


def test_split_segment_with_crossing_word_is_ambiguous():
    words = [
        WordTimestamp(1.0, 2.5, "crossing"),
        WordTimestamp(2.5, 3.0, "word"),
    ]
    segment = TextSegment(
        start=1.0, end=3.0, text="crossing word", words=words
    )
    parts = split_segment_at(segment, 2.0)
    assert len(parts) == 1
    assert parts[0].boundary_status == "crosses_ambiguous"
    assert parts[0].validity_mask is False


def test_segments_overlapping_window():
    segments = [
        TextSegment(start=0.5, end=1.5, text="a"),
        TextSegment(start=1.5, end=2.5, text="b"),
        TextSegment(start=2.5, end=3.5, text="c"),
    ]
    result = segments_overlapping_window(segments, 1.0, 2.0)
    assert [segment.text for segment in result] == ["a", "b"]


def test_segment_roundtrip():
    segment = TextSegment(
        start=1.0,
        end=2.0,
        text="hello",
        language="en",
        source="human",
        confidence=0.8,
        words=[WordTimestamp(1.0, 1.5, "hello")],
        extra={"key": "value"},
    )
    restored = TextSegment.from_dict(segment.to_dict())
    assert restored.to_dict() == segment.to_dict()


def test_parse_srt_zero_duration_cue_is_skipped():
    text = (
        "1\n"
        "00:00:53,000 --> 00:00:53,000\n"
        "( grunts )\n"
        "\n"
        "2\n"
        "00:00:55,000 --> 00:00:56,000\n"
        "valid\n"
    )
    segments = parse_srt(text)
    assert len(segments) == 1
    assert segments[0].start == pytest.approx(55.0)
    assert segments[0].end == pytest.approx(56.0)
