from __future__ import annotations

import pytest

from tav_jepa.data.slicing import (
    SlicingError,
    Window,
    assign_text_to_windows,
    check_temporal_leakage,
    make_window,
    sample_times,
    validate_window,
)
from tav_jepa.data.subtitle_parser import TextSegment, WordTimestamp


def test_make_window_and_bins():
    window = make_window(10.0)
    assert window.context_start == pytest.approx(6.0)
    assert window.context_end == pytest.approx(10.0)
    assert window.future_start == pytest.approx(10.0)
    assert window.future_end == pytest.approx(11.0)
    bins = window.future_bins(4)
    assert bins == [
        (10.0, 10.25),
        (10.25, 10.5),
        (10.5, 10.75),
        (10.75, 11.0),
    ]


def test_sample_times():
    context = sample_times(6.0, 10.0, 4.0)
    future = sample_times(10.0, 11.0, 4.0)
    assert len(context) == 16
    assert len(future) == 4
    assert context[0] == pytest.approx(6.0)
    assert context[-1] == pytest.approx(9.75)
    assert future[0] == pytest.approx(10.0)
    assert future[-1] == pytest.approx(10.75)


def test_validate_window():
    window = make_window(10.0)
    validate_window(window, media_duration=11.5)
    with pytest.raises(SlicingError):
        validate_window(window, media_duration=10.5)


def test_assign_text_to_windows():
    window = make_window(10.0)
    segments = [
        TextSegment(start=7.0, end=8.0, text="context"),
        TextSegment(start=10.2, end=10.8, text="future"),
    ]
    context, future, ambiguous = assign_text_to_windows(segments, window)
    assert [segment.text for segment in context] == ["context"]
    assert [segment.text for segment in future] == ["future"]
    assert ambiguous == []
    assert context[0].text_type == "speech_transcript"
    assert future[0].text_type == "future_transcript"


def test_assign_crossing_with_words():
    window = make_window(10.0)
    words = [
        WordTimestamp(9.5, 10.0, "left"),
        WordTimestamp(10.0, 10.5, "right"),
    ]
    segment = TextSegment(start=9.5, end=10.5, text="left right", words=words)
    context, future, ambiguous = assign_text_to_windows([segment], window)
    assert [item.text for item in context] == ["left"]
    assert [item.text for item in future] == ["right"]
    assert ambiguous == []
    assert context[0].boundary_status == "split_by_words"


def test_assign_crossing_without_words_is_ambiguous():
    window = make_window(10.0)
    segment = TextSegment(start=9.5, end=10.5, text="crossing")
    context, future, ambiguous = assign_text_to_windows([segment], window)
    assert context == []
    assert future == []
    assert len(ambiguous) == 1
    assert ambiguous[0].validity_mask is False
    assert ambiguous[0].boundary_status == "crosses_ambiguous"


def test_assign_outside_window_is_ambiguous():
    window = make_window(10.0)
    segment = TextSegment(start=5.0, end=6.5, text="partial")
    context, future, ambiguous = assign_text_to_windows([segment], window)
    assert context == []
    assert future == []
    assert len(ambiguous) == 1
    assert ambiguous[0].boundary_status == "outside_window"


def test_check_temporal_leakage():
    window = make_window(10.0)
    context = [TextSegment(start=8.0, end=9.0, text="context")]
    future = [TextSegment(start=10.2, end=10.8, text="future")]
    check_temporal_leakage(window, context, future)
    with pytest.raises(SlicingError):
        check_temporal_leakage(
            window,
            [TextSegment(start=9.5, end=10.5, text="leak")],
            [],
        )
    with pytest.raises(SlicingError):
        check_temporal_leakage(
            window,
            [],
            [TextSegment(start=9.5, end=10.5, text="leak")],
        )


def test_text_ending_at_boundary_is_context():
    window = make_window(10.0)
    context, future, ambiguous = assign_text_to_windows(
        [TextSegment(start=8.0, end=10.0, text="boundary context")],
        window,
    )
    assert [segment.text for segment in context] == ["boundary context"]
    assert future == []
    assert ambiguous == []


def test_text_starting_at_boundary_is_future():
    window = make_window(10.0)
    context, future, ambiguous = assign_text_to_windows(
        [TextSegment(start=10.0, end=10.5, text="boundary future")],
        window,
    )
    assert context == []
    assert [segment.text for segment in future] == ["boundary future"]
    assert ambiguous == []


def test_half_open_boundary_segments_pass_leakage_check():
    window = make_window(10.0)
    context = [TextSegment(start=8.0, end=10.0, text="context")]
    future = [TextSegment(start=10.0, end=10.5, text="future")]
    check_temporal_leakage(window, context, future)


def test_future_bins_cover_half_open_interval():
    window = make_window(10.0)
    bins = window.future_bins(4)
    assert bins[0][0] == pytest.approx(10.0)
    assert bins[-1][1] == pytest.approx(11.0)
    for index, (start, end) in enumerate(bins):
        assert end - start == pytest.approx(0.25)
        if index + 1 < len(bins):
            assert end == pytest.approx(bins[index + 1][0])


def test_assign_preserves_audio_event_caption_type():
    window = make_window(10.0)
    future = TextSegment(
        start=10.2,
        end=10.8,
        text="( crows cawing )",
        text_type="future_audio_event_caption",
    )
    context, future_segments, ambiguous = assign_text_to_windows(
        [future],
        window,
        context_text_type=None,
        future_text_type=None,
    )
    assert context == []
    assert ambiguous == []
    assert len(future_segments) == 1
    assert future_segments[0].text_type == "future_audio_event_caption"
