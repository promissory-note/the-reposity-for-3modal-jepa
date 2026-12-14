from __future__ import annotations

import numpy as np
import pytest

from tav_jepa.data.audio_processor import decode_audio_window, probe_audio
from tav_jepa.data.video_processor import (
    VideoDecodeError,
    decode_video_window,
    probe_video,
)


def test_probe_video(synthetic_media):
    info = probe_video(synthetic_media["video"])
    assert info.duration == pytest.approx(8.0, abs=0.05)
    assert info.fps == pytest.approx(10.0, abs=0.01)
    assert info.width == 320
    assert info.height == 180
    assert info.start_time == pytest.approx(0.0)


def test_context_window(synthetic_media):
    window = decode_video_window(
        synthetic_media["video"],
        2.0,
        6.0,
        fps=4.0,
        width=160,
        height=160,
        mode="context",
    )
    assert window.frames.shape == (16, 160, 160, 3)
    assert window.frames.dtype == np.uint8
    assert window.timestamps.shape == (16,)
    assert window.requested_times.shape == (16,)
    assert window.valid is True
    assert window.coverage == pytest.approx(1.0)
    assert window.missing_indices == []
    assert window.reason is None
    assert np.all(window.timestamps >= 2.0)
    assert np.all(window.timestamps < 6.0)
    assert np.all(window.timestamps >= window.requested_times - 1e-9)
    assert np.all(window.timestamps < window.requested_times + 0.25)
    assert window.requested_times[-1] == pytest.approx(5.75)


def test_future_window(synthetic_media):
    window = decode_video_window(
        synthetic_media["video"],
        6.0,
        7.0,
        fps=4.0,
        width=160,
        height=160,
        mode="future",
    )
    assert window.frames.shape == (4, 160, 160, 3)
    assert window.timestamps.shape == (4,)
    assert window.valid is True
    assert window.coverage == pytest.approx(1.0)
    assert np.all(window.timestamps >= 6.0)
    assert np.all(window.timestamps < 7.0)
    assert window.requested_times[-1] == pytest.approx(6.75)


def test_no_future_leakage(synthetic_media):
    context = decode_video_window(synthetic_media["video"], 2.0, 6.0)
    future = decode_video_window(
        synthetic_media["video"], 6.0, 7.0, mode="future"
    )
    assert np.nanmax(context.timestamps) < 6.0
    assert np.nanmin(future.timestamps) >= 6.0
    assert np.nanmax(context.timestamps) < np.nanmin(future.timestamps)


def test_future_frames_belong_to_250ms_bins(synthetic_media):
    window = decode_video_window(
        synthetic_media["video"], 6.0, 7.0, mode="future"
    )
    for index, timestamp in enumerate(window.timestamps):
        bin_start = 6.0 + index * 0.25
        bin_end = bin_start + 0.25
        assert timestamp >= bin_start - 1e-9
        assert timestamp < bin_end + 1e-9


def test_context_pts_half_open(synthetic_media):
    context_start = 2.0
    context_end = 6.0
    window = decode_video_window(
        synthetic_media["video"], context_start, context_end
    )
    assert np.all(window.timestamps >= context_start)
    assert np.all(window.timestamps < context_end)


def test_missing_frames_not_selected_outside_window(synthetic_media):
    window = decode_video_window(
        synthetic_media["video"], 7.5, 8.5, mode="future"
    )
    assert window.valid is False
    assert window.coverage == pytest.approx(0.5)
    assert window.missing_indices == [2, 3]
    assert np.isfinite(window.timestamps[0])
    assert np.isfinite(window.timestamps[1])
    assert np.isnan(window.timestamps[2])
    assert np.isnan(window.timestamps[3])
    assert np.all(window.timestamps[np.isfinite(window.timestamps)] < 8.0)
    assert np.all(window.timestamps[np.isfinite(window.timestamps)] < 8.5)


def test_offset_video_start_time_and_av_alignment(
    synthetic_media, offset_video
):
    info = probe_video(offset_video["video"])
    assert info.start_time == pytest.approx(2.0)
    audio_info = probe_audio(synthetic_media["audio"])
    assert audio_info.start_time == pytest.approx(0.0)
    video_context = decode_video_window(
        offset_video["video"], 2.0, 6.0, mode="context"
    )
    video_future = decode_video_window(
        offset_video["video"], 6.0, 7.0, mode="future"
    )
    audio_context = decode_audio_window(
        synthetic_media["audio"], 2.0, 6.0, sample_rate=16000
    )
    audio_future = decode_audio_window(
        synthetic_media["audio"], 6.0, 7.0, sample_rate=16000
    )
    assert video_context.valid is True
    assert video_future.valid is True
    assert audio_context.valid is True
    assert audio_future.valid is True
    assert np.all(video_context.timestamps >= 2.0)
    assert np.all(video_context.timestamps < 6.0)
    assert np.all(video_future.timestamps >= 6.0)
    assert np.all(video_future.timestamps < 7.0)


def test_invalid_window_raises(synthetic_media):
    with pytest.raises(VideoDecodeError):
        decode_video_window(synthetic_media["video"], 2.0, 2.0)


def test_missing_file_raises(tmp_path):
    with pytest.raises(FileNotFoundError):
        probe_video(tmp_path / "missing.mp4")
    with pytest.raises(FileNotFoundError):
        decode_video_window(tmp_path / "missing.mp4", 0.0, 1.0)


def test_audio_only_container_returns_invalid(synthetic_media):
    window = decode_video_window(
        synthetic_media["audio"], 0.0, 1.0, mode="context"
    )
    assert window.valid is False
    assert window.coverage == pytest.approx(0.0)
    assert window.reason == "no_video_stream"
