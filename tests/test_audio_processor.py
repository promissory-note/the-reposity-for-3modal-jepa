from __future__ import annotations

import numpy as np
import pytest

from tav_jepa.data.audio_processor import (
    AudioDecodeError,
    compute_log_mel,
    decode_audio_window,
    pad_or_trim_mel,
    probe_audio,
)


def test_probe_audio(synthetic_media):
    info = probe_audio(synthetic_media["audio"])
    assert info.duration == pytest.approx(8.0, abs=0.05)
    assert info.sample_rate == 44100
    assert info.channels == 1
    assert info.start_time == pytest.approx(0.0)


def test_decode_context_window(synthetic_media):
    window = decode_audio_window(
        synthetic_media["audio"],
        1.0,
        5.0,
        sample_rate=16000,
        min_coverage=0.9,
    )
    assert window.samples.shape == (64000,)
    assert window.samples.dtype == np.float32
    assert window.sample_rate == 16000
    assert window.valid is True
    assert window.coverage == pytest.approx(1.0)
    assert window.reason is None
    assert np.isfinite(window.samples).all()
    assert np.abs(window.samples).max() > 0.01


def test_decode_future_window(synthetic_media):
    window = decode_audio_window(
        synthetic_media["audio"],
        5.0,
        6.0,
        sample_rate=16000,
        min_coverage=0.9,
    )
    assert window.samples.shape == (16000,)
    assert window.valid is True
    assert window.coverage == pytest.approx(1.0)


def test_compute_log_mel_context_and_future(synthetic_media):
    context = decode_audio_window(
        synthetic_media["audio"], 1.0, 5.0, sample_rate=16000
    )
    context_mel = compute_log_mel(context)
    assert context_mel.mel.shape == (80, 200)
    assert context_mel.frame_times.shape == (200,)
    assert context_mel.valid is True
    assert np.isfinite(context_mel.mel).all()
    assert context_mel.frame_times[0] == pytest.approx(1.0)
    assert context_mel.frame_times[-1] == pytest.approx(4.98)
    assert np.all(context_mel.frame_times < 5.0)
    future = decode_audio_window(
        synthetic_media["audio"], 5.0, 6.0, sample_rate=16000
    )
    future_mel = compute_log_mel(future)
    assert future_mel.mel.shape == (80, 50)
    assert future_mel.frame_times.shape == (50,)
    assert future_mel.valid is True
    assert future_mel.frame_times[0] == pytest.approx(5.0)
    assert future_mel.frame_times[-1] == pytest.approx(5.98)
    assert np.all(future_mel.frame_times < 6.0)


def test_pad_or_trim_mel(synthetic_media):
    audio = decode_audio_window(
        synthetic_media["audio"], 1.0, 5.0, sample_rate=16000
    )
    mel = compute_log_mel(audio)
    trimmed, trimmed_times = pad_or_trim_mel(mel, 100)
    assert trimmed.shape == (80, 100)
    assert trimmed_times.shape == (100,)
    padded, padded_times = pad_or_trim_mel(mel, 250)
    assert padded.shape == (80, 250)
    assert padded_times.shape == (250,)
    assert np.allclose(padded[:, :200], mel.mel)
    assert np.all(padded[:, 200:] == 0.0)


def test_window_outside_audio(synthetic_media):
    window = decode_audio_window(
        synthetic_media["audio"], 20.0, 21.0, sample_rate=16000
    )
    assert window.samples.shape == (16000,)
    assert window.valid is False
    assert window.coverage == pytest.approx(0.0)
    assert window.reason is not None


def test_invalid_window_raises(synthetic_media):
    with pytest.raises(AudioDecodeError):
        decode_audio_window(synthetic_media["audio"], 2.0, 2.0)


def test_missing_file_raises(tmp_path):
    with pytest.raises(FileNotFoundError):
        probe_audio(tmp_path / "missing.wav")
    with pytest.raises(FileNotFoundError):
        decode_audio_window(tmp_path / "missing.wav", 0.0, 1.0)


def test_log_mel_excludes_right_boundary(synthetic_media):
    for start, end, expected_frames in [(1.0, 5.0, 200), (5.0, 6.0, 50)]:
        audio = decode_audio_window(
            synthetic_media["audio"], start, end, sample_rate=16000
        )
        mel = compute_log_mel(audio)
        assert mel.mel.shape[1] == expected_frames
        assert mel.frame_times.shape[0] == expected_frames
        assert np.all(mel.frame_times >= start)
        assert np.all(mel.frame_times < end)
        expected_last = end - mel.hop_length / mel.sample_rate
        assert mel.frame_times[-1] == pytest.approx(expected_last, abs=1e-5)


def test_audio_window_right_boundary_sample_count(synthetic_media):
    window = decode_audio_window(
        synthetic_media["audio"], 2.0, 6.0, sample_rate=16000
    )
    assert window.samples.shape == (64000,)
    assert window.valid is True
    assert window.coverage == pytest.approx(1.0)


def test_log_mel_analysis_support_does_not_cross_right_boundary(
    synthetic_media,
):
    n_fft = 400
    for start, end, expected_frames in [(1.0, 5.0, 200), (5.0, 6.0, 50)]:
        audio = decode_audio_window(
            synthetic_media["audio"], start, end, sample_rate=16000
        )
        mel = compute_log_mel(
            audio,
            n_fft=n_fft,
            win_length=400,
            hop_length=320,
        )
        assert mel.mel.shape[1] == expected_frames
        right_support = mel.frame_times + (n_fft / 2.0) / mel.sample_rate
        assert np.all(right_support <= end + 1e-6)
        assert right_support[-1] < end
