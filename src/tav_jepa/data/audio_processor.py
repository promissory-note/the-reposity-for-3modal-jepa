"""Crop PCM by PTS before any filtering or sample-rate conversion."""

import math
from types import SimpleNamespace

import av
import numpy as np
import torch
from scipy.signal import resample_poly


class AudioDecodeError(ValueError):
    pass


def probe_audio(path):
    with av.open(str(path)) as file:
        s = file.streams.audio[0]
        return SimpleNamespace(
            sample_rate=s.rate,
            channels=s.channels,
            start_time=float((s.start_time or 0) * s.time_base),
            duration=float(s.duration * s.time_base)
            if s.duration
            else file.duration / av.time_base,
        )


def decode_audio_window(path, start, end, sample_rate=16000, min_coverage=0.9):
    n = round((end - start) * sample_rate)
    if n <= 0:
        raise AudioDecodeError("empty interval")
    result = SimpleNamespace(
        samples=np.zeros(n, np.float32),
        start=start,
        end=end,
        sample_rate=sample_rate,
        covered=np.zeros(n, bool),
        coverage=0.0,
        valid=False,
        reason="audio_file_missing",
    )
    if path is None:
        return result
    with av.open(str(path)) as file:
        if not file.streams.audio:
            result.reason = "no_audio_stream"
            return result
        stream = file.streams.audio[0]
        rate = stream.rate
        first = math.ceil(start * rate)
        length = math.ceil(end * rate) - first
        raw, covered = np.zeros(length, np.float32), np.zeros(length, bool)
        if start > 1:
            file.seek(int((start - 1) / stream.time_base), stream=stream)
        for frame in file.decode(stream):
            if frame.pts is None:
                continue
            offset = round(frame.pts * frame.time_base * rate) - first
            if offset >= length:
                break
            lo, hi = max(0, offset), min(length, offset + frame.samples)
            if hi <= lo:
                continue
            x = frame.to_ndarray()
            if not frame.format.is_planar:
                x = x.reshape(frame.samples, -1).T
            if x.dtype.kind in "iu":
                scale = 2 ** (8 * x.itemsize - 1)
                x = x.astype("f") / scale - float(x.dtype.kind == "u")
            raw[lo:hi] = x[:, lo - offset : hi - offset].mean(0)
            covered[lo:hi] = True
    # No kernel (including the anti-alias filter) sees the other side of t.
    resampled = resample_poly(raw, sample_rate, rate)
    take = min(n, len(resampled))
    result.samples[:take] = resampled[:take]
    result.covered[:take] = covered[
        np.minimum(np.arange(take) * rate // sample_rate, length - 1)
    ]
    result.coverage = float(result.covered.mean())
    result.valid = result.coverage > 0 and result.coverage >= min_coverage
    result.reason = None if result.valid else "insufficient_audio_coverage"
    return result


def compute_log_mel(
    window, n_fft=400, win_length=400, hop_length=320, mel_bins=80, eps=1e-6
):
    rate = window.sample_rate
    x = torch.from_numpy(window.samples)
    spec = (
        torch.stft(
            x,
            n_fft,
            hop_length,
            win_length,
            torch.hann_window(win_length),
            center=True,
            pad_mode="constant",
            return_complex=True,
        )
        .abs()
        .square()
    )
    # HTK triangular mel bank; discard STFT's potential right-boundary frame.
    freq = torch.linspace(0, rate / 2, spec.shape[0])[:, None]
    edges = 700 * (torch.logspace(0, math.log10(1 + rate / 1400), mel_bins + 2) - 1)
    left = (freq - edges[:-2]) / (edges[1:-1] - edges[:-2])
    right = (edges[2:] - freq) / (edges[2:] - edges[1:-1])
    bank = torch.minimum(left, right).clamp_min(0)
    centers = np.arange(0, len(x), hop_length)
    mel = (bank.T @ spec[:, : len(centers)]).clamp_min(eps).log().numpy()
    # Mark gaps explicitly, even for a window passing the coverage threshold.
    missing = np.r_[0, (~window.covered).cumsum()]
    holes = (
        missing[(centers + n_fft // 2).clip(max=len(x))]
        - missing[(centers - n_fft // 2).clip(min=0)]
    )
    times = window.start + centers / rate
    times[holes > 0] = np.nan
    mel[:, holes > 0] = 0.0
    return SimpleNamespace(
        mel=mel,
        frame_times=times,
        valid=window.valid,
        hop_length=hop_length,
        sample_rate=rate,
    )


def pad_or_trim_mel(result, length):
    pad = max(0, length - result.mel.shape[-1])
    return (
        np.pad(result.mel[:, :length], ((0, 0), (0, pad))),
        np.pad(result.frame_times[:length], (0, pad), constant_values=np.nan),
    )
