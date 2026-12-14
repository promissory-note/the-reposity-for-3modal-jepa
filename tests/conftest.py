from __future__ import annotations

import math
import sys
import wave
from fractions import Fraction
from pathlib import Path

import av
import cv2
import numpy as np
import pytest
import torch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from tav_jepa.config import load_data_config
from tav_jepa.data.text_tokenizer import TextTokenizer


@pytest.fixture(scope="session")
def project_root() -> Path:
    return PROJECT_ROOT


@pytest.fixture(scope="session")
def data_config() -> dict:
    return load_data_config()


@pytest.fixture(scope="session")
def synthetic_media(tmp_path_factory) -> dict:
    media_dir = tmp_path_factory.mktemp("tav_stage1_media")
    video_path = media_dir / "synthetic_video.avi"
    audio_path = media_dir / "synthetic_audio.wav"
    fps = 10
    seconds = 8
    width = 320
    height = 180
    frame_count = fps * seconds
    writer = cv2.VideoWriter(
        str(video_path),
        cv2.VideoWriter_fourcc(*"MJPG"),
        float(fps),
        (width, height),
    )
    if not writer.isOpened():
        raise RuntimeError("could not create synthetic test video")
    for index in range(frame_count):
        frame = np.zeros((height, width, 3), dtype=np.uint8)
        frame[:, :, 0] = int(255 * index / max(1, frame_count - 1))
        frame[:, :, 1] = int(255 * (frame_count - 1 - index) / max(1, frame_count - 1))
        frame[:, :, 2] = 64
        cv2.rectangle(
            frame,
            (10 + index % 40, 10),
            (70, 70),
            (255, 255, 255),
            -1,
        )
        cv2.putText(
            frame,
            str(index),
            (180, 120),
            cv2.FONT_HERSHEY_SIMPLEX,
            1.0,
            (255, 255, 255),
            2,
        )
        writer.write(frame)
    writer.release()
    sample_rate = 44100
    sample_count = sample_rate * seconds
    timeline = np.arange(sample_count, dtype=np.float64) / sample_rate
    signal = (
        0.25 * np.sin(2 * math.pi * 440.0 * timeline)
        + 0.15 * np.sin(2 * math.pi * 880.0 * timeline)
    )
    pcm = np.clip(signal, -1.0, 1.0)
    pcm = (pcm * 32767.0).astype(np.int16)
    with wave.open(str(audio_path), "wb") as handle:
        handle.setnchannels(1)
        handle.setsampwidth(2)
        handle.setframerate(sample_rate)
        handle.writeframes(pcm.tobytes())
    return {
        "video": video_path,
        "audio": audio_path,
        "duration": float(seconds),
        "fps": float(fps),
        "sample_rate": sample_rate,
    }


@pytest.fixture(scope="session")
def offset_video(tmp_path_factory) -> dict:
    media_dir = tmp_path_factory.mktemp("tav_stage1_1_offset")
    video_path = media_dir / "offset_video.mp4"
    width = 320
    height = 180
    fps = 10
    frame_count = 60
    start_seconds = 2.0
    container = av.open(str(video_path), "w")
    stream = container.add_stream("libx264", rate=fps)
    stream.width = width
    stream.height = height
    stream.pix_fmt = "yuv420p"
    stream.time_base = Fraction(1, fps)
    for index in range(frame_count):
        image = np.zeros((height, width, 3), dtype=np.uint8)
        image[:, :, 0] = (index * 4) % 256
        image[:, :, 1] = (index * 7) % 256
        image[:, :, 2] = 100
        frame = av.VideoFrame.from_ndarray(image, format="rgb24")
        frame.pts = int(start_seconds * fps) + index
        for packet in stream.encode(frame):
            container.mux(packet)
    for packet in stream.encode(None):
        container.mux(packet)
    container.close()
    return {
        "video": video_path,
        "duration": frame_count / fps,
        "fps": float(fps),
        "start_time": start_seconds,
    }


@pytest.fixture(scope="session")
def small_text_tokenizer(tmp_path_factory) -> TextTokenizer:
    model_dir = tmp_path_factory.mktemp("tav_stage2_tokenizer")
    corpus = [
        "the robot moves forward in the pool",
        "a person opens the door and enters",
        "the camera pans left across the room",
        "future event the robot turns right",
        "crows cawing in the distance",
        "speech transcript of the speaker",
        "the audio event is a door closing",
        "visual caption of a red ball",
        "user instruction what happens next",
        "the robot stops near the table",
    ] * 20
    return TextTokenizer.train(
        corpus,
        model_dir / "stage2_smoke_tokenizer",
        vocab_size=128,
    )


@pytest.fixture(scope="session")
def device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")
