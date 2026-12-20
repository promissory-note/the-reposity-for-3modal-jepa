"""Produce tiny synchronized AVI, WAV and timestamped text streams from scratch."""

import wave
from pathlib import Path

import cv2
import numpy as np

from .manifest import SampleRecord, write_manifest


def demo_files(root, train_sources=4):
    root = Path(root).resolve()
    root.mkdir(parents=True, exist_ok=False)
    records = []
    for i in range(train_sources + 2):
        clip, sound = root / f"s{i}.avi", root / f"s{i}.wav"
        movie = cv2.VideoWriter(
            str(clip), cv2.VideoWriter_fourcc(*"MJPG"), 8.0, (64, 48)
        )
        if not movie.isOpened():
            raise RuntimeError("MJPG encoder unavailable")
        samples = []
        for j in range(18 * 8):
            frame = np.zeros((48, 64, 3), np.uint8)
            tone = (i + j // 8) % 3
            frame[:, :, tone] = 60
            cv2.circle(frame, ((j * 2 + i) % 64, 22), 9, (224, 224, 224), -1)
            movie.write(frame)
            samples.append(
                np.sin(np.arange(2000) * (2 * np.pi * (240 + tone * 80) / 16000))
            )
        movie.release()
        with wave.open(str(sound), "wb") as f:
            f.setparams((1, 2, 16000, 0, "NONE", "not compressed"))
            f.writeframes((np.concatenate(samples) * 8000).astype("<i2").tobytes())

        def events(start, end, i=i):
            return [
                {
                    "start": k + 0.05,
                    "end": k + 0.65,
                    "text": ["blue", "green", "red"][(i + k) % 3],
                    "language": "en",
                    "text_type": "visual_caption",
                    "extra": {"available_at": k + 0.7},
                }
                for k in range(start, end)
            ]

        for t in (4, 10, 16):
            records.append(
                SampleRecord(
                    sample_id=f"s{i}_{t}",
                    source_id=f"s{i}",
                    context_start=t - 4,
                    context_end=t,
                    future_start=t,
                    future_end=t + 1,
                    video_path=str(clip),
                    original_audio_path=str(sound),
                    video_valid=True,
                    audio_valid=True,
                    split="train" if i < train_sources else "validation",
                    context_text_segments=events(t - 4, t),
                    future_text_segments=events(t, t + 1),
                    original_media_license="generated",
                    annotation_license="generated",
                    training_license_status="approved",
                    extra={"video_id": f"s{i}", "participant_id": f"p{i}"},
                )
            )
    write_manifest(records, root / "demo.jsonl")
    return root / "demo.jsonl"
