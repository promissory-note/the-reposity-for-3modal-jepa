"""PTS-based sampling: earliest frame strictly inside each half-open bin."""

from types import SimpleNamespace

import av
import cv2
import numpy as np


class VideoDecodeError(ValueError):
    pass


def probe_video(path):
    with av.open(str(path)) as file:
        s = file.streams.video[0]
        return SimpleNamespace(
            width=s.width,
            height=s.height,
            fps=float(s.average_rate),
            start_time=float((s.start_time or 0) * s.time_base),
            duration=float(s.duration * s.time_base)
            if s.duration
            else file.duration / av.time_base,
        )


def decode_video_window(
    path, start, end, fps=4.0, width=160, height=160, mode="context", min_coverage=1.0
):
    n = round((end - start) * fps)
    if n <= 0 or mode not in ("context", "future"):
        raise VideoDecodeError("invalid video window")
    frames = np.zeros((n, height, width, 3), np.uint8)
    pts = np.full(n, np.nan)
    requested = start + np.arange(n) / fps
    result = SimpleNamespace(
        frames=frames,
        timestamps=pts,
        requested_times=requested,
        valid=False,
        coverage=0.0,
        missing_indices=list(range(n)),
        source_size=(0, 0),
        display_size=(0, 0),
        content_bbox=(0, 0, 0, 0),
        rotation_degrees=0,
        letterboxed=False,
        reason="video_file_missing",
    )
    if path is None:
        return result
    with av.open(str(path)) as file:
        if not file.streams.video:
            result.reason = "no_video_stream"
            return result
        stream = file.streams.video[0]
        if start > 1:
            file.seek(int((start - 1) / stream.time_base), stream=stream)
        for frame in file.decode(stream):
            if frame.pts is None:
                continue
            t = float(frame.pts * frame.time_base)
            if t >= end:
                break
            i = np.searchsorted(requested, t, side="right") - 1
            if i < 0 or np.isfinite(pts[i]):
                continue
            image = frame.to_ndarray(format="rgb24")
            result.source_size = (frame.width, frame.height)
            angle = int(getattr(frame, "rotation", 0)) % 360
            result.rotation_degrees = angle
            image = np.rot90(image, angle // 90)
            h, w = image.shape[:2]
            result.display_size = (w, h)
            scale = min(width / w, height / h)
            rw, rh = max(1, round(w * scale)), max(1, round(h * scale))
            x, y = (width - rw) // 2, (height - rh) // 2
            result.content_bbox = (x, y, x + rw, y + rh)
            result.letterboxed = rw < width or rh < height
            frames[i, y : y + rh, x : x + rw] = cv2.resize(
                image, (rw, rh), interpolation=cv2.INTER_AREA
            )
            pts[i] = t
    result.coverage = float(np.isfinite(pts).mean())
    result.valid = result.coverage > 0 and result.coverage >= min_coverage
    result.missing_indices = np.flatnonzero(~np.isfinite(pts)).tolist()
    result.reason = None if result.valid else "insufficient_video_coverage"
    return result
