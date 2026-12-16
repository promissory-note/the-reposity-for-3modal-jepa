"""Optional read-only adapter for pre-decoded video window caches."""

from __future__ import annotations

import os
from types import SimpleNamespace

import numpy as np
import torch


def _canonical(path) -> str:
    return os.path.realpath(str(path))


def cache_key(path, start, end, fps, width, height, mode):
    return (
        _canonical(path),
        round(float(start), 6),
        round(float(end), 6),
        round(float(fps), 6),
        int(width),
        int(height),
        str(mode),
    )


def _to_window(entry) -> SimpleNamespace:
    return SimpleNamespace(
        frames=np.asarray(entry["frames"]),
        timestamps=np.asarray(entry["timestamps"], dtype=np.float64),
        requested_times=np.asarray(entry["requested_times"], dtype=np.float64)
        if "requested_times" in entry
        else np.full(len(entry["timestamps"]), np.nan),
        valid=bool(entry["valid"]),
        coverage=float(entry["coverage"]),
        missing_indices=list(entry.get("missing_indices", [])),
        reason=entry.get("reason"),
        source_size=(
            int(entry.get("source_width", 0)),
            int(entry.get("source_height", 0)),
        ),
        display_size=(
            int(entry.get("display_width", 0)),
            int(entry.get("display_height", 0)),
        ),
        content_bbox=(
            tuple(entry["content_bbox"])
            if entry.get("content_bbox") is not None
            else None
        ),
        rotation_degrees=int(entry.get("rotation_degrees", 0)),
        letterboxed=bool(entry.get("letterboxed", False)),
    )


class VideoWindowCache:
    """Lookup pre-decoded windows by canonical path and window parameters.

    Keys are normalized with ``os.path.realpath`` so relocations and symlinked
    data roots can reuse a cache built against another project directory.
    """

    def __init__(self, entries, normalized=True):
        if isinstance(entries, dict) and "cache" in entries:
            entries = entries["cache"]
        self.entries = entries
        self.normalized = bool(normalized)

    @classmethod
    def load(cls, path):
        payload = torch.load(str(path), map_location="cpu", weights_only=False)
        entries = payload["cache"] if isinstance(payload, dict) and "cache" in payload else payload
        return cls(entries)

    def lookup(self, path, start, end, fps, width, height, mode):
        key = cache_key(path, start, end, fps, width, height, mode)
        entry = self.entries.get(key)
        if entry is None:
            key = (
                str(path),
                round(float(start), 6),
                round(float(end), 6),
                round(float(fps), 6),
                int(width),
                int(height),
                str(mode),
            )
            entry = self.entries.get(key)
        if entry is None:
            return None
        return _to_window(entry)

    def keys(self):
        return self.entries.keys()

    def __len__(self):
        return len(self.entries)


_CACHE_REGISTRY = {}


def get_video_cache(path):
    """Load a cache once per process; symlinked paths share the same object."""
    key = os.path.realpath(str(path))
    cache = _CACHE_REGISTRY.get(key)
    if cache is None:
        cache = VideoWindowCache.load(path)
        _CACHE_REGISTRY[key] = cache
    return cache
