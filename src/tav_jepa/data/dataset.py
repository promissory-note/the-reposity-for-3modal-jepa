import torch
from torch.utils.data import DataLoader, Dataset, default_collate

from ..config import load_config, resolve_path
from .audio_processor import compute_log_mel, decode_audio_window
from .manifest import assert_training_eligible, load_manifest, select_audio_path
from .video_cache import get_video_cache
from .video_processor import decode_video_window


def _path(name):
    if name:
        path = resolve_path(name)
        if path.is_file():
            return path
    return None


class TavJepaDataset(Dataset):
    def __init__(
        self, manifest_path, config=None, split=None, require_training_license=True
    ):
        self.config = config or load_config()
        self.records = [
            r for r in load_manifest(manifest_path) if split is None or split == r.split
        ]
        if require_training_license:
            assert_training_eligible(self.records)
        cache_name = (
            self.config["data"].get("processing", {}).get("video_cache")
            or self.config["data"].get("video_cache")
        )
        self.video_cache = None
        if cache_name:
            cache_path = resolve_path(cache_name)
            if cache_path.is_file():
                self.video_cache = get_video_cache(cache_path)

    def __len__(self):
        return len(self.records)

    def __getitem__(self, index):
        record = self.records[index]
        sample = record.to_dict()
        cfg = self.config["data"]
        processing = cfg["processing"]
        sample["window"] = {
            k: sample[k]
            for k in ("context_start", "context_end", "future_start", "future_end")
        }
        video_path = _path(record.video_path) if record.video_valid else None
        for side in ("context", "future"):
            start, end = sample[side + "_start"], sample[side + "_end"]
            v = None
            if video_path is not None and self.video_cache is not None:
                v = self.video_cache.lookup(
                    video_path,
                    start,
                    end,
                    cfg["video_fps"],
                    cfg["video_width"],
                    cfg["video_height"],
                    side,
                )
            if v is None:
                v = decode_video_window(
                    video_path,
                    start,
                    end,
                    cfg["video_fps"],
                    cfg["video_width"],
                    cfg["video_height"],
                    side,
                    processing["min_video_coverage"],
                )
            a = decode_audio_window(
                _path(select_audio_path(record)) if record.audio_valid else None,
                start,
                end,
                cfg["audio_sample_rate"],
                processing["min_audio_coverage"],
            )
            features = compute_log_mel(
                a,
                cfg["n_fft"],
                cfg["win_length"],
                cfg["hop_length"],
                cfg["mel_bins"],
                processing["log_mel_eps"],
            )
            sample["video_" + side] = (
                torch.from_numpy(v.frames).permute(0, 3, 1, 2).float() / 255
            )
            sample[f"video_{side}_timestamps"] = torch.from_numpy(v.timestamps)
            sample[f"audio_{side}_mel"] = torch.from_numpy(features.mel)
            sample[f"audio_{side}_frame_times"] = torch.from_numpy(features.frame_times)
            for media, decoded in (("video", v), ("audio", a)):
                for field in ("valid", "coverage", "reason"):
                    sample[f"{media}_{side}_{field}"] = getattr(decoded, field)
            for key in (
                "content_bbox",
                "source_size",
                "display_size",
                "rotation_degrees",
                "letterboxed",
            ):
                sample[f"video_{side}_{key}"] = getattr(v, key)
        return sample


def collate(samples):
    batch = {}
    for k in samples[0]:
        values = [s.get(k) for s in samples]
        batch[k] = (
            default_collate(values)
            if isinstance(values[0], (bool, torch.Tensor))
            else values
        )
    return batch


def make_dataloader(dataset, batch_size=None, **kwargs):
    return DataLoader(dataset, batch_size=batch_size or 2, collate_fn=collate, **kwargs)
