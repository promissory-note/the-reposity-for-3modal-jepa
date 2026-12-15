import json
import math
from collections import Counter
from dataclasses import asdict, fields
from typing import ClassVar

from .subtitle_parser import TextSegment, WordTimestamp


class ManifestError(ValueError):
    pass


def _segment(item):
    if isinstance(item, TextSegment):
        return item
    known = {f.name for f in fields(TextSegment)}
    data = {k: v for k, v in item.items() if k in known}
    data["extra"] = {
        **{k: v for k, v in item.items() if k not in known},
        **(item.get("extra") or {}),
    }
    data["words"] = [WordTimestamp(**w) for w in item.get("words") or []]
    return TextSegment(**data)


def select_audio_path(record):
    if record.audio_role == "narration_audio":
        return record.narration_audio_path
    return record.original_audio_path


class SampleRecord:
    defaults: ClassVar[dict] = {
        "split": "unknown",
        "window_semantics": "half_open",
        "language": "unknown",
        "video_path": None,
        "original_audio_path": None,
        "narration_audio_path": None,
        "audio_role": "original_scene_audio",
        "original_media_license": "unknown",
        "audio_description_license": "unknown",
        "annotation_license": "unknown",
        "training_license_status": "unreviewed",
        "video_valid": False,
        "audio_valid": False,
        "speech_text_valid": False,
        "visual_caption_valid": False,
        "future_transcript_valid": False,
        "future_event_caption_valid": False,
        "future_event_caption": None,
        "source_url": None,
        "media_start_time": 0.0,
        "annotation_source": None,
        "transcript_source": None,
        "text_audio_match_status": "unverified",
    }
    required = (
        "sample_id",
        "source_id",
        "context_start",
        "context_end",
        "future_start",
        "future_end",
    )
    computed = (
        "context_text_valid",
        "future_text_valid",
        "training_eligible",
        "authorization_metadata_complete",
        "video_audio_pretrain_eligible",
        "text_supervision_available",
        "triple_modal_training_eligible",
        "decoder_supervision_eligible",
    )

    def __init__(self, **data):
        self.extra = dict(data.pop("extra", {}) or {})
        if "license" in data:
            data.setdefault("original_media_license", data.pop("license"))
        for name in self.required:
            if name not in data:
                raise ManifestError(f"missing {name}")
            setattr(self, name, data.pop(name))
        for key, default in self.defaults.items():
            setattr(self, key, data.pop(key, default))
        for side in ("context", "future"):
            for suffix in ("text_segments", "visual_captions"):
                key = f"{side}_{suffix}"
                items = data.pop(key, [])
                if suffix == "text_segments":
                    items = items or data.pop(side + "_speech_segments", [])
                segments = [_segment(s) for s in items]
                start, end = (
                    getattr(self, side + "_start"),
                    getattr(self, side + "_end"),
                )
                if any(not start <= s.start < s.end <= end for s in segments):
                    raise ManifestError(f"{key} outside window")
                setattr(self, key, segments)
            setattr(
                self,
                side + "_text_valid",
                any(
                    s.validity_mask and s.text.strip()
                    for s in getattr(self, side + "_text_segments")
                ),
            )
        if (
            not self.sample_id
            or not self.source_id
            or self.window_semantics != "half_open"
            or self.context_end != self.future_start
            or self.context_start < 0
            or self.video_valid
            and not self.video_path
            or self.audio_valid
            and not select_audio_path(self)
            or self.future_event_caption_valid
            and not (self.future_event_caption or "").strip()
        ):
            raise ManifestError(
                f"invalid window or missing media reference: {self.sample_id}"
            )
        licenses = [self.original_media_license, self.annotation_license]
        if self.narration_audio_path:
            licenses.append(self.audio_description_license)
        self.authorization_metadata_complete = all(
            str(x or "").strip().lower() not in {"", "unknown", "none"}
            for x in licenses
        )
        self.training_eligible = (
            self.authorization_metadata_complete
            and self.training_license_status == "approved"
            and data.get("training_eligible", True) is True
        )
        self.video_audio_pretrain_eligible = (
            self.training_eligible and self.video_valid and self.audio_valid
        )
        self.text_supervision_available = (
            self.future_text_valid or self.future_event_caption_valid
        )
        self.triple_modal_training_eligible = (
            self.video_audio_pretrain_eligible
            and self.context_text_valid
            and self.future_text_valid
        )
        self.decoder_supervision_eligible = (
            self.training_eligible and self.text_supervision_available
        )
        self.extra.update({k: v for k, v in data.items() if k not in self.computed})

    def validate(self, expected_context_seconds=4.0, expected_future_seconds=1.0):
        for side, seconds in (
            ("context", expected_context_seconds),
            ("future", expected_future_seconds),
        ):
            duration = getattr(self, side + "_end") - getattr(self, side + "_start")
            if not math.isclose(duration, seconds, abs_tol=1e-5):
                raise ManifestError(f"bad {side} duration")

    @classmethod
    def from_dict(cls, data):
        return cls(**data)

    def to_dict(self):
        return {
            k: [asdict(x) for x in v] if isinstance(v, list) else v
            for k, v in vars(self).items()
        }


def validate_split_isolation(records):
    ids, groups, splits = set(), {}, Counter()
    for r in records:
        if r.sample_id in ids:
            raise ManifestError(f"duplicate {r.sample_id}")
        ids.add(r.sample_id)
        for key in (
            ("source", r.source_id),
            ("participant", r.extra.get("participant_id")),
            ("video", r.extra.get("video_id")),
        ):
            if key[1] and groups.setdefault(key, r.split) != r.split:
                raise ManifestError(f"split leakage: {key}")
        splits[r.split] += 1
    return {"samples": len(ids), "split_counts": dict(splits)}


def assert_training_eligible(records, split="train"):
    for r in records:
        if r.split == split and not r.training_eligible:
            raise ManifestError(f"training not approved for {r.sample_id}")


def load_manifest(path):
    records = []
    with open(path, encoding="utf8") as f:
        for i, line in enumerate(f, 1):
            if not line.strip():
                continue
            try:
                r = SampleRecord.from_dict(json.loads(line))
                r.validate()
                records.append(r)
            except (ValueError, KeyError, TypeError) as error:
                raise ManifestError(f"{path}:{i}: {error}") from error
    validate_split_isolation(records)
    return records


def write_manifest(records, path):
    n = 0
    with open(path, "x", encoding="utf8") as f:
        for record in records:
            f.write(json.dumps(record.to_dict(), ensure_ascii=False) + "\n")
            n += 1
    return n


def manifest_stats(records):
    records = list(records)
    stats = {
        "samples": len(records),
        "sources": len({r.source_id for r in records}),
        "splits": dict(Counter(r.split for r in records)),
    }
    for name in (*SampleRecord.computed, "video_valid", "audio_valid"):
        stats[name] = sum(bool(getattr(r, name)) for r in records)
    for name in ("annotation_license", "original_media_license"):
        stats[name + "_unknown"] = sum(getattr(r, name) == "unknown" for r in records)
    for status in ("approved", "permission_required", "unreviewed", "rejected"):
        stats["training_license_" + status] = sum(
            r.training_license_status == status for r in records
        )
    return stats
