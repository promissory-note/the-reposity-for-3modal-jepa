"""Timestamped subtitle parsing and word-level splits without text extrapolation."""

import json
import math
import re
from dataclasses import asdict, dataclass, field, replace
from pathlib import Path


class SubtitleParseError(ValueError):
    pass


@dataclass
class WordTimestamp:
    start: float
    end: float
    text: str


@dataclass
class TextSegment:
    start: float
    end: float
    text: str
    text_type: str = "speech_transcript"
    language: str = "unknown"
    source: str = ""
    confidence: float = 1.0
    validity_mask: bool = True
    boundary_status: str = "inside"
    extra: dict = field(default_factory=dict)
    words: list[WordTimestamp] = field(default_factory=list)

    def __post_init__(self):
        if (
            not 0 <= self.start < self.end
            or not math.isfinite(self.end)
            or not 0 <= self.confidence <= 1
            or (self.validity_mask and not self.text.strip())
        ):
            raise SubtitleParseError("invalid text or timing")

    def to_dict(self):
        return asdict(self)

    @classmethod
    def from_dict(cls, row):
        data = dict(row)
        data["words"] = [WordTimestamp(**w) for w in data.get("words", [])]
        return cls(**data)


def parse_timestamp(value):
    try:
        parts = str(value).replace(",", ".").split(":")
        if len(parts) > 3 or any(not x.isdigit() for x in parts[:-1]):
            raise ValueError
        result = 0.0
        for i, x in enumerate(parts):
            num = float(x)
            if not math.isfinite(num) or num < 0 or i > 0 and num >= 60:
                raise ValueError
            result = result * 60 + num
        return result
    except ValueError:
        raise SubtitleParseError(f"invalid timestamp {value}") from None


def parse_srt(text, **metadata):
    result = []
    for block in re.split(r"\n[ \t]*\n", text.replace("\r", "").strip()):
        lines = block.strip().splitlines()
        if not lines or lines[0].startswith(("NOTE", "STYLE", "REGION")):
            continue
        i = next((idx for idx, line in enumerate(lines) if "-->" in line), None)
        if i is None:
            continue
        start, end = (parse_timestamp(x.split()[0]) for x in lines[i].split("-->"))
        body = " ".join(re.sub("<[^>]*>", "", " ".join(lines[i + 1 :])).split())
        if body and end > start:
            result.append(TextSegment(start, end, body, **metadata))
    return result


def parse_vtt(text, **metadata):
    return parse_srt(text, **metadata)


def parse_json_subtitles(payload):
    rows = payload["segments"] if isinstance(payload, dict) else payload
    return [
        TextSegment.from_dict(
            dict(
                row,
                start=parse_timestamp(row["start"]),
                end=parse_timestamp(row["end"]),
            )
        )
        for row in rows
    ]


def parse_subtitle_file(path):
    path = Path(path)
    contents = path.read_text(encoding="utf-8-sig")
    if path.suffix.lower() in (".srt", ".vtt"):
        return parse_srt(contents)
    if path.suffix.lower() == ".jsonl":
        return parse_json_subtitles(
            [json.loads(line) for line in contents.splitlines() if line.strip()]
        )
    return parse_json_subtitles(json.loads(contents))


def segments_overlapping_window(segments, start, end):
    return [s for s in segments if s.start < end and s.end > start]


def split_segment_at(segment, t):
    if not segment.start < t < segment.end:
        return [segment]
    parts = [
        [w for w in segment.words if w.end <= t],
        [w for w in segment.words if w.start >= t],
    ]
    if (
        not all(parts)
        or sum(map(len, parts)) != len(segment.words)
        or any(
            not segment.start <= w.start < w.end <= segment.end for w in segment.words
        )
    ):
        return [
            replace(segment, validity_mask=False, boundary_status="crosses_ambiguous")
        ]
    return [
        replace(
            segment,
            start=min(w.start for w in ws),
            end=max(w.end for w in ws),
            words=ws,
            text=" ".join(w.text for w in ws),
            boundary_status="split_by_words",
        )
        for ws in parts
    ]
