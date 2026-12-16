"""Build V2-compatible real manifests from the original TAV-JEPA-C stage26 split.

The original project is read-only. Only train/validation manifests are emitted
for training; test is exported for locked final evaluation only.
"""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

from tav_jepa.config import resolve_path
from tav_jepa.data.causal import eligible
from tav_jepa.data.manifest import load_manifest

DEFAULT_SOURCE = Path("/home/promissory/Documents/TAV-JEPA-C/data/manifest")
SPLITS = ("train", "validation", "test")


def _seg(segment):
    return {
        "start": segment.start,
        "end": segment.end,
        "validity_mask": segment.validity_mask,
        "extra": segment.extra,
    }


def audit_split(records):
    split = records[0].split if records else None
    participants = Counter(r.extra.get("participant_id") for r in records)
    videos = Counter(r.extra.get("video_id") for r in records)
    media = set()
    geometry_ok = True
    license_ok = True
    missing_media = []
    for r in records:
        if not (
            abs((r.context_end - r.context_start) - 4.0) < 1e-9
            and abs((r.future_end - r.future_start) - 1.0) < 1e-9
            and abs(r.future_start - r.context_end) < 1e-9
            and r.context_start >= 0
        ):
            geometry_ok = False
        if not (
            r.training_eligible
            and r.training_license_status == "approved"
            and r.authorization_metadata_complete
        ):
            license_ok = False
        for name in (r.video_path, r.original_audio_path, r.narration_audio_path):
            if name:
                media.add(str(resolve_path(name).resolve()))
                if not resolve_path(name).is_file():
                    missing_media.append(name)

    def text_stats(side, policy):
        segs = crossing = kept = windows_with = verified_segs = 0
        availability = 0
        for r in records:
            items = getattr(r, f"{side}_text_segments")
            start = getattr(r, f"{side}_start")
            end = getattr(r, f"{side}_end")
            has = False
            for s in items:
                segs += 1
                if s.start < end <= s.end:
                    segs -= 1  # clipped placeholder; count separately
                stop = s.extra.get("original_stop", s.end)
                if stop > end:
                    crossing += 1
                if s.extra.get("available_at") is not None or s.extra.get("action_available_at") is not None:
                    availability += 1
                if eligible(_seg(s), start, end, policy):
                    kept += 1
                    has = True
                if eligible(_seg(s), start, end, "verified"):
                    verified_segs += 1
            if has:
                windows_with += 1
        return {
            "segments": sum(len(getattr(r, f"{side}_text_segments")) for r in records),
            "crossing_clipped": crossing,
            "has_available_at": availability,
            f"kept_{policy}": kept,
            f"windows_with_{policy}": windows_with,
            "kept_verified": verified_segs,
        }

    # crossing count: raw segments whose recorded end is clipped at boundary while original_stop exceeds it
    ctx = text_stats("context", "completed")
    fut = text_stats("future", "completed")
    for side, key in (("context", "crossing_clipped"), ("future", "crossing_clipped")):
        items = ctx if side == "context" else fut
        items["clipped_at_boundary"] = items[key]
    return {
        "split": split,
        "windows": len(records),
        "participants": len(participants),
        "participant_counts": dict(sorted(participants.items())),
        "videos": len(videos),
        "video_ids": sorted(videos),
        "media_files": sorted(media),
        "missing_media": sorted(set(missing_media)),
        "geometry_ok": geometry_ok,
        "license_ok": license_ok,
        "text": {"context": ctx, "future": fut},
        "modalities": {
            "video_valid_windows": sum(bool(r.video_valid) for r in records),
            "audio_valid_windows": sum(bool(r.audio_valid) for r in records),
            "future_event_caption_valid_windows": sum(
                bool(r.future_event_caption_valid) for r in records
            ),
            "future_event_caption_present_windows": sum(
                bool(r.future_event_caption and str(r.future_event_caption).strip())
                for r in records
            ),
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source-dir", type=Path, default=DEFAULT_SOURCE)
    parser.add_argument("--output-dir", type=Path, default=Path("data/real"))
    parser.add_argument("--audit", type=Path, default=Path("reports/REAL_DATA_AUDIT.json"))
    args = parser.parse_args()

    raw_rows = {}
    records = {}
    for split in SPLITS:
        path = args.source_dir / f"stage26_trimodal_{split}.jsonl"
        rows = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
        recs = load_manifest(path)
        assert len(rows) == len(recs), (path, len(rows), len(recs))
        raw_rows[split] = rows
        records[split] = recs

    audits = {split: audit_split(records[split]) for split in SPLITS}
    trainval = records["train"][0].split, records["validation"][0].split
    assert trainval == ("train", "validation")

    splits_participants = {
        s: set(audits[s]["participant_counts"]) for s in SPLITS
    }
    splits_videos = {s: set(audits[s]["video_ids"]) for s in SPLITS}
    splits_media = {s: set(audits[s]["media_files"]) for s in SPLITS}
    isolation = {}
    for i, a in enumerate(SPLITS):
        for b in SPLITS[i + 1 :]:
            isolation[f"{a}_vs_{b}"] = {
                "shared_participants": sorted(splits_participants[a] & splits_participants[b]),
                "shared_videos": sorted(splits_videos[a] & splits_videos[b]),
                "shared_media": sorted(splits_media[a] & splits_media[b]),
            }
    isolation_ok = all(
        not (v["shared_participants"] or v["shared_videos"] or v["shared_media"])
        for v in isolation.values()
    )
    combined_windows = sum(audits[s]["windows"] for s in SPLITS)
    combined_participants = len(set().union(*splits_participants.values()))

    args.output_dir.mkdir(parents=True, exist_ok=True)
    outputs = {}
    for split in SPLITS:
        target = args.output_dir / f"stage26_{split}.jsonl"
        target.write_text(
            "\n".join(json.dumps(row, ensure_ascii=False) for row in raw_rows[split]) + "\n"
        )
        outputs[split] = {"path": str(target), "windows": len(raw_rows[split])}
    tv_target = args.output_dir / "stage26_trainval.jsonl"
    tv_rows = raw_rows["train"] + raw_rows["validation"]
    tv_target.write_text(
        "\n".join(json.dumps(row, ensure_ascii=False) for row in tv_rows) + "\n"
    )
    outputs["trainval"] = {"path": str(tv_target), "windows": len(tv_rows)}

    report = {
        "source_dir": str(args.source_dir),
        "outputs": outputs,
        "isolation_ok": isolation_ok,
        "isolation": isolation,
        "combined": {
            "windows": combined_windows,
            "unique_participants": combined_participants,
            "unique_videos": len(set().union(*splits_videos.values())),
        },
        "splits": audits,
        "policy_notes": {
            "verified": "requires available_at/action_available_at; none exist in these manifests",
            "completed": "offline upper bound using original event stop <= window cutoff",
            "training_manifests": ["data/real/stage26_trainval.jsonl"],
            "test_manifest": "data/real/stage26_test.jsonl (locked final evaluation only)",
        },
    }
    args.audit.parent.mkdir(parents=True, exist_ok=True)
    args.audit.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n")
    print(json.dumps({"outputs": outputs, "isolation_ok": isolation_ok, "combined": report["combined"]}, indent=2))


if __name__ == "__main__":
    main()
