"""Separate events that start in the window from those also completed within it."""

import json
import math
from pathlib import Path


def events(row):
    start, end = row["future_start"], row["future_end"]
    if not row["context_end"] <= start < end:
        raise ValueError("overlapping history and future")
    result = []
    for e in row["future_text_segments"]:
        if not e.get("validity_mask", True) or not e["text"].strip():
            continue
        raw = e["extra"]
        a, b = raw["original_start"], raw["original_stop"]
        if not math.isfinite(a) or not math.isfinite(b) or b <= a:
            raise ValueError("bad event interval")
        if not start <= a < end:
            continue
        k = ("future_visual_caption", "future_audio_event_caption").index(
            e["text_type"]
        )
        result.append(
            (
                k,
                e["text"].strip(),
                min(3, int(4 * (a - start) / (end - start))),
                b <= end,
            )
        )
    return result


def read_manifest(path):
    result = {}
    for row in map(json.loads, Path(path).read_text().splitlines()):
        ident = row["sample_id"]
        if ident in result or row["split"] not in ("train", "validation"):
            raise ValueError("invalid manifest")
        result[ident] = {
            "person": row["extra"]["participant_id"],
            "video": row["extra"]["video_id"],
            "split": row["split"],
            "time": row["future_start"],
            "onsets": events(row),
        }
    return result


def labels_for(rows, records, table, fit_ids):
    """Source-specific center from the fitting people alone. Build immutable labels."""
    import torch
    from torch.nn import functional as F

    if len(records) != len(rows) or set(rows) != {x[0] for x in records}:
        raise ValueError("manifest rows mismatch")
    ordered = [rows[r[0]] for r in records]
    if any(
        (x["person"], x["split"]) != (r[1], r[3])
        for x, r in zip(ordered, records, strict=True)
    ):
        raise ValueError("mismatched person or split")
    if not len(fit_ids) or any(ordered[i]["split"] != "train" for i in fit_ids):
        raise ValueError("centering requires fitting people only")
    n = len(records)
    videos = sorted({r["video"] for r in ordered})
    names = sorted(table)
    lookup = {v: i for i, v in enumerate(names)}
    ids = torch.zeros(n, 2, len(names), dtype=torch.bool)
    on = torch.zeros(n, 4, 2)
    completed = torch.zeros_like(on)
    completed_names = torch.zeros_like(ids)
    for i, row in enumerate(ordered):
        for k, name, bin_id, done in row["onsets"]:
            ids[i, k, lookup[name]] = True
            on[i, bin_id, k] = 1
            if done:
                completed_names[i, k, lookup[name]] = True
                completed[i, bin_id, k] = 1
    targets = []
    vectors = torch.stack([table[k] for k in names]).detach()
    if vectors.shape != (len(names), 96) or not torch.isfinite(vectors).all():
        raise ValueError("invalid table")
    for k in range(2):
        seen = ids[fit_ids, k].any(0)
        if seen.sum() < 2:
            raise ValueError("fitting vocabulary too small")
        targets.append(F.normalize(vectors - vectors[seen].mean(0), dim=-1))
    bank = torch.stack(targets)

    def average(m):
        return F.normalize(torch.einsum("nkl,kld->nkd", m.float(), bank), dim=-1)

    return {
        "semantic": average(ids),
        "completed_semantic": average(completed_names),
        "membership": ids,
        "complete_members": completed_names,
        "onset": on,
        "finished": completed,
        "video": torch.tensor([videos.index(r["video"]) for r in ordered]),
        "time": torch.tensor([r["time"] for r in ordered]),
    }
