"""Exercise the media CLI on synthetic cached projections only, with no downloads."""

import gzip
import json
import os
import subprocess
import tempfile
from dataclasses import asdict
from pathlib import Path

import torch

from tav_jepa.models.recovery import Plan, Recovery
from tav_jepa.training.checkpoint import file_sha256
from tav_jepa.training.recovery import load_views


def run(root):
    torch.manual_seed(42)
    rows = []
    records = []
    for person in map(str, range(6)):
        split = "validation" if person == "5" else "train"
        for j in range(6):
            key = f"{person}_{j}"
            a = 10 * j + 5
            records.append((key, person, -1, split))
            rows.append(
                {
                    "sample_id": key,
                    "split": split,
                    "context_end": a,
                    "future_start": a,
                    "future_end": a + 1,
                    "extra": {"participant_id": person, "video_id": person},
                    "future_text_segments": [
                        {
                            "text_type": t,
                            "text": str(j),
                            "extra": {"original_start": a, "original_stop": a + 0.2},
                        }
                        for t in ("future_visual_caption", "future_audio_event_caption")
                    ],
                }
            )
    n = len(rows)
    manifest = root / "toy.jsonl"
    manifest.write_text("".join(json.dumps(r) + "\n" for r in rows))
    labels = root / "labels.pt"
    sha = file_sha256(manifest)
    torch.save(
        {"manifest": sha, "table": {str(i): torch.randn(96) for i in range(6)}}, labels
    )
    media = root / "v12" / "media"
    race = media / "race"
    race.mkdir(parents=True)
    cache = media / "cache.gz"
    d = {
        "x": torch.randn(n, 8, 3, 288).half(),
        "available": torch.ones(n, 8, 3, dtype=torch.bool),
        "base": torch.randn(n, 4, 192),
        "past": torch.randn(n, 60),
        "present": torch.ones(n, 3, dtype=torch.bool),
        "obs": torch.randn(n, 4, 60),
        "ok": torch.ones(n, 4, 3, dtype=torch.bool),
        "z": torch.randn(n, 4, 192),
        "z_ok": torch.ones(n, 4, dtype=torch.bool),
    }
    meta = {"mode": "media", "manifest": sha, "compressed": 11975516}
    with gzip.open(cache, "wb") as f:
        torch.save({"meta": meta, "records": records, "data": d, "proto": None}, f)
    _, meta, _ = load_views(cache)
    torch.save(
        {"plan": asdict(Plan()), "state": Recovery(Plan()).state_dict(), "meta": meta},
        race / "r8.pt",
    )
    (race / "selection.json").write_text(json.dumps({"best": "r8"}))
    out = root / "out"
    subprocess.run(
        ["bash", "scripts/run_v13.sh", root / "v12", out, "media"],
        env=dict(os.environ, MANIFEST=str(manifest), LABELS=str(labels)),
        check=True,
    )
    for path in ("events", "future"):
        report = json.loads((out / path / "report.json").read_text())
        assert report["cache"] == meta["sha"] and report["validation"]
    print("Synthetic CLI check passed. No real media scored.")


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as temp:
        run(Path(temp))
