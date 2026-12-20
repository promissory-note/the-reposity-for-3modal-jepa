"""No-media smoke test: synthetic 16-source fixture with artificial teacher vectors."""

import sys
import json
import tempfile
import subprocess
from pathlib import Path
import torch
from tav_jepa.data.demo import demo_files
from tav_jepa.training.checkpoint import file_sha256


def make(root):
    manifest = demo_files(root / "media", train_sources=14)
    g = torch.Generator().manual_seed(137)
    labels = {}
    for line in manifest.read_text().splitlines():
        r = json.loads(line)
        labels[r["sample_id"]] = dict(
            split=r["split"],
            past=torch.randn(16, 192, generator=g),
            past_ok=torch.ones(16, dtype=torch.bool),
            onset=torch.randn(4, 192, generator=g),
            onset_ok=torch.ones(4, dtype=torch.bool),
            future=torch.randn(4, 192, generator=g),
            future_ok=torch.ones(4, dtype=torch.bool),
        )
    teacher = root / "teacher.pt"
    torch.save(
        dict(
            meta=dict(
                manifest=file_sha256(manifest),
                policy="completed",
                auxiliary_only=True,
                tokenizer=None,
                max_tokens=None,
                dim=192,
            ),
            labels=labels,
        ),
        teacher,
    )
    return manifest, teacher


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        manifest, teacher = make(root)
        subprocess.run(
            [
                sys.executable,
                "scripts/v16_evolve.py",
                "--manifest",
                str(manifest),
                "--teacher-cache",
                str(teacher),
                "--out",
                str(root / "demo"),
                "--steps",
                "6",
                "--rounds",
                "1",
                "--compact-demo",
            ],
            check=True,
        )
        print((root / "demo" / "guard.json").read_text())
