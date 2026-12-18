"""Offline EPIC onset labels, in a separate file that contains no model inputs."""

import argparse
import json
from pathlib import Path

import torch
from v9_audit import MANIFEST

from tav_jepa.training.checkpoint import file_sha256
from tav_jepa.training.teacher import local_llm
from tav_jepa.training.v13_events import read_manifest


@torch.no_grad()
def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--manifest", type=Path, default=MANIFEST)
    p.add_argument("--qwen", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    rows = read_manifest(a.manifest)
    names = sorted({event[1] for row in rows.values() for event in row["onsets"]})
    if not names or a.out.exists():
        p.error("no labels or output exists")
    vectors = local_llm(a.qwen, names, 96)
    pack = {
        "manifest": file_sha256(a.manifest),
        "model": file_sha256(a.qwen / "model.safetensors"),
        "table": vectors,
    }
    a.out.parent.mkdir(parents=True, exist_ok=True)
    with a.out.open("xb") as f:
        torch.save(pack, f)
    print(
        json.dumps(
            {"labels": len(names), "qwen": pack["model"], "manifest": pack["manifest"]}
        )
    )


if __name__ == "__main__":
    main()
