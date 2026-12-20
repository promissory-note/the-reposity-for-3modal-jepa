"""CPU only. Evaluate both original V16 worlds without loading either model.pt."""

import argparse
import gzip
import json
import subprocess
import sys
from pathlib import Path

import torch
import v17_events
from v17_reader import WEIGHT_SHA, load, race
from v17_world import CONTROL

from tav_jepa.training.checkpoint import file_sha256

WORLDS = {
    "control": CONTROL,
    "candidate": "0e39b56691cf67c3513b4ba1f0b0fafa285f90af044b3910ae23b79ea72ca956",
}


def find(root, source):
    found = {}
    for path in sorted(root.rglob("*.gz")):
        with gzip.open(path, "rb") as f:
            pack = torch.load(f, map_location="cpu", weights_only=True)
        meta = pack.get("meta", {})
        mode = meta.get("mode")
        if mode in ("crema", "text", "media") and meta.get("source") == source:
            if mode in found and file_sha256(found[mode]) != file_sha256(path):
                raise ValueError("ambiguous " + mode + " cache")
            found[mode] = path
        del pack
    if "crema" not in found:
        raise ValueError("no CREMA cache bound to " + source + " in " + str(root))
    return found


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--previous", type=Path, default=Path("runs/v16_20261220_141444"))
    p.add_argument("--clips", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--labels", type=Path)
    p.add_argument("--qwen", type=Path)
    a = p.parse_args()
    torch.set_num_threads(1)
    caches = {
        name: find(a.previous / "downstream" / name, sha)
        for name, sha in WORLDS.items()
    }
    a.out.mkdir(parents=True, exist_ok=False)
    head = Path("weights/hades_v13/phonetic.pt")
    summary = {"release": False, "worlds": {}}
    targets = None
    for name, paths in caches.items():
        out = a.out / name
        out.mkdir()
        splits, meta = load(paths["crema"], a.clips, head)
        this = [(v["future"], v["copy"]) for v in splits.values()]
        if targets is not None and not all(
            torch.equal(x, y)
            for pair, other in zip(targets, this, strict=True)
            for x, y in zip(pair, other, strict=True)
        ):
            raise ValueError("different CREMA targets")
        targets = this
        r = race(splits, out)
        r.update(
            source=meta["source"],
            cache=meta["sha"],
            head=WEIGHT_SHA,
            participants=meta["participants"],
        )
        (out / "report.json").write_text(json.dumps(r, allow_nan=False, indent=2))
        summary["worlds"][name] = dict(
            source=r["source"],
            selected=r["selected"],
            plan=r["plan"],
            validation=r["validation"],
        )
        print(name, r["selected"], flush=True)
    (a.out / "speech.json").write_text(json.dumps(summary, allow_nan=False, indent=2))
    labels = a.labels
    if not labels and a.qwen:
        labels = a.out / "targets.pt"
        subprocess.run(
            [
                sys.executable,
                "scripts/v13_targets.py",
                "--qwen",
                str(a.qwen),
                "--out",
                str(labels),
            ],
            check=True,
        )
    for name, paths in caches.items():
        for mode in ("media", "text"):
            if mode not in paths or not labels:
                summary["worlds"][name][mode] = "missing cache or labels"
                continue
            out = a.out / name / mode
            v17_events.run(
                paths[mode], Path("data/real/stage26_trainval.jsonl"), labels, out
            )
            summary["worlds"][name][mode] = json.loads(
                (out / "report.json").read_text()
            )
    (a.out / "summary.json").write_text(json.dumps(summary, allow_nan=False, indent=2))
    print(a.out / "summary.json")


if __name__ == "__main__":
    main()
