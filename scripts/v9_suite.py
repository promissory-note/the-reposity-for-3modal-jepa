"""Run the identical native QA protocol on V9 A/B without reusing V3 embeddings."""

import argparse
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

from v9_audit import ARMS, BASE
from v9_verify import verified


def run(name, *args):
    subprocess.run([sys.executable, "scripts/" + name + ".py", *args], check=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=Path("runs/v8"))
    p.add_argument("--objects", type=Path)
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    a.out.mkdir(exist_ok=False, parents=True)
    for name in ARMS:
        out = a.out / name
        world = verified(BASE / name / "model.pt", a.objects)
        with TemporaryDirectory(dir=a.out) as cache:
            for data in ("Train.jsonl", "Dev.jsonl", "book.zip", "sci.zip"):
                (Path(cache) / data).symlink_to((a.root / data).resolve(strict=True))
            run("science_cache", "--root", cache, "--world", world)
            run("v9_questions", "--root", cache, "--out", out)
            run(
                "v9_transfer",
                "--arc",
                a.root / "Blind.jsonl",
                "--heads",
                out,
                "--world",
                world,
                "--out",
                out / "transfer.json",
            )


if __name__ == "__main__":
    main()
