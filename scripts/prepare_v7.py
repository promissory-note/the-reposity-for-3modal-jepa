"""Verify local public V7 inputs. --download fetches only missing files over HTTPS."""

import argparse
import json
import shutil
from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.request import urlopen
from zipfile import ZipFile

from tav_jepa.training.checkpoint import file_sha256

CSV = "https://raw.githubusercontent.com/epic-kitchens/epic-kitchens-100-annotations/master/EPIC_100_train.csv"
ARC = "https://ai2-public-datasets.s3.amazonaws.com/arc/ARC-V1-Feb2018.zip"
QWEN = "https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct/resolve/7ae557604adf67be50417f59c2c2f167def9a775/"


def verify(path, sha):
    if file_sha256(path) != sha:
        raise ValueError(f"wrong SHA-256 for {path}, leaving existing inputs unchanged")


def fetch(url, dest):
    with urlopen(url, timeout=180) as connection, dest.open("xb") as out:
        shutil.copyfileobj(connection, out, 1024 * 1024)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=Path("runs/v7"))
    p.add_argument("--download", action="store_true")
    a = p.parse_args()
    d = json.loads(
        (Path(__file__).resolve().parents[1] / "reports/HADES_V7.json").read_text()
    )
    arc = d["arc_float32"]
    expected = {
        "train.csv": d["seeds"][0]["data"],
        "Dev.jsonl": arc["dev_sha"],
        "Train.jsonl": arc["train_sha"],
    }
    expected.update({"qwen/" + k: v for k, v in arc["model"]["model"].items()})
    a.root.mkdir(exist_ok=True, parents=True)
    with TemporaryDirectory(dir=a.root) as folder:
        archive = Path(folder) / "arc.zip"
        for name, sha in expected.items():
            path = a.root / name
            if not path.exists() and a.download:
                temp = Path(folder) / path.name
                if path.suffix == ".jsonl":
                    if not archive.exists():
                        fetch(ARC, archive)
                    with ZipFile(archive) as z:
                        temp.write_bytes(
                            z.read(
                                "ARC-V1-Feb2018-2/ARC-Challenge/ARC-Challenge-" + name
                            )
                        )
                else:
                    fetch(CSV if name == "train.csv" else QWEN + path.name, temp)
                verify(temp, sha)
                path.parent.mkdir(exist_ok=True, parents=True)
                path.hardlink_to(temp)
            verify(path, sha)
            print("verified", name)


if __name__ == "__main__":
    main()
