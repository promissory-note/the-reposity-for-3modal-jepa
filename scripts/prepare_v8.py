"""Verify V8 inputs by SHA-256. Only --download permits fetching missing files."""

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile

from prepare_v7 import ARC, QWEN, fetch, verify

BOOK = "https://ai2-public-datasets.s3.amazonaws.com/open-book-qa/OpenBookQA-V1-Sep2018.zip"
SCI = "https://ai2-public-datasets.s3.amazonaws.com/sciq/SciQ.zip"
MINI = "https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2/resolve/main/"
REPORTS = Path(__file__).resolve().parents[1] / "reports"


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=Path("runs/v8"))
    p.add_argument(
        "--reuse",
        type=Path,
        default=Path("runs/v7"),
        help="Reuse verified ARC splits and Qwen files",
    )
    p.add_argument("--qwen", action="store_true")
    p.add_argument(
        "--data-only",
        action="store_true",
        help="Omit MiniLM for retrieval-only deployment",
    )
    p.add_argument("--download", action="store_true")
    a = p.parse_args()
    ref = json.loads((REPORTS / "HADES_V8_BASE.json").read_text())["metadata"]
    expected = dict(ref["dataset"])
    if not a.data_only:
        expected.update({"mini/" + k: v for k, v in ref["mini"].items()})
    if a.qwen:
        lm = json.loads((REPORTS / "HADES_V8_TRANSFER.json").read_text())["lm"]
        expected.update({"qwen/" + k: v for k, v in lm["model"].items()})
    a.root.mkdir(exist_ok=True, parents=True)
    with TemporaryDirectory(dir=a.root) as folder:
        arc = Path(folder) / "arc.zip"
        for name, digest in expected.items():
            path = a.root / name
            prior = a.reuse / name
            if not path.exists() and (prior.is_file() or a.download):
                temp = Path(folder) / name
                temp.parent.mkdir(exist_ok=True, parents=True)
                if prior.is_file():
                    verify(prior, digest)
                    temp = prior
                elif name.endswith(".jsonl"):
                    if not arc.exists():
                        fetch(ARC, arc)
                    with ZipFile(arc) as z:
                        temp.write_bytes(
                            z.read(
                                "ARC-V1-Feb2018-2/ARC-Challenge/ARC-Challenge-" + name
                            )
                        )
                elif name.endswith(".zip"):
                    fetch({"book.zip": BOOK, "sci.zip": SCI}[name], temp)
                else:
                    fetch(
                        (MINI if name.startswith("mini/") else QWEN) + temp.name, temp
                    )
                verify(temp, digest)
                path.parent.mkdir(exist_ok=True, parents=True)
                path.hardlink_to(temp)
            verify(path, digest)
            print("verified", name)


if __name__ == "__main__":
    main()
