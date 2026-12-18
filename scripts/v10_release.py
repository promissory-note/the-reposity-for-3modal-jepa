"""Package the selected two-view QA heads. The V9 world and lexical table stay separate on disk."""

import argparse
import json
from pathlib import Path

import torch
from science_train import read
from v10_inputs import LEX

from tav_jepa.training.checkpoint import file_sha256


def package(folder, out):
    report = json.loads((folder / "search.json").read_text())
    if report["lexicon"] != file_sha256(LEX):
        raise ValueError("incompatible student")
    data = {"heads": [], "source": report["source"], "lexicon": report["lexicon"]}
    for seed in report["seeds"]:
        key = f"reinvest_{seed}"
        x = read(folder / f"{key}.pt")
        if (
            x["view"] != "reinvest"
            or x["source"] != report["source"]
            or x["accepted"] != report["races"][key]["gate"]["accepted"]
        ):
            raise ValueError("mismatched training artifact")
        torch.testing.assert_close(
            data.setdefault("frame", x["frame"]), x["frame"], atol=0, rtol=0
        )
        head = x["heads"][int(x["accepted"])]
        if sum(t.numel() for t in head["state"].values()) != 24704:
            raise ValueError("unexpected QA parameter count")
        data["heads"].append(head)
    out.parent.mkdir(exist_ok=True, parents=True)
    with out.open("xb") as f:
        torch.save(data, f)
    print(out, file_sha256(out))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--folder", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    package(a.folder, a.out)
