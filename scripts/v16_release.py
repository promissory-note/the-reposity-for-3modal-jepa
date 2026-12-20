"""Compare two independently measured scorecards. No checkpoint is ever overwritten."""

import argparse
import json
from pathlib import Path

from tav_jepa.training.v16_score import RELEASE, gate, score
from tav_jepa.training.checkpoint import file_sha256
from v16_budget import BUDGET


def compare(parent, challenger):
    required = {"metrics", "world_sha", "evaluation_sha", "online_parameters", "split"}
    for row in (parent, challenger):
        if set(row) != required or row["split"] != "release_guard":
            raise ValueError("only complete release_guard scorecards are eligible")
        for k in ("world_sha", "evaluation_sha"):
            if len(row[k]) != 64 or set(row[k]) - set("0123456789abcdef"):
                raise ValueError("bad digest")
        if row["online_parameters"] != BUDGET[0]:
            raise ValueError("release requires the exact world budget")
    if (
        parent["evaluation_sha"] != challenger["evaluation_sha"]
        or parent["world_sha"] == challenger["world_sha"]
    ):
        raise ValueError("require distinct worlds and the same evaluation")
    before, after = parent["metrics"], challenger["metrics"]
    decision = gate(after, before, release=True)
    return dict(
        parent=score(before, RELEASE),
        candidate=score(after, RELEASE),
        decision=decision,
        selected_sha=(challenger if decision["accepted"] else parent)["world_sha"],
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for k in ("parent", "candidate", "evaluation", "out"):
        p.add_argument("--" + k, required=True, type=Path)
    a = p.parse_args()
    rows = [json.loads(f.read_text()) for f in (a.parent, a.candidate)]
    if rows[0]["evaluation_sha"] != file_sha256(a.evaluation):
        p.error("evaluation protocol or data split mismatch")
    result = compare(*rows)
    with a.out.open("x") as f:
        json.dump(result, f, allow_nan=False, indent=2)
