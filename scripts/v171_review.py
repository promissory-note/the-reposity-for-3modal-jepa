"""Aggregate locked actor comparisons. This program never changes the selected routes."""

import argparse
import json
import math
from pathlib import Path

import torch
from tav_jepa.training.checkpoint import file_sha256
from v171_confirm import GROUPS


def summarize(rows):
    actors = set()
    worlds = {(r["world"], r["route_sha"]) for r in rows.values()}
    if len(worlds) != 1 or set(rows) != set(GROUPS):
        raise ValueError("incomplete or mismatched results")
    for key, row in rows.items():
        if list(GROUPS[key]) != row["actors"] or actors.intersection(row["actors"]):
            raise ValueError("wrong or repeated actors")
        actors.update(row["actors"])
        for k in ("v17", "no_jepa", "v171"):
            if row[k]["n"] != 12 * len(row["actors"]):
                raise ValueError("incomplete actor")
    n = 12 * len(actors)
    totals = {
        k: sum(r[k]["correct"] for r in rows.values())
        for k in ("v17", "v171", "no_jepa")
    }
    summary = {
        "n": n,
        "actors": len(actors),
        "correct": totals,
        "release": False,
        "default": "v17",
    }
    for k, baseline in [("paired", "v17"), ("against_muted", "no_jepa")]:
        changes = []
        for r in rows.values():
            diff = r[k]["correct_change"]
            if (
                len(diff) != len(r["actors"])
                or any(abs(v) > 12 for v in diff)
                or sum(diff) != r["v171"]["correct"] - r[baseline]["correct"]
            ):
                raise ValueError("wrong actor deltas")
            changes.extend(diff)
        diff = torch.tensor(changes, dtype=torch.float)
        picks = torch.randint(
            len(diff), (20000, len(diff)), generator=torch.Generator().manual_seed(2027)
        )
        ci = (diff[picks].mean(1) / 12).quantile(torch.tensor([0.025, 0.975])).tolist()
        w, l = int((diff > 0).sum()), int((diff < 0).sum())
        p = min(
            1.0,
            2 * sum(math.comb(w + l, i) for i in range(min(w, l) + 1)) / 2 ** (w + l),
        )
        summary[k] = {
            "wins": w,
            "losses": l,
            "ties": len(diff) - w - l,
            "actor_interval": ci,
            "sign_p": p,
            "gain": sum(changes) / n,
        }
    return summary


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--reports", type=Path, default=Path("reports/v17_1"))
    p.add_argument(
        "--routes", type=Path, default=Path("weights/hades_v17_1/experimental.pt")
    )
    a = p.parse_args()
    digest = file_sha256(a.routes)
    rows = {k: json.loads((a.reports / (k + ".json")).read_text()) for k in GROUPS}
    if any(r["route_sha"] != digest for r in rows.values()):
        raise ValueError("wrong reader digest")
    print(json.dumps(summarize(rows), indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
