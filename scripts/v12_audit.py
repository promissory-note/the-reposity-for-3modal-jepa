"""Independent restore, matched actor shifts and a fit-only mean latent control."""

import argparse
import json
from pathlib import Path

import torch
from torch.nn import functional as F

from tav_jepa.recovery_forecast import restore_adapter
from tav_jepa.training.checkpoint import file_sha256
from tav_jepa.training.recovery import evaluate, load_views, macro, mean_people, predict


def shift(d):
    # Shift complete past bundles together. Labels and masks stay in their original rows.
    index = torch.arange(len(d["actor"]))
    for p in d["actor"].unique():
        sel = d["actor"] == p
        index[sel] = index[sel].roll(1)
    return {
        k: (
            v[index]
            if k in {"base", "pbase", "x", "available", "past", "present"}
            else v
        )
        for k, v in d.items()
    }


@torch.no_grad()
def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cache", type=Path, required=True)
    p.add_argument("--folder", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    torch.set_num_threads(1)
    s, meta, proto = load_views(a.cache)
    fit, d = s["fit"], s["validation"]
    original = json.loads((a.folder / "report.json").read_text())
    if original["meta"] != meta:
        raise ValueError("wrong run")
    mu = F.normalize(
        (F.normalize(fit["z"], dim=-1) * fit["z_ok"][..., None]).sum(0), dim=-1
    )
    prior = 1 - (F.normalize(d["z"], dim=-1) * mu).sum(-1)
    stats = {
        "training_mean_cosine_error": macro(mean_people(prior, d["z_ok"], d["actor"])),
        "valid_slots": d["z_ok"].sum(0).tolist(),
        "valid_private": d["private_ok"].sum((0, 1)).tolist(),
    }
    for label in sorted({"full", "simple", original["best"]}):
        path = a.folder / (label + ".pt")
        pack = torch.load(path, weights_only=True, map_location="cpu")
        if pack["meta"] != meta or pack["name"] != label:
            raise ValueError("stale checkpoint")
        net = restore_adapter(pack)
        scored = evaluate(net, d, proto)
        for key in ("score", "latent"):
            if abs(scored[key] - original["validation"][label][key]) > 1e-6:
                raise ValueError("replay discrepancy")
        out = predict(net, d)
        mass = out["weights"].sum((0, 1))
        stats[label] = {
            "weights": (mass / mass.sum()).tolist(),
            "abs_gate": float(out["gate"].abs().mean()),
            "sha": file_sha256(path),
            "shift": evaluate(net, shift(d), proto, detail=False),
        }
    with a.out.open("x") as f:
        json.dump(stats, f, allow_nan=False, indent=2)
        f.write("\n")
    print(stats["training_mean_cosine_error"], stats["full"]["shift"]["score"])


if __name__ == "__main__":
    main()
