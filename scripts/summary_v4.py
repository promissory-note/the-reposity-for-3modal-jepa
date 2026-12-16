"""Re-evaluate the clock control on the 27 saved demo models and collate CPU experiments."""

import argparse
import json
from pathlib import Path
from statistics import mean

import torch

from tav_jepa.data.text_tokenizer import load_text_tokenizer
from tav_jepa.evaluation.clock import clock_control
from tav_jepa.evaluation.paired import group_summary, shifted_observations
from tav_jepa.experiment import loaders
from tav_jepa.forecast import load_world
from tav_jepa.models.observations import FEATURES, descriptors
from tav_jepa.training import prepare_batch
from tav_jepa.training.checkpoint import file_sha256


@torch.no_grad()
def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--runs", type=Path, required=True)
    p.add_argument("--frozen", type=Path)
    p.add_argument("--manifest", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    keys = "mse mse_text mse_audio mse_video U shift_minus_U constant_text constant_audio constant_video".split()
    sha = file_sha256(a.manifest)
    data = {
        "synthetic_baselines": {
            k: v["macro"]
            for k, v in json.loads(
                ((a.frozen or a.runs / "frozen") / "metrics.json").read_text()
            )["scores"].items()
            if k.endswith(("_prior", "_constant"))
        },
        "synthetic_manifest": sha,
        "steps": 50,
        "synthetic": {},
        "event_readout": {},
    }
    for variant in (
        "none",
        "horizon",
        "text",
        "both",
        "grid",
        "grid_horizon",
        "content",
        "residual",
        "content_residual",
    ):
        rows = []
        for seed in (42, 43, 44):
            root = a.runs / f"{variant}_{seed}"
            if seed == 42 and not root.exists():
                root = a.runs / variant
            stats = json.loads((root / "metrics.json").read_text())
            if (
                stats["manifest"] != sha
                or stats["steps"] != 50
                or stats["seed"] != seed
                or not stats["synthetic"]
                or stats["loss_nonfinite_micro_batches"]
                or stats["skipped_optimizer_steps"]
            ):
                raise ValueError(root)
            net = load_world(root / "model.pt")
            cfg = net.config
            tok = load_text_tokenizer(cfg)
            _, val = loaders(a.manifest, cfg)
            clocks = []
            windows = [
                json.loads(x)
                for x in (root / "validation.jsonl").read_text().splitlines()
            ]
            ids = [w["participant"] for w in windows]
            observed = []
            names = []
            for batch in val:
                b = prepare_batch(batch, tok, "cpu", cfg)
                output = net(b["context"], b["future"], compute_loss=False)
                names.extend(batch["sample_id"])
                observed.append(
                    (
                        net.observations(output.predictions.unified),
                        *descriptors(b["future"]),
                    )
                )
                clocks.extend(
                    clock_control(
                        net,
                        b["context"],
                        output.predictions.unified,
                        output.targets.unified,
                        output.targets.unified_mask,
                    )
                )
            if names != [w["sample"] for w in windows]:
                raise ValueError("validation order")
            shifted_observations(windows, observed)
            row = {k: stats["validation"][k]["participant"]["macro"] for k in keys}
            row.update(
                {
                    k: group_summary([c[k] for c in clocks], ids)["macro"]
                    for k in clocks[0]
                }
            )
            if abs(row["clock_U"] - row["clock_minus_full_U"] - row["U"]) > 1e-5:
                raise ValueError("check validation groups and final model")
            for m in FEATURES:
                k = "shift_minus_mse_" + m
                row[k] = group_summary([w[k] for w in windows], ids)["macro"]
            rows.append(row)
        data["synthetic"][variant] = {
            "seeds": dict(zip((42, 43, 44), rows, strict=True)),
            "mean": {k: mean(row[k] for row in rows) for k in rows[0]},
        }
        print(
            variant, *(round(v, 5) for v in data["synthetic"][variant]["mean"].values())
        )
    for path in sorted((a.runs / "events").glob("*/results.json")):
        data["event_readout"][path.parent.name] = json.loads(path.read_text())
    a.out.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
