"""Matched controls with a shared synthetic manifest. Run with PYTHONPATH=src."""

import argparse
import json
from pathlib import Path
from statistics import mean, stdev

from tav_jepa.data.demo import demo_files
from tav_jepa.experiment import run
from tav_jepa.training.evolution import proposals


def compare(folder, steps):
    folder.mkdir(parents=True, exist_ok=False)
    path = demo_files(folder / "inputs")
    results, history = {}, []
    for mode, cross in (
        ("off", 0.0),
        ("gate", 0.0),
        ("liquid", 0.0),
        ("off", 0.1),
        ("gate", 0.1),
        ("liquid", 0.1),
    ):
        group = mode if not cross else mode + "_cross"
        rows = []
        for seed in (42, 43, 44):
            opts = argparse.Namespace(
                small=True,
                seed=seed,
                memory=mode,
                layers=1,
                cross=cross,
                device="cpu",
                policy="verified",
                manifest=path,
                tokenizer=None,
                out=folder / f"{group}_{seed}",
                steps=steps,
                shadow=(group == "liquid"),
                demo=True,
            )
            data = run(opts)
            val = data["validation"]
            scores = {k: v["participant"]["macro"] for k, v in val.items()}
            rows.append(
                {
                    "seed": seed,
                    "online": data["online"],
                    "seconds": data["train_seconds"],
                    "shadow": data.get("shadow"),
                    "scores": scores,
                }
            )
        mse = {str(row["seed"]): row["scores"]["mse"] for row in rows}
        results[group] = {
            "mean": mean(mse.values()),
            "sd": stdev(mse.values()),
            "runs": rows,
        }
        history.append(
            {
                "protocol": f"generated-v2-{steps}",
                "split": "val",
                "memory": mode,
                "layers": 1,
                "cross": cross,
                "mse": mse,
                "round": 0,
            }
        )
    summary = {
        "dataset": "generated AV + timed color words",
        "steps": steps,
        "results": results,
        "proxy": proposals(history),
    }
    (folder / "history.json").write_text(json.dumps(history, indent=2))
    (folder / "summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    p.add_argument("--steps", type=int, default=12)
    args = p.parse_args()
    compare(args.folder, args.steps)
