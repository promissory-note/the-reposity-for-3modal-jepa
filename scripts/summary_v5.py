"""Verify matched runs and summarize the four neural interventions."""

import argparse
import json
from pathlib import Path
from statistics import mean

VARIANTS = ("base", "add", "cp", "float")
METRICS = (
    "mse",
    "mse_text",
    "mse_audio",
    "mse_video",
    "U",
    "shift_minus_U",
    "clock_minus_full_U",
    "clock_cosine",
    "shift_minus_mse_text",
    "shift_minus_mse_audio",
    "shift_minus_mse_video",
)


def aggregate(root, seeds, steps):
    rows = {v: {} for v in VARIANTS}
    reference = None
    for seed in seeds:
        for v in VARIANTS:
            path = root / f"{v}_{seed}"
            data = json.loads((path / "metrics.json").read_text())
            if (
                data["steps"] != steps
                or data["seed"] != seed
                or data["train_summary"]["interrupted"]
                or data["loss_nonfinite_micro_batches"]
                or data["skipped_optimizer_steps"]
                or not data["train_triple_presentations"]
                or data.get("reserved", 0) > 7.2 * 2**30
            ):
                raise ValueError(f"incomplete run {path}")
            cfg = data["config"]
            hades = cfg["hades"]
            intervention = hades.pop("tensor_reader", None)
            if (
                v == "base"
                and intervention is not None
                or v != "base"
                and intervention
                != {
                    "additive": v == "add",
                    "rank": 8,
                    "order": 3,
                    "bits": 0 if v == "float" else 3,
                }
            ):
                raise ValueError(f"unexpected circuit {path}")
            cfg["project"].pop("seed")
            windows = [
                json.loads(s)
                for s in (path / "validation.jsonl").read_text().splitlines()
            ]
            keys = [
                (
                    w["sample"],
                    w["participant"],
                    w["t"],
                    w["target_text"],
                    w["target_video"],
                    w["target_audio"],
                )
                for w in windows
            ]
            check = (
                data["manifest"],
                data["tokenizer"],
                data["synthetic"],
                cfg,
                keys,
                data["train_presentations"],
            )
            if reference is None:
                reference = check
            if check != reference:
                raise ValueError(f"unmatched training or validation {path}")
            row = {k: data["validation"][k]["participant"]["macro"] for k in METRICS}
            row["online_parameters"] = data["online"]
            rows[v][seed] = row
    means = {
        v: {
            k: mean(row[k] for row in entries.values())
            if all(row[k] is not None for row in entries.values())
            else None
            for k in entries[seeds[0]]
        }
        for v, entries in rows.items()
    }
    if len({means[v]["online_parameters"] for v in VARIANTS[1:]}) != 1:
        raise ValueError("unmatched parameter counts")
    wins = {
        v: sum(rows["cp"][s]["mse"] < rows[v][s]["mse"] for s in seeds)
        for v in ("base", "add", "float")
    }
    return {
        "synthetic": reference[2],
        "manifest": reference[0],
        "teacher": reference[3]["hades"]["teacher_sha256"],
        "steps": steps,
        "validation_windows": len(reference[4]),
        "cp_paired_wins_mse": wins,
        "mean": means,
        "seeds": rows,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", required=True, type=Path)
    parser.add_argument("--steps", type=int, required=True)
    parser.add_argument("--seeds", type=int, nargs="+", required=True)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    result = aggregate(args.root, args.seeds, args.steps)
    args.out.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    print({k: v["mse"] for k, v in result["mean"].items()})
    print("CP wins", result["cp_paired_wins_mse"])
