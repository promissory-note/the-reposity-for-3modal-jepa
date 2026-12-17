"""Aggregate completed, paired V7 experiments without reselecting models."""

import argparse
import json
from collections import Counter
from pathlib import Path
from statistics import mean


def load(path):
    return json.loads(path.read_text())


def tri(root):
    results = {}
    common = None
    for seed in [42, 43, 44]:
        for variant in ("cosine", "prototype"):
            run = root / f"{variant}_{seed}"
            d = load(run / "metrics.json")
            m = load(run / "atg/metrics.json")
            check = (
                d["steps"],
                d["synthetic"],
                d["manifest"],
                d["config"]["hades"]["teacher_sha256"],
            )
            if (
                d["seed"] != seed
                or (common and check != common)
                or d["steps"] != (50 if d["synthetic"] else 400)
                or d["skipped_optimizer_steps"]
                or m["metadata"]["manifest"] != d["manifest"]
                or set(m["comparison"]) != {"audio", "video", "text"}
            ):
                raise ValueError("incomplete or unmatched training")
            common = check
            raw = {
                k: v["participant"]["macro"]
                for k, v in d["validation"].items()
                if isinstance(v, dict) and "participant" in v
            }
            result = {
                "mse": raw["mse"],
                "rank": d["window_rank"],
                "semantic": d["semantic"],
            }
            for name, record in m["comparison"].items():
                val = record["validation"]
                result[name] = {
                    "raw_mse": raw["mse_" + name],
                    "time_shift_minus_mse": raw["shift_minus_mse_" + name],
                    "chosen_source": record["source"],
                    "prior": val["prior"]["mse"],
                    "atg3": m["modalities"][name]["3.0"]["validation"]["selected"][
                        "mse"
                    ],
                    "chosen": val["selected"]["mse"],
                    "shift": val["shifted"]["mse"],
                }
            results[run.name] = result
    return {
        "synthetic": bool(common[1]),
        "steps": common[0],
        "teacher_sha": common[3],
        "manifest": common[2],
        "runs": results,
    }


def average(records, keys):
    return {k: mean(row[k] for row in records) for k in keys}


def aggregate(runs):
    if (
        len(
            {
                (r["data"], r["epochs"], json.dumps(r["metadata"], sort_keys=True))
                for r in runs
            }
        )
        != 1
    ):
        raise ValueError("incompatible runs")
    out = {"selected": dict(Counter(r["selected"] for r in runs))}
    score_keys = (
        "macro_nll",
        "macro_acc",
        "accuracy",
        "top3",
        "shift_acc",
        "shift_nll",
    )
    for name in [
        *runs[0]["validation"]["scores"],
        "train_selected",
        "fixed",
        "delayed",
    ]:
        rows = []
        for r in runs:
            held = r["validation"]
            if name in ("fixed", "delayed"):
                rows.append(held["replay"][name])
            else:
                rows.append(
                    held["scores"][r["selected"] if name == "train_selected" else name]
                )
        out[name] = average(rows, score_keys)
    out["unseen"] = {
        k: average(
            [r["validation"]["unseen"][k] for r in runs],
            ("gallery", "r1", "r5", "cosine"),
        )
        for k in ("linear", "student")
    }
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    paired = tri(a.root / "tri")
    runs = [load(a.root / f"run_{s}" / "scores.json") for s in [42, 43, 44]]
    if [r["seed"] for r in runs] != [42, 43, 44]:
        raise ValueError("wrong seeds")
    out = {
        "events": aggregate(runs),
        "seeds": runs,
        "tri": paired,
        "arc_float32": load(a.root / "arc32/scores.json"),
        "arc_int8": load(a.root / "arc/scores.json"),
    }
    a.out.write_text(json.dumps(out, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
