"""Compare one complete training run with prior-only and clock controls on identical windows."""

import argparse
import json
from pathlib import Path

from tav_jepa.evaluation.clock import content_evidence


def read(folder, name):
    return json.loads((folder / name).read_text())


def windows(folder):
    rows = [
        json.loads(s) for s in (folder / "validation.jsonl").read_text().splitlines()
    ]
    keys = {(r["sample"], r["participant"], r["video"], r["t"]) for r in rows}
    if len(keys) != len(rows):
        raise ValueError("duplicate windows")
    return keys, rows


def check(run, frozen, steps, seed):
    data = read(run, "metrics.json")
    base = read(frozen, "metrics.json")
    meta = base["metadata"]
    if (
        data["manifest"] != meta["manifest"]
        or data["tokenizer"] != meta["tokenizer"]
        or data["config"]["data"]["annotation_policy"] != meta["policy"]
        or data["steps"] != steps
        or data["seed"] != seed
        or data["train_summary"]["interrupted"]
        or data["loss_nonfinite_micro_batches"]
        or data["skipped_optimizer_steps"]
        or data.get("reserved", 0) > 7.2 * 2**30
        or not data["train_triple_presentations"]
    ):
        raise ValueError("incomplete or incompatible result")
    ids, rows = windows(run)
    original, priors = windows(frozen)
    if ids != original:
        raise ValueError("coverage mismatch")
    val = data["validation"]
    if "shift_minus_mse_text" not in val:
        raise ValueError(
            "This result predates V4 time controls. Re-evaluate it before comparison."
        )
    result = {
        **content_evidence(val),
        "rank": data["window_rank"],
        "steps": steps,
        "seed": seed,
        "semantic": data.get("semantic"),
        "reserved_GiB": data.get("reserved", 0) / 2**30,
    }
    for key in ("clock_cosine", "clock_minus_full_U", "shift_minus_U"):
        result[key] = val[key]["participant"]["macro"]
    for m in ("text", "audio", "video"):
        if {r["sample"] for r in rows if r["mse_" + m] is not None} != {
            r["sample"] for r in priors if r[m + "_prior"] is not None
        }:
            raise ValueError("label coverage mismatch")
        raw = val["mse_" + m]["participant"]["macro"]
        other = {
            k: base["scores"][m + "_" + k]["macro"]
            for k in ("prior", "past_constant", "constant")
        }
        if abs(other["constant"] - val["constant_" + m]["participant"]["macro"]) > 1e-5:
            raise ValueError("training observations changed")
        result[m] = dict(
            mse=raw,
            **other,
            minus_best_baseline=raw - min(other.values()),
            shift_minus_mse=val["shift_minus_mse_" + m]["participant"]["macro"],
        )
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run", type=Path, required=True)
    p.add_argument("--frozen", type=Path, required=True)
    p.add_argument("--steps", type=int, required=True)
    p.add_argument("--seed", type=int, required=True)
    a = p.parse_args()
    result = check(a.run, a.frozen, a.steps, a.seed)
    text = json.dumps(result, indent=2, allow_nan=False)
    (a.run / "comparison.json").write_text(text + "\n")
    print(text)
