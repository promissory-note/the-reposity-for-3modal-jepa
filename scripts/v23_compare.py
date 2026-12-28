"""Compare final V23 metrics only after verifying identical evaluation and step order."""

import argparse
import json
from pathlib import Path


def compare(rows):
    control = rows[0]
    labels = set()
    summary = []
    for r in rows:
        cfg = r["config"]
        if cfg["smoke"] or cfg["steps"] != r["stats"]["steps"]:
            raise ValueError("incomplete study")
        for k in (
            "cache",
            "source",
            "anchor",
            "seed",
            "steps",
            "pair_hash",
            "stride",
            "horizon",
            "order",
            "small",
            "torch",
            "device",
        ):
            if cfg[k] != control["config"][k]:
                raise ValueError(f"unmatched {k}")
        if (
            r["stats"]["stream"] != control["stats"]["stream"]
            or r["search"]["target"] != control["search"]["target"]
        ):
            raise ValueError("different sample stream or search IDs")
        arm = cfg["arm"]
        if arm in labels:
            raise ValueError("duplicate arm")
        labels.add(arm)
        replay = r["replay"]["bounded_minus_continuous"]
        wrong = r["text_test"].get("wrong_minus_matched", {})
        h = r["horizon_metrics"]

        def fourth(key, h=h):
            return h[key]["av"][-1] if h[key]["n"] else None

        summary.append(
            {
                "arm": arm,
                "steps": cfg["steps"],
                "seed": cfg["seed"],
                "final_score": r["search"]["score"],
                "best_score": r["best_score"],
                "best_step": r["best_step"],
                "mse_1": h["mse"]["av"][0],
                "mse_4": fourth("mse"),
                "copy_gain_4": fourth("copy_gain"),
                "memory_gain_4": fourth("memory_gain"),
                "history_order_gain_4": fourth("order_gain"),
                "continuous_gain": replay.get("av", {}).get("macro"),
                "continuous_n": replay["n"],
                "text_pair": r["search"]["text"],
                "text_drop": r["search"]["drops"]["text"],
                "text_wrong_gap": wrong.get("macro"),
                "future_rank": r["search"]["spectra"]["5.future"]["rank"],
                "clip_rate": r["stats"]["clip_rate"],
                "peak_GiB": r["stats"]["peak_gib"],
                "seconds": r["stats"]["seconds"],
            }
        )
    return summary


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("runs", nargs="+", type=Path)
    args = p.parse_args()
    rows = compare(
        [json.loads((f / "result.json").read_text(encoding="utf8")) for f in args.runs]
    )
    print("| Metric | " + " | ".join(r["arm"] for r in rows) + " |")
    print("|---|" + "---:|" * len(rows))
    for k in rows[0]:
        if k != "arm":
            print(
                "| "
                + k
                + " | "
                + " | ".join("—" if r[k] is None else f"{r[k]:.9g}" for r in rows)
                + " |"
            )


if __name__ == "__main__":
    main()
