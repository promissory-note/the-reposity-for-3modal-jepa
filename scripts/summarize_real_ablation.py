"""Aggregate real ablation runs into a JSON/Markdown summary."""

from __future__ import annotations

import argparse
import json
from pathlib import Path


def _pick(validation, key):
    entry = validation.get(key)
    if isinstance(entry, dict):
        if "participant" in entry and isinstance(entry["participant"], dict):
            return entry["participant"].get("macro")
        if "macro" in entry:
            return entry.get("macro")
    return None


def summarize(root: Path):
    rows = []
    for run_dir in sorted(p for p in root.iterdir() if p.is_dir()):
        metrics_path = run_dir / "metrics.json"
        if not metrics_path.is_file():
            continue
        d = json.loads(metrics_path.read_text())
        cfg = d.get("config", {})
        training = d.get("train_summary", {})
        val = d.get("validation", {})
        row = {
            "run": run_dir.name,
            "memory": cfg.get("model", {}).get("time_memory"),
            "cross": cfg.get("loss", {}).get("cross"),
            "seed": d.get("seed"),
            "steps": d.get("steps"),
            "synthetic": d.get("synthetic"),
            "train_seconds": d.get("train_seconds"),
            "best_validation_loss": d.get("best_validation_loss"),
            "early_stopped": d.get("early_stopped"),
            "skipped_steps": d.get("skipped_optimizer_steps"),
            "nonfinite_micro": d.get("loss_nonfinite_micro_batches"),
            "train_presentations": d.get("train_presentations"),
            "train_triple_presentations": d.get("train_triple_presentations"),
            "peak_allocated_mib": round(d.get("allocated", 0) / 1024**2, 1)
            if d.get("allocated") is not None
            else None,
            "peak_reserved_mib": round(d.get("reserved", 0) / 1024**2, 1)
            if d.get("reserved") is not None
            else None,
            "auto_batch": d.get("auto_batch"),
            "val_mse_macro": _pick(val, "mse"),
            "val_U_macro": _pick(val, "U"),
            "val_C_train_macro": _pick(val, "C_train"),
            "val_shift_minus_U": _pick(val, "shift_minus_U"),
            "val_shift_minus_C_train": _pick(val, "shift_minus_C_train"),
        }
        report_path = run_dir / "rich_eval_validation" / "report.json"
        if report_path.is_file():
            report = json.loads(report_path.read_text())
            m = report.get("metrics", {})
            row["rich_eval"] = {
                "checkpoint": report.get("checkpoint"),
                "U": m.get("U", {}).get("macro") if m.get("U") else None,
                "C_train": m.get("C_train", {}).get("macro") if m.get("C_train") else None,
                "cosine": m.get("cosine", {}).get("macro") if m.get("cosine") else None,
                "centered_cosine": m.get("centered_cosine", {}).get("macro")
                if m.get("centered_cosine")
                else None,
                "mse": m.get("mse", {}).get("macro") if m.get("mse") else None,
                "target_rank": (report.get("collapse", {}).get("target") or {}).get("effective_rank"),
                "pred_rank": (report.get("collapse", {}).get("prediction") or {}).get("effective_rank"),
                "target_std": (report.get("collapse", {}).get("target") or {}).get("mean_std"),
                "pred_std": (report.get("collapse", {}).get("prediction") or {}).get("mean_std"),
                "horizon_U": [h.get("U") for h in report.get("horizons", [])],
                "horizon_cosine": [h.get("cosine") for h in report.get("horizons", [])],
                "drop_mean": {
                    k: (v.get("macro") if isinstance(v, dict) else None)
                    for k, v in m.get("cross_modal_drop_mean", {}).items()
                },
            }
        rows.append(row)
    return rows


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=Path("runs/real_ablation"))
    parser.add_argument("--output-json", type=Path, default=Path("reports/real_ablation_summary.json"))
    parser.add_argument("--output-md", type=Path, default=Path("reports/real_ablation_summary.md"))
    args = parser.parse_args()
    rows = summarize(args.root)
    args.output_json.parent.mkdir(parents=True, exist_ok=True)
    args.output_json.write_text(json.dumps(rows, indent=2) + "\n")
    lines = [
        "| run | memory | cross | steps | sec | best_val | val_U | val_C | val_MSE | peak MiB | pred_rank | target_rank |",
        "|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in rows:
        rich = r.get("rich_eval", {})
        def f(v, nd=4):
            return "" if v is None else (f"{v:.{nd}f}" if isinstance(v, float) else str(v))
        lines.append(
            "| {run} | {memory} | {cross} | {steps} | {sec} | {bvl} | {U} | {C} | {mse} | {peak} | {pr} | {tr} |".format(
                run=r["run"],
                memory=r["memory"],
                cross=r["cross"],
                steps=r["steps"],
                sec=f(r["train_seconds"], 1),
                bvl=f(r["best_validation_loss"], 4),
                U=f(rich.get("U") or r["val_U_macro"]),
                C=f(rich.get("C_train") or r["val_C_train_macro"]),
                mse=f(rich.get("mse") or r["val_mse_macro"]),
                peak=r["peak_allocated_mib"],
                pr=f(rich.get("pred_rank"), 2),
                tr=f(rich.get("target_rank"), 2),
            )
        )
    args.output_md.write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
