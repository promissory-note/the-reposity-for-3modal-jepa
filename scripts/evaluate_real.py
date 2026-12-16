"""Evaluate a V2 checkpoint on a real split and write rich metrics."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

from tav_jepa.config import load_config, resolve_path
from tav_jepa.data.dataset import TavJepaDataset, make_dataloader
from tav_jepa.data.text_tokenizer import load_text_tokenizer
from tav_jepa.evaluation.real_report import evaluate_split, training_summary
from tav_jepa.models import JepaCore


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--split", choices=("validation", "test"), default="validation")
    parser.add_argument("--manifest", type=Path, default=Path("data/real/stage26_trainval.jsonl"))
    parser.add_argument("--test-manifest", type=Path, default=Path("data/real/stage26_test.jsonl"))
    parser.add_argument("--policy", choices=("verified", "completed"), default="completed")
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--num-workers", type=int, default=2)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--train-metrics", type=Path, default=None)
    args = parser.parse_args()

    payload = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    cfg = payload["config"]
    cfg["data"]["annotation_policy"] = args.policy
    tokenizer = load_text_tokenizer(cfg)
    device = torch.device(args.device)
    model = JepaCore(cfg)
    model.load_state_dict(payload["model"], strict=True)
    model.to(device).eval()

    eval_manifest = args.manifest if args.split == "validation" else args.test_manifest
    train_ds = TavJepaDataset(args.manifest, cfg, split="train")
    eval_ds = TavJepaDataset(eval_manifest, cfg, split=args.split)
    train_loader = make_dataloader(
        train_ds, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers
    )
    eval_loader = make_dataloader(
        eval_ds, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers
    )
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    report = evaluate_split(
        model, train_loader, eval_loader, tokenizer, device, args.output_dir, split=args.split
    )
    report["checkpoint"] = str(args.checkpoint)
    report["checkpoint_step"] = payload.get("global_step")
    metrics_path = args.train_metrics
    if metrics_path is None:
        candidate = args.checkpoint.resolve().parent.parent / "metrics.json"
        if candidate.is_file():
            metrics_path = candidate
    if metrics_path is not None:
        report["training"] = training_summary(metrics_path)
    if device.type == "cuda":
        report["eval_peak_allocated_mib"] = round(
            torch.cuda.max_memory_allocated(device) / 1024**2, 1
        )
    (args.output_dir / "report.json").write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n"
    )
    metrics = report["metrics"]
    summary = {
        "split": args.split,
        "windows": report["windows"],
        "U": metrics["U"]["macro"] if metrics["U"] else None,
        "C_train": metrics["C_train"]["macro"] if metrics["C_train"] else None,
        "cosine": metrics["cosine"]["macro"] if metrics["cosine"] else None,
        "centered_cosine": metrics["centered_cosine"]["macro"] if metrics["centered_cosine"] else None,
        "mse": metrics["mse"]["macro"] if metrics["mse"] else None,
    }
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
