"""Audit real EPIC window decoding, text filtering, and modality masks on V2."""

from __future__ import annotations

import argparse
import json
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

from tav_jepa.config import load_config, resolve_path
from tav_jepa.data.audio_processor import decode_audio_window
from tav_jepa.data.dataset import TavJepaDataset, collate, make_dataloader
from tav_jepa.data.video_cache import cache_key
from tav_jepa.data.video_processor import decode_video_window
from tav_jepa.data.text_tokenizer import load_text_tokenizer
from tav_jepa.training.batch import prepare_batch


def _dataset_stats(manifest, config, tokenizer, split, batch_size=8):
    ds = TavJepaDataset(manifest, config, split=split)
    loader = make_dataloader(ds, batch_size=batch_size, shuffle=False)
    counts = defaultdict(int)
    n = 0
    for batch in loader:
        prepared = prepare_batch(batch, tokenizer, "cpu", config)
        b = prepared["has_context"].shape[0]
        n += b
        counts["windows"] += b
        for side, key in (("context", "has_context"), ("future", "has_future")):
            for m in ("text", "audio", "video"):
                counts[f"{side}_{m}"] += int((prepared[side][m]["attention_mask"].any(1)).sum())
        for name in (
            "has_context",
            "has_future",
            "triple_modal_observed",
            "training_eligible",
            "video_audio_pretrain_eligible",
            "text_supervision_available",
            "triple_modal_training_eligible",
            "decoder_supervision_eligible",
        ):
            counts[name] += int(prepared[name].sum())
    result = {k: int(v) for k, v in counts.items()}
    result["windows"] = n
    result["ratios"] = {
        f"{k}_ratio": (v / n if n else None)
        for k, v in result.items()
        if k not in ("windows", "ratios") and isinstance(v, (int, float))
    }
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--trainval-manifest", type=Path, default=Path("data/real/stage26_trainval.jsonl"))
    parser.add_argument("--test-manifest", type=Path, default=Path("data/real/stage26_test.jsonl"))
    parser.add_argument("--output", type=Path, default=Path("reports/REAL_DATA_DECODE_AUDIT.json"))
    parser.add_argument("--video-samples", type=int, default=12)
    parser.add_argument("--skip-all-audio", action="store_true")
    args = parser.parse_args()

    cfg = load_config(
        "configs/stage26_jepa_26m.yaml",
        "configs/causal_v2.yaml",
        "configs/real_stage26.yaml",
    )
    tokenizer = load_text_tokenizer(cfg)
    report = {"config": {"policy": cfg["data"]["annotation_policy"], "video_cache": cfg["data"]["processing"].get("video_cache")}}

    # 1. Cache coverage & full-split mask statistics.
    split_stats = {}
    for split in ("train", "validation"):
        split_stats[split] = _dataset_stats(args.trainval_manifest, cfg, tokenizer, split)
    split_stats["test"] = _dataset_stats(args.test_manifest, cfg, tokenizer, "test")
    report["batch_stats"] = split_stats

    # 2. Full audio decode coverage for every window (audio is cheap to decode).
    if not args.skip_all_audio:
        audio = {}
        for split, manifest in (("train", args.trainval_manifest), ("validation", args.trainval_manifest), ("test", args.test_manifest)):
            ds = TavJepaDataset(manifest, cfg, split=split)
            valid_ctx = valid_fut = 0
            cover_ctx = []
            cover_fut = []
            started = time.perf_counter()
            for record in ds.records:
                if not record.audio_valid:
                    continue
                path = resolve_path(record.original_audio_path) if record.original_audio_path else None
                for side, start, end in (("context", record.context_start, record.context_end), ("future", record.future_start, record.future_end)):
                    decoded = decode_audio_window(path, start, end, int(cfg["data"]["audio_sample_rate"]), float(cfg["data"]["processing"]["min_audio_coverage"]))
                    if side == "context":
                        valid_ctx += int(decoded.valid)
                        cover_ctx.append(decoded.coverage)
                    else:
                        valid_fut += int(decoded.valid)
                        cover_fut.append(decoded.coverage)
            audio[split] = {
                "windows": len(ds.records),
                "context_valid": valid_ctx,
                "future_valid": valid_fut,
                "context_coverage_min": float(np.min(cover_ctx)) if cover_ctx else None,
                "future_coverage_min": float(np.min(cover_fut)) if cover_fut else None,
                "elapsed_seconds": time.perf_counter() - started,
            }
        report["audio_decode_all_windows"] = audio

    # 3. Video cache validity stats (all windows) + direct raw decode spot checks.
    cache_path = cfg["data"]["processing"].get("video_cache")
    cache = None
    if cache_path and Path(cache_path).is_file():
        payload = torch.load(cache_path, map_location="cpu", weights_only=False)
        cache = payload["cache"]
    video_cache_stats = {}
    for split, manifest in (("train", args.trainval_manifest), ("validation", args.trainval_manifest), ("test", args.test_manifest)):
        ds = TavJepaDataset(manifest, cfg, split=split)
        seen = valid = 0
        min_cov = 1.0
        for record in ds.records:
            path = resolve_path(record.video_path)
            for mode, start, end in (("context", record.context_start, record.context_end), ("future", record.future_start, record.future_end)):
                key = cache_key(path, start, end, cfg["data"]["video_fps"], cfg["data"]["video_width"], cfg["data"]["video_height"], mode)
                entry = cache.get(key) if cache is not None else None
                seen += 1
                if entry is not None and entry.get("valid"):
                    valid += 1
                    min_cov = min(min_cov, float(entry.get("coverage", 0.0)))
        video_cache_stats[split] = {"windows": len(ds.records), "cache_entries_checked": seen, "cache_valid": valid, "coverage_min": min_cov}
    report["video_cache_stats"] = video_cache_stats

    # direct decode spot check across distinct videos
    rng = np.random.default_rng(42)
    direct = []
    for split, manifest in (("train", args.trainval_manifest), ("validation", args.trainval_manifest), ("test", args.test_manifest)):
        ds = TavJepaDataset(manifest, cfg, split=split)
        by_video = {}
        for r in ds.records:
            by_video.setdefault(r.extra.get("video_id"), r)
        videos = sorted(by_video)
        quota = max(1, args.video_samples // 3)
        chosen = rng.choice(videos, size=min(quota, len(videos)), replace=False) if videos else []
        for vid in chosen:
            r = by_video[vid]
            path = resolve_path(r.video_path)
            for mode, start, end in (("context", r.context_start, r.context_end), ("future", r.future_start, r.future_end)):
                t = time.perf_counter()
                dec = decode_video_window(path, start, end, cfg["data"]["video_fps"], cfg["data"]["video_width"], cfg["data"]["video_height"], mode, float(cfg["data"]["processing"]["min_video_coverage"]))
                direct.append({
                    "split": split, "sample_id": r.sample_id, "video_id": vid, "mode": mode,
                    "valid": dec.valid, "coverage": dec.coverage, "reason": dec.reason,
                    "seconds": round(time.perf_counter() - t, 3),
                })
    report["video_direct_decode_spot_check"] = {
        "count": len(direct),
        "valid": sum(int(d["valid"]) for d in direct),
        "results": direct,
    }
    report["tokenizer"] = {
        "vocab_size": tokenizer.vocab_size,
        "pad_id": tokenizer.pad_id,
        "path": str(tokenizer.model_path),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps({k: v for k, v in report.items() if k not in ("video_direct_decode_spot_check",)}, indent=2)[:3000])
    print("direct video decode:", report["video_direct_decode_spot_check"]["valid"], "/", len(direct))


if __name__ == "__main__":
    main()
