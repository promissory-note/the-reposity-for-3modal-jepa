from __future__ import annotations

import hashlib
import random
from pathlib import Path
from typing import Any, Mapping

import numpy as np
import torch

from ..models.caption_decoder import EventTextDecoder
from ..models.jepa import JepaCore


def file_sha256(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def capture_rng_state() -> dict[str, Any]:
    state = {
        "python": random.getstate(),
        "numpy": np.random.get_state(),
        "torch": torch.get_rng_state(),
    }
    if torch.cuda.is_available():
        state["cuda"] = torch.cuda.get_rng_state_all()
    return state


def restore_rng_state(state: Mapping[str, Any] | None) -> None:
    if not state:
        return
    if "python" in state:
        random.setstate(state["python"])
    if "numpy" in state:
        np.random.set_state(state["numpy"])
    if "torch" in state:
        torch.set_rng_state(state["torch"].cpu())
    if "cuda" in state and torch.cuda.is_available():
        torch.cuda.set_rng_state_all([value.cpu() for value in state["cuda"]])


def save_checkpoint(
    path: str | Path,
    model: JepaCore,
    decoder: EventTextDecoder | None,
    optimizer: torch.optim.Optimizer,
    scheduler: Any,
    scaler: Any,
    epoch: int,
    global_step: int,
    config: Mapping[str, Any],
    tokenizer_path: str | Path | None,
    manifest_path: str | Path | None,
    metrics: Mapping[str, Any] | None = None,
    best_validation_loss: float | None = None,
) -> Path:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    tokenizer_bytes = None
    tokenizer_hash = None
    if tokenizer_path is not None and Path(tokenizer_path).is_file():
        tokenizer_bytes = Path(tokenizer_path).read_bytes()
        tokenizer_hash = hashlib.sha256(tokenizer_bytes).hexdigest()
    payload = {
        "format_version": 1,
        "model": model.state_dict(),
        "decoder": decoder.state_dict() if decoder is not None else None,
        "optimizer": optimizer.state_dict(),
        "scheduler": scheduler.state_dict() if scheduler is not None else None,
        "scaler": scaler.state_dict() if scaler is not None else None,
        "epoch": int(epoch),
        "global_step": int(global_step),
        "best_validation_loss": best_validation_loss,
        "config": dict(config),
        "tokenizer_path": str(tokenizer_path) if tokenizer_path else None,
        "tokenizer_sha256": tokenizer_hash,
        "tokenizer_bytes": tokenizer_bytes,
        "manifest_path": str(manifest_path) if manifest_path else None,
        "manifest_sha256": (
            file_sha256(manifest_path)
            if manifest_path is not None and Path(manifest_path).is_file()
            else None
        ),
        "rng_state": capture_rng_state(),
        "metrics": dict(metrics) if metrics is not None else {},
    }
    tmp = target.with_suffix(".tmp")
    torch.save(payload, tmp)
    tmp.replace(target)
    return target


def load_checkpoint(
    path: str | Path,
    model: JepaCore,
    decoder: EventTextDecoder | None = None,
    optimizer: torch.optim.Optimizer | None = None,
    scheduler: Any = None,
    scaler: Any = None,
    restore_rng: bool = False,
    map_location: str | torch.device = "cpu",
) -> dict[str, Any]:
    checkpoint = torch.load(path, map_location=map_location, weights_only=False)
    model.load_state_dict(checkpoint["model"])
    if decoder is not None and checkpoint.get("decoder") is not None:
        decoder.load_state_dict(checkpoint["decoder"])
    if optimizer is not None and checkpoint.get("optimizer") is not None:
        optimizer.load_state_dict(checkpoint["optimizer"])
    if scheduler is not None and checkpoint.get("scheduler") is not None:
        scheduler.load_state_dict(checkpoint["scheduler"])
    if scaler is not None and checkpoint.get("scaler") is not None:
        scaler.load_state_dict(checkpoint["scaler"])
    if restore_rng:
        restore_rng_state(checkpoint.get("rng_state"))
    return checkpoint
