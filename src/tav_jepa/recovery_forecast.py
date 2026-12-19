"""Optional V12 adapter. Load into a dedicated inference instance, never a training world."""

import torch
from torch.nn import functional as F

from .forecast import load_world
from .models.exchange import optional_compress_private
from .models.recovery import (
    LIMIT,
    MODES,
    SLICES,
    Plan,
    Recovery,
    correct,
    count,
    pooled,
    recent,
)
from .training.checkpoint import file_sha256


def restore_adapter(bundle, device="cpu"):
    arch = bundle.get("arch") or bundle.get("meta", {}).get("arch")
    model = Recovery(Plan(**bundle["plan"]), arch=arch)
    model.load_state_dict(bundle["state"], strict=True)
    if not all(torch.isfinite(v).all() for v in model.state_dict().values()):
        raise ValueError("invalid adapter tensors")
    return model.to(device).eval()


def load_pair(world_path, adapter_path, device="cpu"):
    bundle = torch.load(adapter_path, map_location="cpu", weights_only=True)
    world = load_world(world_path)
    if world.checkpoint_hash != bundle["meta"]["source"]:
        raise ValueError("wrong V9 weights")
    original, compressed, applied = optional_compress_private(world)
    if (original, compressed) != (
        bundle["meta"]["initial"],
        bundle["meta"]["compressed"],
    ):
        raise ValueError("budget mismatch")
    if bundle["meta"].get("compression") not in (None, "v9_exchange" if applied else "none"):
        raise ValueError("compression mismatch")
    model = restore_adapter(bundle, device)
    count(model, compressed, limit=bundle["meta"].get("budget_limit", LIMIT))
    return world.to(device).eval(), model


def load_calibration(path, adapter_path, device="cpu", extra_items=0):
    """Use only accepted calibrations matched to this adapter and deployment budget."""
    bundle = torch.load(path, weights_only=True, map_location="cpu")
    if bundle["accepted"] is not True or bundle["adapter_sha"] != file_sha256(
        adapter_path
    ):
        raise ValueError("unapproved or mismatched calibration")
    b = torch.load(adapter_path, weights_only=True, map_location="cpu")
    arch = b.get("arch") or b.get("meta", {}).get("arch")
    d_model = int((arch or {}).get("d_model", 192))
    cal = bundle["cal"]
    shapes = {
        "past": (6, d_model),
        "prediction": (4, d_model),
        "target": (4, d_model),
        "gain": (4, 7),
    }
    if "axes" in cal:
        shapes.update(axes=(d_model, 12), attenuation=(12,))
    if set(cal) != set(shapes) or any(
        cal[k].shape != shape
        or cal[k].dtype != torch.float32
        or not torch.isfinite(cal[k]).all()
        for k, shape in shapes.items()
    ):
        raise ValueError("invalid calibration")
    limit = int(b["meta"].get("budget_limit", LIMIT))
    n = count(
        restore_adapter(b), b["meta"]["compressed"], limit=limit
    )["total"]
    if (
        extra_items < 0
        or n
        + extra_items
        + sum(t.numel() for t in cal.values())
        + (b["proto"].numel() if b.get("proto") is not None else 0)
        > limit
    ):
        raise ValueError("calibration exceeds budget")
    return {k: v.to(device) for k, v in cal.items()}


@torch.no_grad()
def recover(world, model, context, calibration=None, *, protect_history=False):
    """Prepared past only. Return raw forecasts separately from corrected outputs."""
    if world.training or model.training or set(context) - set(MODES) - {"actions"}:
        raise ValueError("expected eval mode and past context only")
    out = world(context=context, compute_loss=False)
    x, available = pooled(out.context.latents)
    base = out.predictions
    past, present = recent(context, protect_history=protect_history)
    r = model(x.half(), available, base.unified, past, present)
    private = {}
    for j, k in enumerate(MODES):
        p = F.normalize(base.private[k].half().float(), dim=-1)
        private[k] = F.normalize(p + r["p_delta"][:, :, j] / model.d_private**0.5, dim=-1)
    result = {
        "context_features": x.half(),
        "available": available,
        "unified": r["z"],
        "private": private,
        "baseline": base,
        "observations": {
            k: r["obs"][:, :, s] for k, s in zip(MODES, SLICES, strict=True)
        },
        "teacher_space": r["teacher"],
        "modality_weights": r["weights"],
        "residual_gate": r["gate"],
    }
    if calibration is not None:
        result["calibrated_unified"] = correct(calibration, x.half(), available, r["z"])
    return result
