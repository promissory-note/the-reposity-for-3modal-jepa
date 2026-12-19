"""Optional V13 predictors on top of an unmodified, frozen V12 deployment."""

import torch

from .models.recovery import LIMIT, MODES, pooled, recent
from .models.v13_memory import Circuit, EventReader, FutureReader, budget, evidence
from .recovery_forecast import load_pair
from .training.checkpoint import file_sha256


def load_events(world_path, adapter_path, events_path, device="cpu"):
    b = torch.load(events_path, map_location="cpu", weights_only=True)
    if b["adapter_sha"] != file_sha256(adapter_path):
        raise ValueError("wrong adapter")
    adapter = torch.load(adapter_path, map_location="cpu", weights_only=True)
    if adapter["meta"]["sha"] != b["cache_sha"] or adapter["meta"]["mode"] != b["mode"]:
        raise ValueError("wrong data or mode")
    world, base = load_pair(world_path, adapter_path, device)
    cls = FutureReader if "latent" in b["decision"] else EventReader
    reader = cls(Circuit(**b["circuit"]), arch=b.get("arch") or adapter["meta"].get("arch"))
    reader.load_state_dict(b["state"], strict=True)
    if not all(torch.isfinite(t).all() for t in reader.state_dict().values()):
        raise ValueError("nonfinite reader")
    limit = int(adapter["meta"].get("budget_limit", LIMIT))
    total = budget(base, reader, adapter["meta"]["compressed"], limit=limit)
    if adapter.get("proto") is not None and total + adapter["proto"].numel() > limit:
        raise ValueError("reader exceeds budget with prototypes")
    return world, base, reader.to(device).eval(), b["decision"]


@torch.no_grad()
def forecast_events(world, base, reader, decision, context, *, research=False):
    """Return the original predictions separately. Unapproved predictions require opt-in."""
    if (
        world.training
        or base.training
        or reader.training
        or set(context) - set(MODES) - {"actions"}
    ):
        raise ValueError("expected eval mode and a prepared past context")
    frozen = world(context=context, compute_loss=False)
    x, available = pooled(frozen.context.latents)
    past, present = recent(context)
    inputs = evidence(
        base, x.half(), available, frozen.predictions.unified, past, present
    )
    output = reader(**inputs)
    result = {"original_av": inputs["prior"], "decision": decision}
    if isinstance(reader, FutureReader):
        if research or decision["latent"]:
            result["prediction"] = output["prediction"]
    elif research or decision["semantic"]:
        result["event_vectors"] = output["events"]
        result["onset"] = output["onset"].sigmoid()
        result["completion_given_onset"] = output["finished"].sigmoid()
    for k, sl in (("audio", slice(0, 16)), ("video", slice(16, 28))):
        if k in context and (research or decision["delta"].get(k, False)):
            result[k] = output["forecast"][:, :, sl]
    return result
