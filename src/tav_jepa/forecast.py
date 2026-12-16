"""Prediction-only API. No future labels/targets or teacher forcing."""

import torch

from .models import JepaCore, select_future_text_latents


def load_world(path, device="cpu"):
    payload = torch.load(path, map_location="cpu", weights_only=True)
    world = JepaCore(payload["config"])
    world.load_state_dict(payload["model"], strict=True)
    return world.to(device).eval()


@torch.no_grad()
def forecast(
    world, context, *, native_lm=None, prompt_ids=None, max_new_tokens=16, eos_id=None
):
    """Consume only the already-prepared past. Supply a separately trained native LM to decode."""
    if world.training or (native_lm is not None and native_lm.training):
        raise ValueError("forecast requires eval mode")
    if set(context) - {"video", "audio", "text", "actions"}:
        raise ValueError("context bundles only")
    result = world(context=context, compute_loss=False)
    if not result.context.joint_mask.any(1).all():
        raise ValueError("no observations")
    pred = result.predictions
    output = {"predictions": pred}
    if world.semantic is not None:
        output["semantic"] = world.semantic(pred)
    if world.observations is not None:
        output["observations"] = world.observations(pred.unified)
    if native_lm is not None:
        if prompt_ids is None:
            raise ValueError("native LM needs prompt_ids")
        shared, private, valid = select_future_text_latents(pred)
        output["tokens"] = native_lm.generate(
            prompt_ids,
            max_new_tokens=max_new_tokens,
            eos_token_id=eos_id,
            shared=shared,
            private=private,
            latent_mask=valid,
        )
    return output
