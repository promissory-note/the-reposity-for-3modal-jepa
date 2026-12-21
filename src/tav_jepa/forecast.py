"""Prediction-only API. No future labels/targets or teacher forcing."""

import torch

from .models import JepaCore, select_future_text_latents


def load_world(path, device="cpu"):
    from .training.teacher import read_weights

    payload, digest = read_weights(path)
    world = JepaCore(payload["config"])
    world.checkpoint_hash = digest
    world.load_state_dict(payload["model"], strict=True)
    world.tokenizer_hash = payload.get("tokenizer_sha256") or payload.get(
        "metadata", {}
    ).get("tokenizer")
    return world.to(device).eval()


@torch.no_grad()
def forecast(
    world,
    context,
    *,
    observation_prior=None,
    tensor_heads=None,
    text_video_weight=1.0,
    native_lm=None,
    prompt_ids=None,
    max_new_tokens=16,
    eos_id=None,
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
        if hasattr(world, "v19"):
            output["event_scores"] = world.v19.events(world.semantic, result.context, pred)[:, :len(world.config["v19"]["vocabulary"])]
            output["event_vocabulary"] = world.config["v19"]["vocabulary"]
        else:
            output["semantic"] = world.semantic(pred)
    if world.observations is not None:
        if hasattr(world, "v19") and (text_video_weight != 1 or observation_prior is not None or tensor_heads is not None):
            raise ValueError("legacy routing is incompatible with V19")
        output["observations"] = world.observe(result.context, pred) if hasattr(world, "v19") else world.observations(pred.unified)
        raw = output["observations"]
        if not 0 <= text_video_weight <= 1:
            raise ValueError("invalid video weight")
        if text_video_weight < 1 and context.get("video") is not None:
            reduced = {
                k: v for k, v in context.items() if k != "video" and v is not None
            }
            if reduced.keys() & {"audio", "text"}:
                alt = world(context=reduced, compute_loss=False)
                alt_text = world.observations["text"](alt.predictions.unified)
                mix = torch.lerp(alt_text, raw["text"], text_video_weight)
                raw = {
                    **raw,
                    "text": torch.where(
                        alt.context.joint_mask.any(1)[:, None, None], mix, raw["text"]
                    ),
                }
                output["routed_observations"] = raw
        if observation_prior is not None:
            from .models.observation_prior import calibrated

            if observation_prior["metadata"]["policy"] != world.config["data"].get(
                "annotation_policy", "verified"
            ):
                raise ValueError("annotation policy mismatch")
            tokenizer = getattr(world, "tokenizer_hash", None)
            if tokenizer and tokenizer != observation_prior["metadata"].get(
                "tokenizer"
            ):
                raise ValueError("incompatible text tokenizer")
            output["calibrated_observations"] = calibrated(
                raw, context, observation_prior
            )
    if tensor_heads is not None:
        from .training.tensor_search import apply_heads

        output["tensor_observations"], output["tensor_features"] = apply_heads(
            world, tensor_heads, result.context.latents, context
        )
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
