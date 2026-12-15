"""All timestamps refer to the original media clock, in seconds."""

import math


def eligible(segment, start, cutoff, policy="verified", action=False):
    """Never trust an end clipped to the anchor as proof of availability.

    'completed' is an offline upper bound on time-stamped annotations.
    'verified' also requires the actual release time for the requested channel.
    """
    if policy not in {"completed", "verified"}:
        raise ValueError("annotation_policy must be verified or completed")
    extra = segment.get("extra") or {}
    if (
        not segment.get("validity_mask", True)
        or not start <= segment["start"] < segment["end"] <= cutoff
    ):
        return False
    stop = extra.get("original_stop", segment["end"])
    if not isinstance(stop, (float, int)) or not segment["end"] <= stop <= cutoff:
        return False
    if action and not (
        cutoff - 1.5 <= stop <= cutoff
        and extra.get("verb_class") is not None
        and extra.get("noun_class") is not None
    ):
        return False
    key = "action_available_at" if action else "available_at"
    stamp = extra.get(key, segment.get(key))
    if stamp is None:
        return policy == "completed"
    return (
        isinstance(stamp, (float, int))
        and math.isfinite(stamp)
        and stop <= stamp <= cutoff
    )
