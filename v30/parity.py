"""Unit-gain reversal diagnostics from aggregate paired skills, without raw inputs."""

from math import isfinite
from statistics import fmean


def components(row):
    """Decompose alignment exactly; power in the odd subspace is unobserved."""
    s, r, amp = (row[k] for k in ("skill", "reverse", "rms_ratio"))
    if None in (s, r, amp):
        return None
    power = amp * amp
    linear = s + power
    odd = (s - r) / 2
    even = (s + r) / 2 + power
    if not all(map(isfinite, (power, odd, even, linear))) or amp < 0:
        raise ValueError("bad moments")
    # Cauchy-Schwarz on the two orthogonal subspaces, also for mixture policies.
    if abs(odd) + abs(even) > 2 * amp + 1e-11 * (1 + power):
        raise ValueError("inconsistent alignment and power")
    return {
        "skill": s,
        "power": power,
        "linear": linear,
        "odd_lower": odd - power,
        "odd_upper": odd,
        "even_lower": even - power,
        "even_upper": even,
        "flip_even": -r - 2 * power,
    }


def bounds(score):
    """Equal participants, never pair-pooled. No claim when a participant is undefined."""
    data = [components(m) for m in score["people"].values()]
    if not data or None in data:
        return None
    macro = {k: fmean(m[k] for m in data) for k in data[0]}
    macro["nonnegative_scaling_can_be_positive"] = macro["linear"] > 0
    macro["positive_odd_guaranteed_people"] = sum(m["odd_lower"] > 0 for m in data)
    macro["min_omit_odd_upper"] = None
    if len(data) >= 2:
        macro["min_omit_odd_upper"] = min(
            fmean(m["odd_upper"] for m in data[:i] + data[i + 1 :])
            for i in range(len(data))
        )
    return macro


def project(z):
    """Exact ablations, preserving each window's mean. No labels or paired context."""
    if z.ndim != 3 or z.shape[1] != 4:
        raise ValueError("expected [windows,4,dimensions]")
    z = z.double()
    base = z.mean(1, keepdim=True)
    odd = (z - z.flip(1)) * 0.5
    return {"odd": base + odd, "even": z - odd, "flip_even": 2 * base - z.flip(1)}
