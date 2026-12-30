"""Separate constant level from within-second temporal variation at scoring time."""

from statistics import mean


def temporal(z):
    """Input [batch,4*features,...]. The two components are orthogonal."""
    if z.ndim < 2 or not z.shape[1] or z.shape[1] % 4:
        raise ValueError("expected four equal-width steps")
    b = z.unflatten(1, (4, -1))
    base = b.mean(1, keepdim=True).expand_as(b).flatten(1, 2)
    return base, z - base


def change_scores(values, pairs, people, compare):
    """No future data enters a forecast. Input widths include the MSE scaling."""
    change = {key: temporal(v.double())[1] for key, v in values.items()}
    # Preserve the same predictions and mean, changing only their time order.
    change["reverse"] = change["original"].unflatten(1, (4, -1)).flip(1).flatten(1)
    scores = compare(change, pairs, people)
    i, j = pairs.T
    y = change["truth"]
    denom = (y[i] - y[j]).square().sum(1)
    persons = [people[a] for a in i]

    def skill(cost, ids):
        energy = denom[ids].sum().item()
        return 1 - cost[ids].sum().item() / energy if energy > 1e-12 else None

    for name, p in change.items():
        if name == "truth":
            continue
        err = p - y
        cost = (err[i] - err[j]).square().sum(1)
        per_person = {
            k: skill(cost, [l for l, v in enumerate(persons) if k == v])
            for k in sorted(set(persons))
        }
        valid = [v for v in per_person.values() if v is not None]
        dp = p[i] - p[j]
        dy = y[i] - y[j]
        ep = dp.square().sum().item()
        ey = denom.sum().item()
        scores[name].update(
            pair_rms_ratio=(ep / ey) ** 0.5 if ey > 1e-12 else None,
            pair_cos=(dp * dy).sum().item() / (ep * ey) ** 0.5
            if min(ep, ey) > 1e-12
            else None,
            pair_skill=skill(cost, slice(None)),
            pair_skill_macro=mean(valid) if valid else None,
            pair_skill_by_person=per_person,
            change_mse=err.square().sum(1).mean().item(),
            target_pair_energy=denom.mean().item(),
        )
    return scores
