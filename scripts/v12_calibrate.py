"""Calibrate a residual around the train-only mean using seven weights per horizon."""

import argparse
import json
from pathlib import Path

import torch
from torch.nn import functional as F
from v12_audit import shift

from tav_jepa.models.recovery import anchors, basis, correct
from tav_jepa.recovery_forecast import restore_adapter
from tav_jepa.training.checkpoint import file_sha256
from tav_jepa.training.recovery import (
    load_views,
    macro,
    mean_people,
    predict,
    rank_pair,
)


def fit_calibration(net, train, search):
    y = F.normalize(train["z"], dim=-1)
    mask = train["z_ok"]
    mu = (y * mask[..., None]).sum(0) / mask.sum(0).clamp_min(1)[:, None]
    mu = torch.where(mask.any(0)[:, None], mu, y[mask].mean(0))
    cal = {
        "past": anchors(train["x"], train["available"], net.d_shared).mean(0),
        "prediction": predict(net, train)["z"].mean(0),
        "target": mu,
    }
    z = predict(net, search)["z"]
    x = basis(cal, search["x"], search["available"], z)
    e = F.normalize(search["z"], dim=-1) - mu
    gain = torch.zeros(4, 7)
    for i, keep in enumerate(search["z_ok"].T):
        if keep.sum() < 4:
            continue
        a = x[keep, i].transpose(1, 2).reshape(-1, 7).double()
        b = e[keep, i].flatten().double()
        gram = a.T @ a
        ridge = 0.01 * gram.trace() / 7 + 1e-6
        gain[i] = torch.linalg.solve(gram + ridge * torch.eye(7), a.T @ b).float()
    cal["gain"] = gain
    return cal


def balance(net, cal, train, search):
    """Limit high-variance directions using a rank-12 update in feature space."""
    from tav_jepa.losses.regularization import effective_rank
    from tav_jepa.training.recovery import aligned

    z = predict(net, train)["z"]
    delta = torch.einsum(
        "bhkd,hk->bhd", basis(cal, train["x"], train["available"], z), cal["gain"]
    )
    x = aligned(delta, train["z_ok"]).double()
    eig, U = torch.linalg.eigh(x.T @ x)
    axes = U[:, -12:].float()
    test = predict(net, search)["z"]
    m = search["z_ok"]
    gold = F.normalize(search["z"], dim=-1)

    def rank(t):
        return float(effective_rank(aligned(t, m).double()))

    target = min(rank(test), rank(gold))
    options = []
    for mult in (0.0, 0.5, 1.0, 2.0, 4.0):
        for cap in (1.0, 0.5, 0.1, 0.03, 0.01):
            gain = cal["gain"].clone()
            gain[:, 0] *= mult
            shrink = 1 - (cap * eig[-1] / eig[-12:].clamp_min(1e-10)).clamp(0, 1).sqrt()
            trial = {**cal, "axes": axes, "gain": gain, "attenuation": shrink.float()}
            v = correct(trial, search["x"], search["available"], test)
            err = macro(mean_people(1 - (v * gold).sum(-1), m, search["actor"]))
            r = rank(v)
            options.append(
                (
                    err + 0.01 * max(0, 1 - r / max(target, 1)) ** 2,
                    trial,
                    {
                        "cap": cap,
                        "multiplier": mult,
                        "rank": r,
                        "error": err,
                        "goal": target,
                    },
                )
            )
    _, best, diagnostic = min(options, key=lambda t: t[0])
    return best, diagnostic


def audit(net, cal, d):
    y = F.normalize(d["z"], dim=-1)
    m = d["z_ok"]

    def score(z):
        err = mean_people(1 - (z * y).sum(-1), m, d["actor"])
        return {"mean": macro(err), "actors": err, "rank": rank_pair(z, y, m)}

    def run(data):
        return correct(cal, data["x"], data["available"], predict(net, data)["z"])

    report = {
        "mean": score(F.normalize(cal["target"], dim=-1).expand_as(y)),
        "original": score(predict(net, d)["z"]),
        "residual": score(run(d)),
        "shift": score(run(shift(d))),
    }
    return report


@torch.no_grad()
def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cache", type=Path, required=True)
    p.add_argument("--adapter", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--balanced", action="store_true")
    a = p.parse_args()
    torch.set_num_threads(1)
    s, meta, _ = load_views(a.cache)
    b = torch.load(a.adapter, weights_only=True, map_location="cpu")
    if b["meta"] != meta:
        raise ValueError("adapter and data mismatch")
    net = restore_adapter(b)
    cal = fit_calibration(net, s["fit"], s["search"])
    choice = None
    if a.balanced:
        cal, choice = balance(net, cal, s["fit"], s["search"])
    guard = audit(net, cal, s["guard"])
    challenger = guard["residual"]
    wins = sum(v < guard["mean"]["actors"][k] for k, v in challenger["actors"].items())
    accepted = (
        len(challenger["actors"]) >= 3
        and wins * 2 > len(challenger["actors"])
        and challenger["mean"]
        < 0.99 * min(guard["mean"]["mean"], guard["original"]["mean"])
    )
    a.out.mkdir(parents=True, exist_ok=False)
    torch.save(
        {"cal": cal, "accepted": accepted, "adapter_sha": file_sha256(a.adapter)},
        a.out / "calibration.pt",
    )
    result = {
        "choice": choice,
        "n": sum(v.numel() for v in cal.values()),
        "gain": cal["gain"].tolist(),
        "guard": guard,
        "accepted": accepted,
        "validation": audit(net, cal, s["validation"]),
    }
    (a.out / "report.json").write_text(
        json.dumps(result, indent=2, allow_nan=False) + "\n"
    )
    print(
        accepted,
        {
            k: (v["mean"], v["rank"]["prediction"])
            for k, v in result["validation"].items()
        },
    )


if __name__ == "__main__":
    main()
