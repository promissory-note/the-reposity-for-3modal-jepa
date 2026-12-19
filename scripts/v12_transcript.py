"""Six-way CREMA-D retrieval. Fit a direct temporal shortcut to the Qwen similarity matrix."""

import argparse
import json
from pathlib import Path

import torch
from torch.nn import functional as F

from tav_jepa.models.recovery import LIMIT, count
from tav_jepa.recovery_forecast import restore_adapter
from tav_jepa.training.checkpoint import file_sha256
from tav_jepa.training.recovery import load_views, predict


def features(net, x, mask, kind):
    if mask[:, :, 0].any():
        raise ValueError("no transcript may enter the audiovisual input")
    raw = ((x.float() - net.mu) / net.scale).clamp(-6, 6)[:, :, 1:]
    v = F.normalize(raw, dim=-1) * mask[:, :, 1:, None]
    if kind == "mean":
        v = v.sum(1)
    elif kind not in ("time", "audio", "video"):
        raise ValueError("unknown view")
    elif kind == "audio":
        v = v[:, :, 0]
    elif kind == "video":
        v = v[:, :, 1]
    return F.normalize(v.flatten(1), dim=1)


def solve(x, y, ridge):
    # The fitted linear map takes an AV prefix directly to six prototype similarities.
    design = x.double()
    return (
        design.T
        @ torch.linalg.solve(
            design @ design.T + ridge * torch.eye(len(x), dtype=torch.double),
            y.double(),
        )
    ).float()


def metric(logits, d):
    good = (logits.argmax(1) == d["label"]).float()
    return {
        "correct": int(good.sum()),
        "n": len(good),
        "accuracy": float(good.mean()),
        "actors": [float(good[d["actor"] == a].mean()) for a in d["actor"].unique()],
    }


@torch.no_grad()
def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cache", type=Path, required=True)
    p.add_argument("--adapter", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    torch.set_num_threads(1)
    splits, meta, proto = load_views(a.cache)
    b = torch.load(a.adapter, weights_only=True, map_location="cpu")
    if meta["mode"] != "crema" or b["meta"] != meta:
        raise ValueError("need matching CREMA adapter")
    net = restore_adapter(b)
    fit, search, guard = (splits[k] for k in ("fit", "search", "guard"))
    a.out.mkdir(parents=True, exist_ok=False)

    def x(d, kind):
        return features(net, d["x"], d["available"], kind)

    target = fit["teacher"][:, -1] @ proto.T
    strength = (0.001, 0.01, 0.1, 1.0, 10.0)
    report = {}
    heads = {}
    for kind in ("mean", "audio", "video", "time"):
        design = x(fit, kind)
        weights = [solve(design, target, r) for r in strength]
        losses = [
            float(F.mse_loss(x(search, kind) @ w, search["teacher"][:, -1] @ proto.T))
            for w in weights
        ]
        best = losses.index(min(losses))
        heads[kind] = weights[best]
        report[kind] = {
            "ridge": strength[best],
            "search_mse": losses[best],
            "guard": metric(x(guard, kind) @ heads[kind], guard),
        }
    w = heads["time"]
    limit = int(meta.get("budget_limit", LIMIT))
    used = count(net, meta["compressed"], limit=limit)["total"] + w.numel() + proto.numel()
    if used > limit:
        raise ValueError("budget exceeded")
    torch.save(
        {"weight": w, "adapter_sha": file_sha256(a.adapter)}, a.out / "temporal.pt"
    )
    val = splits["validation"]
    for kind, weight in heads.items():
        report[kind]["validation"] = metric(x(val, kind) @ weight, val)
    report["reverse_time"] = metric(
        features(net, val["x"].flip(1), val["available"].flip(1), "time") @ w, val
    )
    report["recurrent"] = metric(predict(net, val)["teacher"][:, -1] @ proto.T, val)
    report["total"] = used
    report["sha"] = file_sha256(a.out / "temporal.pt")
    (a.out / "report.json").write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n"
    )
    print(
        {k: report[k]["validation"]["accuracy"] for k in heads},
        used,
        report["reverse_time"]["accuracy"],
    )


if __name__ == "__main__":
    main()
