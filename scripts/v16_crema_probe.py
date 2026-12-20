"""Compact CPU ablation on real AV, disjoint actors, never use these scores as 560M results."""

import argparse
import json
import torch
from pathlib import Path
from torch.nn import functional as F
from crema_subset import clips
from v12_cache import av_window
from v16_check import config
from tav_jepa.models import JepaCore
from tav_jepa.training.v16 import schedule, Bank
from tav_jepa.training.checkpoint import file_sha256
from tav_jepa.losses.regularization import effective_rank


def compact(enabled):
    cfg = config(enabled)
    cfg["model"].update(
        d_model=128,
        d_shared=128,
        d_private=64,
        dim_feedforward=256,
        attention_heads=4,
        time_encoding_bands=64,
        dropout=0.0,
        text_encoder_layers=1,
        audio_encoder_layers=1,
        video_encoder_layers=1,
        predictor_layers=1,
        fusion_layers=1,
    )
    cfg["runtime"].update(gradient_checkpointing=False, checkpoint_predictors=False)
    return cfg


def prepare(directory, held, span=None):
    checks = json.loads(
        Path("reports/CREMA" + ("_HELD" if held else "") + "_SHA256.json").read_text()
    )
    result = []
    if span is None:
        span = range(1048, 1052) if held else range(1010, 1018)
    for f, actor, emotion, label in clips(held):
        if actor not in span:
            continue
        path = directory / f
        if file_sha256(path) != checks[f]:
            raise ValueError("clip mismatch")

        def side(a, b):
            x = av_window([path], a, b, "cpu")
            v = x["video"]["frames"]
            x["video"]["frames"] = F.interpolate(v[0], size=32, mode="area")[None]
            return x

        result.append((f, side(0, 0.8), side(0.8, 1.28)))
    return result


@torch.no_grad()
def measure(net, data):
    net.eval()
    pred, truth, errors = [], [], []
    for _, c, f in data:
        out = net(c, f)
        pred.append(out.predictions.unified)
        truth.append(out.targets.unified)
        errors.append([float(out.loss["obs_audio"]), float(out.loss["obs_video"])])
    p, y = torch.cat(pred), torch.cat(truth)

    def grouped(x):
        return F.normalize(x.flatten(1).reshape(-1, 6, x[0].numel()), dim=-1)

    sim = grouped(p) @ grouped(y).transpose(1, 2)
    mask = ~torch.eye(6, dtype=torch.bool)
    diff = (sim.diagonal(dim1=1, dim2=2)[..., None] - sim)[:, mask].reshape(-1, 5)
    return dict(
        n=len(data),
        correct=int((diff.min(1).values > 0).sum()),
        pairwise=float(((diff > 0).float() + 0.5 * (diff == 0)).mean()),
        prediction_rank=float(effective_rank(p.flatten(1))),
        target_rank=float(effective_rank(y.flatten(1))),
        audio_video_mse=torch.tensor(errors).mean(0).tolist(),
    )


def run(train, held, enabled, seed, steps, return_net=False):
    torch.manual_seed(seed)
    cfg = compact(enabled)
    net = JepaCore(cfg).train()
    opt = torch.optim.AdamW(net.online_parameters(), lr=0.0003)
    queue = Bank(32)
    order = torch.randperm(len(train))
    for i in range(steps):
        key, c, f = train[order[i % len(train)]]
        opt.zero_grad(set_to_none=True)
        out = net(schedule(c, i, steps, seed + i, 0.6 if enabled else 0), f)
        loss = out.loss["total"]
        if enabled:
            g, r = queue.loss(out, key)
            loss = loss + 0.08 * g + 0.1 * r
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0, error_if_nonfinite=True)
        opt.step()
        net.ema_update()
    if return_net:
        return net.eval()
    return dict(
        seed=seed,
        v16=enabled,
        steps=steps,
        params=net.online_parameter_count(),
        validation=measure(net, held),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--clips", required=True, type=Path)
    p.add_argument("--steps", type=int, default=96)
    p.add_argument("--out", required=True, type=Path)
    a = p.parse_args()
    torch.set_num_threads(1)
    train, held = prepare(a.clips, False), prepare(a.clips, True)
    with a.out.open("x") as f:
        for seed in (42, 45, 46):
            for enabled in (False, True):
                row = run(train, held, enabled, seed, a.steps)
                print(json.dumps(row, allow_nan=False), file=f, flush=True)
