"""Optional E10. Encode four *completed* seconds separately with local A-JEPA."""

from pathlib import Path

import torch
from torch import nn

from v20.cache import checked, pcm
from v20.common import digest, load, save, sha
from v20.world import unit
from v21.assets import physical
from v228m.train import safety

from .confirm import loss_for, update
from .metrics import Meter
from .study import batch, search

ARMS = ("beats", "ajepa", "both")


@torch.no_grad()
def extract(encoder, wav):
    """Trusted wrapper returns four temporal groups from ONE second of raw audio."""
    if wav.shape != (4, 16000) or not torch.isfinite(wav).all():
        raise ValueError("expect 4 x 16000 mono PCM")
    outputs = []
    for w in wav.split(1):
        z = encoder(w)
        if (
            not isinstance(z, torch.Tensor)
            or z.ndim != 3
            or z.shape[:2] != (1, 4)
            or not torch.isfinite(z).all()
        ):
            raise ValueError("require 1 x 4 x D timestamped features")
        if (z.diff(dim=1) == 0).all() or z.size(2) < 1 or z.size(2) > 4096:
            raise ValueError("constant or invalid temporal features")
        outputs.append(z.float().cpu())
    return torch.cat(outputs, 1)[0]


class LocalAudio:
    def __init__(self, inventory, path, expected, folder):
        if not inventory or not path or not expected or sha(path) != expected:
            raise ValueError("trusted local A-JEPA wrapper and deep inventory required")
        self.files = checked(inventory)[0]
        self.model = (
            torch.jit.load(str(path), map_location="cpu").eval().requires_grad_(False)
        )
        self.fingerprint = expected
        self.folder = folder
        self.checked = set()

    def __call__(self, data, ids, x):
        parts = []
        for lane, i in enumerate(ids):
            row = data.rows[i]
            key = row["video_id"]
            src = self.files[key]
            t = data.time(i)
            if (
                row["fold"] not in ("fit", "search")
                or src["fold"] != row["fold"]
                or t < 4
            ):
                raise ValueError("bad audio window")
            stamp = digest([src["sha256"], self.fingerprint, t - 4, t])
            file = self.folder / (stamp + ".pt")
            if not file.exists():
                path = Path(src["file"])
                if key not in self.checked:
                    if sha(path) != src["sha256"]:
                        raise ValueError("different source audio")
                    self.checked.add(key)
                wav = pcm(path, t - 4, t, src["hz"])
                z = extract(self.model, wav)
                save(
                    file,
                    {
                        "features": z,
                        "stamp": stamp,
                        "physical": physical(wav).flatten(0, 1),
                    },
                )
            block = load(file)
            if block["stamp"] != stamp or not torch.allclose(
                block["physical"],
                x[1][lane, :, -32:].float().cpu(),
                rtol=0.003,
                atol=0.002,
            ):
                raise ValueError("audio alignment failure")
            parts.append(block["features"])
        return torch.stack(parts).to(x[0].device)


class AudioBridge(nn.Module):
    """Match trainable size across arms. Preserve raw physical bins and all labels."""

    def __init__(self, dim, width):
        super().__init__()
        self.proj = nn.Sequential(
            nn.Linear(768 + dim, 128), nn.SiLU(), nn.Linear(128, width)
        )
        nn.init.zeros_(self.proj[-1].weight)
        nn.init.zeros_(self.proj[-1].bias)

    def forward(self, net, x, aj, arm):
        if (
            arm not in ARMS
            or aj.shape[:2] != x[1].shape[:2]
            or not torch.isfinite(aj).all()
        ):
            raise ValueError("bad arm or alignment")
        # Remove BEATs from the older audio prefix in ALL three arms. The trial
        # compares semantic channels of recent audio only, keeping acoustics.
        old = x[-1].audio.clone()
        old[..., :768] = 0
        past = x[-1]._replace(audio=old)
        audio = x[1].clone()
        if arm == "ajepa":
            audio[..., :768] = 0
        extra = aj if arm != "beats" else torch.zeros_like(aj)
        live = x[3][:, :, 1:2]
        delta = self.proj(torch.cat([unit(audio[..., :768]), unit(extra)], -1)) * live

        def inject(_, args, features):
            return [features[0], features[1] + delta, features[2]]

        # V22 disables autograd when *all* adapter parameters are frozen.
        # Expose only this bridge to that check, leaving backbone flags alone.
        if hasattr(net.adapters, "v24_bridge"):
            raise RuntimeError("overlapping audio bridge")
        net.adapters.add_module("v24_bridge", self.proj)
        hook = net.adapters.register_forward_hook(inject)
        try:
            return net((x[0], audio, x[2], x[3], past))
        finally:
            hook.remove()
            del net.adapters.v24_bridge


def experiment(net, data, dev, pairs, provider, steps, seed, out):
    meter = Meter()
    curves = {}
    eval_pairs, info = search(data)
    for arm in ARMS:
        torch.manual_seed(seed)
        logs = []
        for i in range(steps):
            pair = pairs[i % len(pairs)]
            x, y, _ = batch(data, pair, dev, "fit")
            z = provider(data, pair, x)
            if i == 0:
                bridge = AudioBridge(z.size(-1), net.position.size(-1)).to(dev)
                params = sum(p.numel() for p in bridge.parameters())
                opt = torch.optim.AdamW(bridge.parameters(), lr=0.001)
            pred = bridge(net, x, z, arm)["pred"]
            loss = loss_for(pred, y)
            stats = update(bridge, opt, loss)
            if i % 100 == 0 or i == steps - 1:
                logs.append({"step": i + 1, **stats})
            del pred, loss
            safety(dev)
        save(
            out / (arm + ".pt"),
            {"weights": bridge.state_dict(), "dim": z.size(-1), "arm": arm},
        )
        curves[arm] = logs
        bridge.eval()
        with torch.no_grad():
            for pair in eval_pairs:
                x, y, who = batch(data, pair, dev, "search")
                z = provider(data, pair, x)
                pred = bridge(net, x, z, arm)["pred"]
                meter.measure(arm, pred, y, who)
                if arm == "beats":
                    meter.measure("auto", net(x)["pred"], y, who)
                safety(dev)
    return {
        "curves": curves,
        "params_per_arm": params,
        "design": info,
        "scores": meter.finish(),
    }
