"""Configuration A: one frozen torchvision pass. HADES only receives cached vectors."""

import torch
import torch.nn.functional as F
from torch import nn

from v20.assets import VISION
from v20.common import load, sha

WEIGHTS = "983f1562536e84ff750a1576fb08e54de751dbf2e17c0d8a4a13704341fdcd3d"
SPEC = dict(
    profile="A",
    backbone="torchvision.convnext_tiny.IMAGENET1K_V1",
    url=VISION,
    sha256=WEIGHTS,
    layout="pool768+4x8x(48deep+24mid)-sign211-v1",
    stages=[5, 7],
    mean=[0.485, 0.456, 0.406],
    std=[0.229, 0.224, 0.225],
)


def projection(n, k):
    # Fixed signed random projection, independent of training seeds / HADES trials.
    g = torch.Generator().manual_seed(211000 + n)
    return torch.randint(2, (n, k), generator=g).float() * 2 - 1


class DualVisual(nn.Module):
    def __init__(self, model):
        super().__init__()
        # Stage 3 before the last downsampling, then stage 4. No classification logits.
        self.to_mid = model.features[:6]
        self.to_deep = model.features[6:]
        self.pool = nn.Sequential(model.avgpool, model.classifier[0], nn.Flatten(1))
        self.register_buffer("mean", torch.tensor(SPEC["mean"]).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor(SPEC["std"]).view(1, 3, 1, 1))
        self.register_buffer("deep", projection(768, 48))
        self.register_buffer("mid", projection(384, 24))
        self.requires_grad_(False).eval()

    def train(self, mode=True):
        # Disable stochastic depth even if a caller toggles the parent into train mode.
        return super().train(False)

    def pack(self, pooled, last, mid):
        if last.shape[1:] != (768, 4, 8) or mid.shape[1:] != (384, 9, 16):
            raise ValueError(
                f"unexpected ConvNeXt spatial shapes {last.shape} {mid.shape}"
            )

        # Each block has unit RMS. Row-major cell indices retain absolute location.
        def rms(x):
            return F.normalize(x.float(), dim=-1) * x.size(-1) ** 0.5

        def spatial(x, p):
            return rms(F.layer_norm(x.permute(0, 2, 3, 1).float(), (x.size(1),)) @ p)

        grid = torch.cat(
            [
                spatial(last, self.deep),
                spatial(F.adaptive_avg_pool2d(mid, (4, 8)), self.mid),
            ],
            -1,
        )
        return torch.cat([rms(pooled), grid.flatten(1)], 1)

    @torch.no_grad()
    def forward(self, x):
        if x.dtype != torch.uint8 or x.shape[1:] != (3, 144, 256):
            raise ValueError("Expected 256x144 RGB uint8 frames")
        x = (x.to(self.mean.device).float().div(255) - self.mean) / self.std
        mid = self.to_mid(x)
        last = self.to_deep(mid)
        return self.pack(self.pool(last), last, mid)


def vision(root, device):
    from torchvision.models import convnext_tiny

    path = root / "vision.pt"
    if sha(path) != WEIGHTS:
        raise ValueError("Expected torchvision ConvNeXt-Tiny ImageNet-1K V1")
    model = convnext_tiny(weights=None)
    model.load_state_dict(load(path), strict=True)
    return DualVisual(model).to(device)
