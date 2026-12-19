"""Short-prefix classification with a small acoustic encoder and optional JEPA features."""

import torch
from torch import nn
from torch.nn import functional as F


class PrefixHead(nn.Module):
    def __init__(self, fuse=True, d_shared=192):
        super().__init__()
        self.fuse = fuse
        self.d_shared = int(d_shared)
        if self.d_shared == 192:
            self.tokens = 48
        elif self.d_shared % 64 == 0:
            self.tokens = 64
        elif self.d_shared % 48 == 0:
            self.tokens = 48
        else:
            raise ValueError("d_shared must be divisible by 48 or 64")
        layers = []
        cin = 1
        for i, cout in enumerate([12, 24, 32, 32]):
            layers.extend(
                [
                    nn.Conv2d(cin, cout, 3, padding=1, bias=False),
                    nn.BatchNorm2d(cout),
                    nn.SiLU(),
                    nn.MaxPool2d(2 if i < 3 else (2, 1)),
                ]
            )
            cin = cout
        self.conv = nn.Sequential(
            *layers,
            nn.AdaptiveAvgPool2d((4, 4)),
            nn.Flatten(),
            nn.Dropout(0.3),
            nn.Linear(512, 6),
        )
        if fuse:
            self.skip = nn.Sequential(
                nn.Dropout(0.3), nn.Linear(8 * 2 * self.tokens, 6, bias=False)
            )
            nn.init.zeros_(self.skip[1].weight)

    def forward(self, mel, latent=None, available=None):
        if mel.shape[1:] != (80, 40):
            raise ValueError("expected 800 ms audio")
        x = mel.float()
        x = x - x.mean(-1, keepdim=True)
        x = x / (x.square().mean((-1, -2), keepdim=True) + 0.0001).sqrt()
        logits = self.conv(x[:, None])
        if self.fuse:
            if latent is None or available is None or available[:, :, 0].any():
                raise ValueError("expected past audio and video only")
            y = latent.float()[:, :, 1:, : self.d_shared]
            if y.shape[-1] != self.d_shared:
                raise ValueError("latent width does not match d_shared")
            y = y.reshape(
                len(x), 8, 2, self.tokens, self.d_shared // self.tokens
            ).mean(-1)
            y = F.normalize(y, dim=-1) * available[:, :, 1:, None]
            logits = logits + self.skip(y.flatten(1))
        return logits


def augment(x):
    """Bounded resampling uses only frames inside the observed prefix."""
    n = len(x)
    a = x.new_zeros((n, 2, 3))
    a[:, 0, 0].uniform_(0.85, 1.15)
    a[:, 1, 1].uniform_(0.94, 1.06)
    a[:, 0, 2].uniform_(-0.16, 0.16)
    a[:, 1, 2].uniform_(-0.06, 0.06)
    x = x[:, None]
    grid = F.affine_grid(a, x.shape, align_corners=False)
    u = F.grid_sample(x, grid, padding_mode="border", align_corners=False)[:, 0]
    return u + 0.12 * torch.randn_like(u)
