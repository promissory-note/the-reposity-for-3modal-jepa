"""CPU falsification control. No fitted parameters or JEPA weights. Run from 6f5d9e0."""

import torch

from v20.world import unit
from v23s.dynamics import change_scores
from v23s.frozen import compare_vectors

torch.set_num_threads(1)
n = 138
ids = torch.arange(n).view(-1, 2)


def simulate(rho, width, seed):
    g = torch.Generator().manual_seed(seed)
    x = torch.randn(32, n, width, generator=g)
    for k in range(1, len(x)):
        x[k].mul_((1 - rho**2) ** 0.5).add_(x[k - 1], alpha=rho)
    x = unit(x.transpose(0, 1))
    c = x[:, 15:16]
    m = unit(x[:, :16].mean(1, keepdim=True))
    for second in (1, 4):
        j = (second - 1) * 4
        w = rho ** torch.arange(j + 1, j + 5).view(1, 4, 1)
        # Only observed history is used to forecast. No clip-specific fit.
        data = {
            "original": m + w * (c - m),
            "replay": x[:, 12:16],
            "copy": c.expand(-1, 4, -1),
            "truth": x[:, 16 + j : 20 + j],
        }
        out = change_scores(
            {k: v.flatten(1) / (4 * width) ** 0.5 for k, v in data.items()},
            ids,
            ["synthetic"] * n,
            compare_vectors,
        )
        print(
            rho,
            width,
            seed,
            second,
            *[
                (k, round(out[k]["micro"] * 69, 2), round(out[k]["pair_skill"], 6))
                for k in ("original", "replay", "copy")
            ],
        )


for width in (128, 3072):
    for rho in (0.7, 0.9, 0.95):
        for seed in (42, 43, 44):
            simulate(rho, width, seed)
