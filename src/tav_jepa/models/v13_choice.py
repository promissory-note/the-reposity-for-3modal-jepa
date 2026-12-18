"""A shared-weight, option-equivariant reader. No answer position features."""

import torch
from torch import nn

from .atg_answer import multiply
from .science import centered


class Compare(nn.Module):
    def __init__(self, n, bond, steps):
        super().__init__()
        if bond not in (0, 1, 2, 4, 8) or steps not in (0, 1, 2, 3):
            raise ValueError("invalid reader")
        self.bond = bond
        self.steps = steps
        self.input = nn.Linear(n, 64)
        self.update = nn.Linear(64, 64)
        self.vote = nn.Linear(64, 1, bias=False)
        self.register_buffer("scale", torch.ones(n))

    def forward(self, features, valid):
        if (valid.sum(1) < 2).any():
            raise ValueError("two alternatives required")
        x = (centered(features, valid) / self.scale).clamp(-6, 6)
        start = self.input(x).tanh()
        h = start
        for _ in range(self.steps):
            # Each option queries all other valid options. Share evidence transforms across steps.
            w = self.vote(h).transpose(1, 2).expand(-1, h.size(1), -1)
            other = valid[:, None, :] & ~torch.eye(
                h.size(1), device=h.device, dtype=torch.bool
            )
            context = w.masked_fill(~other, -1e4).softmax(-1) @ h
            change = h - context
            if self.bond:
                change = change + multiply(h, context, self.bond)
            h = torch.lerp(h, (start + self.update(change)).tanh(), 0.5)
        return self.vote(h).squeeze(-1).masked_fill(~valid, -1e4)
