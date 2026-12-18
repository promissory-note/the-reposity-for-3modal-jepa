"""Constant-width three-site circuits. One selected topology per deployed model."""

from math import sqrt

import torch
from torch.nn import functional as F

from .atg import cut_rank, weight
from .geometry_qa import GeometryAnswer


def source(r):
    """At each site replace two common bits by two pairwise bits per doubling."""
    if type(r) is not int or r not in (1, 2, 4, 8):
        raise ValueError("edge dimension must be 1, 2, 4 or 8")
    edges = [("ATV", 64 // (r * r)), ("AT", r), ("TV", r), ("AV", r)]
    return [(sites, d) for sites, d in edges if d > 1]


def invariants(r):
    edges = source(r)
    return {
        "edges": edges,
        "weight": weight(edges),
        "site_ranks": [cut_rank(edges, k) for k in "ATV"],
        "products": 64 * r,
    }


def multiply(a, b, r):
    if a.shape != b.shape or a.size(-1) != 64 or r not in (1, 2, 4, 8):
        raise ValueError("need aligned 64-vectors and an allowed bond")
    # Each diagonal index selects one matrix block. No explicit 64^3 tensor.
    if r == 1:
        return a * b
    return torch.bmm(a.reshape(-1, r, r), b.reshape(-1, r, r)).reshape_as(a) / sqrt(r)


class EvolvingAnswer(GeometryAnswer):
    """Inherit every matrix on mutation. Bond 0 is an additive control."""

    def __init__(self, bond=0, loops=1):
        super().__init__(128, "add")
        self.rewire(bond, loops)

    def rewire(self, bond, loops):
        if loops not in (1, 2):
            raise ValueError("one or two uses of the same weights")
        self.cost = None if bond == 0 else weight(source(bond))
        self.bond = bond
        self.loops = loops

    def forward(self, question, answers, valid):
        summary = answers.masked_fill(~valid[..., None], 0).sum(1) / valid.sum(
            1, keepdim=True
        ).clamp_min(1)
        q = question
        for step in range(self.loops):
            a, b = self.question(q), self.summary(summary)
            h = F.gelu(a + b) if not self.bond else multiply(a, b, self.bond)
            pred = self.decode(self.dropout(h))
            if step + 1 < self.loops:
                scores = (answers * F.normalize(pred, dim=-1)[:, None]).sum(-1)
                w = (scores * 10).masked_fill(~valid, -1e4).softmax(-1)
                summary = (answers * w[..., None]).sum(1)
                q = F.normalize(question + 0.5 * F.normalize(pred, dim=-1), dim=-1)
        return pred
