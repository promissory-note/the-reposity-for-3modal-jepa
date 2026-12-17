"""Small predictive heads for native frozen JEPA text embeddings."""

import torch
from torch import nn
from torch.nn import functional as F

from .atg import weight

SOURCES = {"diagonal": [("ATV", 64)], "triangle": [("AT", 8), ("TV", 8), ("AV", 8)]}


class GeometryAnswer(nn.Module):
    """Question A, unordered choice summary T, answer target V.

    With linear site maps the interaction is either diagonal or a matrix
    multiplication tensor. Biases can be represented by homogeneous coordinates.
    Normalization and dropout are outside the multilinear core.
    """

    def __init__(self, d, kind):
        super().__init__()
        self.kind = kind
        self.cost = None if kind == "add" else weight(SOURCES[kind])
        self.question = nn.Linear(d, 64)
        self.summary = nn.Linear(d, 64)
        self.decode = nn.Linear(64, d, bias=False)
        self.dropout = nn.Dropout(0.25)

    def forward(self, question, answers, valid):
        context = answers.masked_fill(~valid[..., None], 0).sum(1) / valid.sum(
            1, keepdim=True
        ).clamp_min(1)
        a = self.question(question)
        b = self.summary(context)
        if self.kind == "add":
            hidden = F.gelu(a + b)
        elif self.kind == "diagonal":
            hidden = a * b
        else:
            hidden = torch.bmm(a.view(-1, 8, 8), b.view(-1, 8, 8)).flatten(1) / 8**0.5
        return self.decode(self.dropout(hidden))


def choice_features(model, table, ids, valid):
    q = table[ids[:, 0]]
    answers = table[ids[:, 1:]]
    prediction = (
        model(q, answers, valid) if isinstance(model, GeometryAnswer) else model(q)
    )
    prediction = F.normalize(prediction, dim=-1)
    return torch.stack(
        ((answers * q[:, None]).sum(-1), (answers * prediction[:, None]).sum(-1)),
        dim=-1,
    )
