"""A live frozen ensemble and an optional challenger updated only after delayed feedback."""

import math

import torch

from .science_qa import ScienceQA
from .science_recall import ConceptQA
from .training.event_stream import EventMixture

EXPERTS = ("native", "concept", "lex", "lookup", "grounded")


def uniform(logits):
    return logits.log_softmax(-1).logsumexp(-2) - math.log(logits.size(-2))


class ScienceEnsemble:
    def __init__(self, directory, world, root):
        self.memory = ConceptQA(directory, root, ["concept", "lookup", "grounded"])
        self.reader = ScienceQA(directory, world, modes=["native", "lex"])

    def experts(self, items):
        z = {**self.memory.predict(items), **self.reader.predict(items)}
        return torch.stack([z[k] for k in EXPERTS], dim=1)

    def predict(self, items):
        return {"uniform": uniform(self.experts(items))}


class GuardedStream:
    """Keep a fixed baseline in production while an online mixture predicts in parallel.

    For each discrepant success update a mixture of likelihood ratios for a
    challenger win probability above 1/2. Under the conditional no-advantage
    null with non-selective releases this is a nonnegative supermartingale.
    """

    def __init__(self, size, alpha=0.05):
        if not 0 < alpha < 1:
            raise ValueError("need a risk level in (0,1)")
        self.online = EventMixture(size)
        self.threshold = -math.log(alpha)
        self.ratios = torch.zeros(4, dtype=torch.float64)
        self.prob = torch.tensor([0.6, 0.7, 0.8, 0.9], dtype=torch.float64)
        self.predictions = {}

    @property
    def active(self):
        return (
            float(self.ratios.logsumexp(0)) - math.log(len(self.ratios))
            >= self.threshold
        )

    def issue(self, now, logits):
        ticket, candidate = self.online.issue(now, logits)
        fixed = uniform(logits.detach().cpu().double())
        self.predictions[ticket] = (int(fixed.argmax()), int(candidate.argmax()))
        return ticket, candidate if self.active else fixed

    def feedback(self, ticket, now, available, label, *, approved):
        self.online.feedback(ticket, now, available, label, approved=approved)
        fixed, candidate = self.predictions.pop(ticket)
        if (fixed == label) != (candidate == label):
            chance = self.prob if candidate == label else 1.0 - self.prob
            self.ratios += (2 * chance).log()

    def expire(self, ticket):
        del self.online.pending[ticket]
        del self.predictions[ticket]
