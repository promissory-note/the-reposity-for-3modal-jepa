"""Causal mixtures of frozen readers. Replay simulates label release, never retrains a reader."""

from heapq import heappop, heappush
from math import isfinite

import torch


class EventMixture:
    """A fixed-share log-loss update with a bounded queue. New instance per video."""

    def __init__(self, size, eta=0.5, share=0.02):
        if size < 1 or not 0 < eta <= 1 or not 0 <= share <= 1:
            raise ValueError("invalid mixture parameters")
        self.weights = torch.ones(size, dtype=torch.float64) / size
        self.eta = eta
        self.share = share
        self.pending = {}
        self.serial = 0
        self.time = -float("inf")

    def issue(self, now, logits):
        if (
            not isfinite(now)
            or now < self.time
            or logits.ndim != 2
            or len(logits) != len(self.weights)
            or not torch.isfinite(logits).all()
            or logits.size(1) < 2
        ):
            raise ValueError("invalid forecast")
        if len(self.pending) >= 128:
            raise BufferError("expire old forecasts")
        self.serial += 1
        self.time = now
        logp = logits.detach().cpu().double().log_softmax(-1)
        self.pending[self.serial] = (now, logp)
        return self.serial, torch.logsumexp(self.weights.log()[:, None] + logp, 0)

    def feedback(self, ticket, now, available, label, *, approved):
        start, logp = self.pending[ticket]
        if (
            approved is not True
            or not isfinite(now)
            or not isfinite(available)
            or not start < available <= now
            or now < self.time
            or type(label) is not int
            or not 0 <= label < logp.size(1)
        ):
            raise ValueError("unapproved, premature or invalid feedback")
        updated = (self.weights.log() + self.eta * logp[:, label]).softmax(0)
        self.weights = (1 - self.share) * updated + self.share / len(updated)
        del self.pending[ticket]
        self.time = now


def replay(windows, logits):
    """Use observed end as a simulated publication time. Labels read only on release."""
    if len(logits) != len(windows) or logits.ndim != 3:
        raise ValueError("one [experts,classes] tensor per window")
    seen = set()
    prev = None
    forecasts = []
    count = 0
    for i, w in enumerate(windows):
        if w.video != prev:
            if w.video in seen:
                raise ValueError("noncontiguous clip")
            seen.add(w.video)
            prev = w.video
            pending = []
            mixture = EventMixture(logits.size(1))
        while pending and pending[0][0] <= w.now:
            available, ticket, j = heappop(pending)
            mixture.feedback(ticket, w.now, available, windows[j].action, approved=True)
            count += 1
        ticket, p = mixture.issue(w.now, logits[i])
        forecasts.append(p)
        heappush(pending, (w.release, ticket, i))
    return torch.stack(forecasts).float(), count


class AdaptivePrior:
    """Mix frozen predictions and bounded online class biases for a single stream.

    Each rate performs a discounted gradient step on multinomial log loss
    evaluated at issue time. Never modify the encoder, reader or their weights.
    """

    def __init__(self, classes=13, rates=(0.0, 0.04, 0.12, 0.32), decay=0.97):
        if (
            classes < 2
            or not 0 < decay <= 1
            or not rates
            or rates[0] != 0.0
            or any(not 0 <= r <= 1 for r in rates)
        ):
            raise ValueError("need a frozen expert and stable rates")
        self.ensemble = EventMixture(len(rates))
        self.bias = torch.zeros(len(rates), classes, dtype=torch.float64)
        self.rates = torch.tensor(rates, dtype=torch.float64)[:, None]
        self.decay = decay

    def issue(self, now, logits):
        if logits.shape != self.bias.shape[1:]:
            raise ValueError("expected a single class-logit vector")
        return self.ensemble.issue(now, logits.detach().cpu()[None] + self.bias)

    def feedback(self, ticket, now, available, label, *, approved):
        _, logp = self.ensemble.pending[ticket]
        self.ensemble.feedback(ticket, now, available, label, approved=approved)
        change = -logp.exp()
        change[:, label] += 1
        self.bias.mul_(self.decay).add_(self.rates * change).clamp_(-1.5, 1.5)

    def expire(self, ticket):
        del self.ensemble.pending[ticket]


def replay_prior(windows, logits, delay=0.0):
    """Only the latest prediction for a repeated event contributes a gradient."""
    if (
        len(logits) != len(windows)
        or logits.ndim != 2
        or not isfinite(delay)
        or delay < 0
    ):
        raise ValueError("one logit vector per window and nonnegative delay required")
    predictions = []
    seen = set()
    prev = None
    count = 0
    for i, w in enumerate(windows):
        if w.video != prev:
            if w.video in seen:
                raise ValueError("noncontiguous clip")
            prev = w.video
            seen.add(prev)
            prior = AdaptivePrior(logits.size(1))
            queue = []
        due = {}
        while queue and queue[0][0] <= w.now:
            arrival, ticket, j = heappop(queue)
            past = windows[j]
            key = (arrival, past.onset)
            if key in due:
                prior.expire(due[key][0])
            due[key] = (ticket, j)
        for (arrival, _), (ticket, j) in due.items():
            prior.feedback(ticket, w.now, arrival, windows[j].action, approved=True)
            count += 1
        ticket, p = prior.issue(w.now, logits[i])
        predictions.append(p)
        heappush(queue, (w.release + delay, ticket, i))
    return torch.stack(predictions).float(), count
