"""Matching features are symmetric across sentences, directed within each sentence."""

import re
from collections import Counter
from difflib import SequenceMatcher

import torch
from torch import nn

from .relations import tokens

ROLE = frozenset(
    [
        "of",
        "for",
        "from",
        "to",
        "between",
        "by",
        "against",
        "as",
        "during",
        "after",
        "before",
        "since",
        "until",
        "through",
        "via",
        "with",
        "without",
        "into",
        "above",
        "below",
        "in",
        "on",
        "at",
        "out",
        "near",
        "under",
        "over",
        "than",
    ]
)
FUNCTION = ROLE | {
    "is",
    "was",
    "are",
    "be",
    "being",
    "were",
    "have",
    "has",
    "had",
    "their",
    "its",
    "a",
    "an",
    "his",
    "her",
    "it",
    "the",
    "as",
    "this",
    "that",
    "those",
    "and",
    "or",
    "but",
    "which",
    "who",
    "whose",
    "also",
    "he",
    "she",
    "they",
    "been",
}
NEG = frozenset(["no", "not", "never", "nor", "neither", "without", "only", "except"])


def summary(values):
    return [len(values), sum(values) / max(len(values), 1), max(values, default=0)]


def overlap(x, y):
    common = sum((Counter(x) & Counter(y)).values())
    total = len(x) + len(y)
    return [
        total - 2 * common,
        (total - 2 * common) / max(1, total),
        abs(len(x) - len(y)),
    ]


def bag(a, b):
    return [
        len(a) + len(b),
        *overlap(a, b),
        *overlap(set(a), set(b)),
        *overlap([s for s in a if s.isdigit()], [s for s in b if s.isdigit()]),
        *overlap([s for s in a if s in NEG], [s for s in b if s in NEG]),
    ]


def ngrams(seq, k):
    return list(zip(*(seq[i:] for i in range(k))))


def order(a, b):
    # Canonical direction for difflib's greedy tie breaking.
    a, b = sorted([a, b])
    f = []
    for n in (2, 3, 4):
        f += overlap(ngrams(a, n), ngrams(b, n))
    blocks = SequenceMatcher(None, a, b, autojunk=False).get_matching_blocks()[:-1]
    f += summary([h.size for h in blocks])
    f += [
        sum(h.size for h in blocks) / max(1, min(len(a), len(b))),
        float(a[:1] == b[:1]),
        float(a[-1:] == b[-1:]),
    ]
    ca, cb = Counter(a), Counter(b)
    loc = {w: i for i, w in enumerate(b)}
    links = [(i, loc[w]) for i, w in enumerate(a) if ca[w] == cb[w] == 1]
    shift = [j - i for i, j in links]
    f += summary([abs(i) for i in shift])
    f += [len(set(shift)), sum(i != 0 for i in shift)]
    # Crossings count exchanged entities; long adjacent swaps may preserve meaning.
    crossing = [
        (min(u - i, j - v), max(u - i, j - v))
        for k, (i, j) in enumerate(links)
        for u, v in links[k + 1 :]
        if v < j
    ]
    f += summary([s for s, _ in crossing]) + summary([t for _, t in crossing])
    f += [len(crossing) / max(1, len(links) ** 2)]
    for delta in (-2, -1, 1, 2):
        pairs = [
            (a[i + delta], b[j + delta])
            for i, j in links
            if 0 <= i + delta < len(a) and 0 <= j + delta < len(b)
        ]
        f += [
            len(pairs),
            sum(x != y for x, y in pairs),
            sum(x != y and (x in ROLE or y in ROLE) for x, y in pairs),
        ]
    return f


def attachment(seq):
    out = []
    for i, t in enumerate(seq):
        if t in ROLE or t in NEG:
            tail = [x for x in seq[i + 1 : i + 5] if x not in FUNCTION]
            if tail:
                out.append((t, tail[0]))
    return out


def align_features(one, two):
    a, b = tokens(one), tokens(two)
    content = lambda s: tuple(t for t in s if t not in FUNCTION)
    caps = lambda s: tuple(
        t.casefold() for t in re.findall(r"[A-Z][a-zA-Z]+|[0-9]+", s)
    )
    f = bag(a, b)
    f += order(a, b) + order(content(a), content(b))
    f += overlap(attachment(a), attachment(b))
    f += overlap(ngrams(caps(one), 2), ngrams(caps(two), 2))
    return f


def pair_head(width):
    return nn.Sequential(
        nn.Linear(width, 96),
        nn.GELU(),
        nn.Dropout(0.15),
        nn.Linear(96, 48),
        nn.GELU(),
        nn.Linear(48, 2),
    )


def alignment_table(pairs):
    return torch.tensor([align_features(a, b) for a, b in pairs], dtype=torch.float32)


def columns(align, jepa, mode):
    if mode == "bag":
        return align[:, :13]
    if mode == "average":
        return jepa[:, :8]
    if mode == "moments":
        return jepa
    if mode == "alignment":
        return align
    if mode == "combined":
        return torch.cat([align, jepa], -1)
    raise ValueError("unknown pair reader")
