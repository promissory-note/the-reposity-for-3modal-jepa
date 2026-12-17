"""Weak English role and polarity features. None is used as a hard decision."""

import re

import torch

from .alignment import FUNCTION, NEG, overlap

AUX = {
    "did",
    "do",
    "does",
    "will",
    "would",
    "could",
    "cannot",
    "have",
    "has",
    "had",
    "on",
    "in",
    "at",
    "during",
    "yesterday",
    "today",
    "tomorrow",
}
REVERSE = {"after": "before", "below": "above", "behind": "ahead", "under": "over"}
DIRECT = set(REVERSE.values())


def lexical_claim(sentence):
    parts = re.findall(
        r"[A-Za-z0-9]+", re.sub(r"n['’]t\b", " not", sentence, flags=re.IGNORECASE)
    )
    words = [s.casefold() for s in parts]
    anchors = [
        (i, k)
        for i, (s, k) in enumerate(zip(parts, words, strict=True))
        if (s[0].isupper() or s.isdigit()) and k not in FUNCTION | AUX
    ]
    edges = set()
    for i, w in enumerate(words):
        if w in REVERSE or w in DIRECT:
            left = [s for j, s in anchors if j < i]
            right = [s for j, s in anchors if j > i]
            if left and right:
                a, b = left[-1], right[0]
                edges.add((REVERSE[w], b, a) if w in REVERSE else (w, a, b))
    if "from" in words and "to" in words:
        start = words.index("from")
        ends = [i for i, w in enumerate(words) if w == "to" and i > start]
        if ends:
            end = ends[0]
            src = [s for j, s in anchors if start < j < end]
            dst = [s for j, s in anchors if end < j]
            if src and dst:
                edges.add(("route", src[0], dst[0]))
    passive = any(
        w == "by"
        and any(
            t in {"be", "was", "is", "were", "been", "are"}
            for t in words[max(0, i - 4) : i]
        )
        for i, w in enumerate(words)
    )
    agent = []
    if len(anchors) >= 2:
        first, second = anchors[0][1], anchors[1][1]
        agent = [(second, first) if passive else (first, second)]

    def stem(k):
        if len(k) > 4 and k.endswith("ed"):
            return k[:-2]
        return k

    content = [stem(k) for k in words if k not in FUNCTION | NEG | AUX]
    return (
        sum(w in {"not", "no", "never", "neither", "without", "cannot"} for w in words),
        edges,
        agent,
        passive,
        content,
    )


def claim_features(left, right):
    n, a, x, p, u = lexical_claim(left)
    m, b, y, q, v = lexical_claim(right)
    return [
        abs(n - m),
        min(n, m),
        int(n % 2 != m % 2),
        len(a & b),
        len(a & {(k, j, i) for k, i, j in b}),
        len(a ^ b),
        int(bool(x) and x == y),
        int(bool(x and y) and x[0] == y[0][::-1]),
        int(p != q),
        int(p and q),
        *overlap(u, v),
    ]


def claim_table(pairs):
    return torch.tensor([claim_features(a, b) for a, b in pairs], dtype=torch.float32)
