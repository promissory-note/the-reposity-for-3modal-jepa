"""Distill the teacher's embedding space into a sparse word and fragment projection."""

import re
from collections import Counter

import numpy as np
import torch
from scipy.sparse import csr_matrix
from torch.nn import functional as F

from .science_fit import center_frame


def units(s):
    for w in re.findall(r"[a-z]+|\d+(?:\.\d+)?|[+>%²°³=</-]", s.casefold()):
        yield "w:" + w
        if len(w) >= 4:
            t = "^" + w + "$"
            for i in range(len(t) - 2):
                yield "c:" + t[i : i + 3]


def dictionary(texts):
    counts = Counter()
    for s in texts:
        counts.update(set(units(s)))
    words = sorted(k for k, n in counts.items() if n >= 2)
    if not words:
        raise ValueError("no shared training terms")
    return {w: i for i, w in enumerate(words)}


def matrix(vocab, texts):
    ind = []
    ptr = [0]
    data = []
    for s in texts:
        freq = Counter(units(s))
        values = [
            (vocab[k], v**0.5 * (0.22 if k.startswith("c:") else 1.0))
            for k, v in freq.items()
            if k in vocab
        ]
        norm = max(sum(v * v for _, v in values), 1.0e-12) ** 0.5
        for index, weight in values:
            ind.append(index)
            data.append(weight / norm)
        ptr.append(len(ind))
    return csr_matrix(
        (np.array(data, np.float32), ind, ptr), shape=(len(texts), len(vocab))
    )


def solve(x, y, penalty=1.0, steps=20):
    """Preconditioned conjugate gradient on normal equations, one RHS per output."""
    if not 0 < penalty or not steps >= 1 or len(y) != x.shape[0]:
        raise ValueError("invalid ridge system")
    transpose = x.T.tocsr()
    diag = x.multiply(x).sum(axis=0).A1[:, None] + penalty
    r = transpose @ y
    w = np.zeros_like(r)
    p = r / diag
    scale = (r * p).sum(0)
    for _ in range(steps):
        q = transpose @ (x @ p) + penalty * p
        alpha = scale / np.maximum((p * q).sum(0), 1.0e-15)
        w += alpha * p
        r -= alpha * q
        z = r / diag
        new = (r * z).sum(0)
        p = z + (new / np.maximum(scale, 1.0e-15)) * p
        scale = new
    return w


def fit_lexicon(phrases, teacher, observed):
    rows = observed.unique()
    texts = [phrases[i] for i in rows.tolist()]
    vocab = dictionary(texts)
    x = matrix(vocab, texts)
    frame = center_frame(teacher, rows)
    # Keep teacher energy ratios instead of whitening noisy directions.
    axes = F.normalize(frame["w"], dim=0)
    target = (teacher[rows] - frame["mu"]) @ axes
    w = solve(x, target.numpy())
    return {"vocab": vocab, "w": torch.from_numpy(w).half()}


def encode_lexicon(pack, texts):
    values = matrix(pack["vocab"], texts) @ pack["w"].float().numpy()
    return F.normalize(torch.from_numpy(values), dim=-1)
