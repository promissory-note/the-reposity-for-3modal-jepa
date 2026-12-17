"""Predict held-out term states using only the other terms from the same training sentence."""

from collections import Counter

import numpy as np
import torch
from scipy.sparse import csr_matrix, diags
from torch.nn import functional as F

from .science_fit import center_frame, project
from .science_memory import terms


def incidence(texts, vocab):
    indices = []
    ptr = [0]
    for s in texts:
        indices.extend(vocab[t] for t in sorted(terms(s)) if t in vocab)
        ptr.append(len(indices))
    return csr_matrix(
        (np.ones(len(indices), np.float32), indices, ptr),
        shape=(len(texts), len(vocab)),
    )


def masked_pairs(facts, minimum=3):
    counts = Counter(t for f in facts for t in terms(f))
    vocab = {
        t: i for i, t in enumerate(sorted(k for k, n in counts.items() if n >= minimum))
    }
    if not vocab:
        raise ValueError("empty vocabulary")
    x = incidence(facts, vocab)
    freq = np.asarray(x.sum(0)).flatten()
    length = np.asarray(x.sum(1)).flatten()
    # Each source distributes its vote over the remaining terms of that sentence.
    pairs = (x.T @ diags(1 / np.maximum(1, length - 1)) @ x).tocsr()
    pairs.setdiag(0)
    pairs.eliminate_zeros()
    weight = diags((freq + 1) ** -0.5)
    transition = (weight @ pairs @ weight).tocsr()
    idf = torch.from_numpy(np.log((len(facts) + 1) / (freq + 0.5)))
    return vocab, idf, transition


def concept_table(vocab, idf, transition, raw, random_seed=None):
    if random_seed is None:
        z = project(raw, center_frame(raw, torch.arange(len(raw))))
    else:
        z = F.normalize(
            torch.randn(
                len(vocab), 128, generator=torch.Generator().manual_seed(random_seed)
            ),
            dim=-1,
        )
    predicted = F.normalize(torch.from_numpy(transition @ z.numpy()), dim=-1)
    return {
        "vocab": vocab,
        "source": z.half(),
        "predicted": predicted.half(),
        "idf": idf,
    }


def concept_vectors(table, texts):
    x = incidence(texts, table["vocab"]) @ diags(table["idf"].numpy())
    return tuple(
        F.normalize(torch.from_numpy(x @ table[k].float().numpy()), dim=-1)
        for k in ("source", "predicted")
    )


def concept_scores(vectors, ids):
    a, b = vectors

    def dot(left, right):
        return (left[ids[:, 0], None] * right[ids[:, 1:]]).sum(-1)

    return torch.stack([dot(a, a), dot(b, a), dot(a, b), dot(b, b)], dim=-1)
