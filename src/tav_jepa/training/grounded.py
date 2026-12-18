"""Native term encoder and optional same-sentence support. No answer positions."""

import re

import numpy as np
import torch
from scipy.sparse import csr_matrix
from torch.nn import functional as F

from ..models.science import combine
from .native_science import encode, install
from .science_data import signature
from .science_memory import terms


def size(tree):
    if isinstance(tree, dict):
        return sum(size(v) for v in tree.values())
    return tree.numel() if isinstance(tree, torch.Tensor) else 0


def lexicon(index):
    n = len(index["ptr"]) - 1
    counts = torch.bincount(index["ids"].long(), minlength=len(index["vocab"]))
    return {
        "words": list(index["vocab"]),
        "idf": ((n + 1) / (counts + 0.5)).log(),
        "signature": index["signature"],
    }


def restore(net, tok, source, patch, lex):
    if patch["source"] != source or patch["signature"] != signature(lex["words"]):
        raise ValueError("mismatched base, tokenizer or vocabulary")
    install(net, patch["state"])
    return F.normalize(encode(net, tok, lex["words"]) - patch["mean"], dim=1)


def ids(text, lex):
    return [lex[t] for t in sorted(terms(text)) if t in lex]


def queries(texts, ix, valid, lex):
    vocab = {w: i for i, w in enumerate(lex["words"])}
    rows = [ids(t, vocab) for t in texts]
    batch = []
    for indices, mask in zip(ix.tolist(), valid.tolist(), strict=True):
        q = rows[indices[0]]
        sign = (
            -1
            if re.search(r"\b(not|except|least|false)\b", texts[indices[0]].casefold())
            else 1
        )
        for a, ok in zip(indices[1:], mask, strict=True):
            answer = rows[a] if ok else []
            remaining = sorted(set(answer) - set(q))
            batch.append(
                (
                    q,
                    remaining,
                    sign,
                    1 - len(remaining) / len(answer) if answer else 0.0,
                )
            )
    return batch


def semantic(batch, table):
    z = table.numpy()
    out = np.zeros((len(batch), 7), np.float32)
    for i, (q, a, sign, overlap) in enumerate(batch):
        if not q or not a:
            continue
        left, right = z[q], z[a]
        sim = left @ right.T
        norms = np.linalg.norm(left.sum(0)) * np.linalg.norm(right.sum(0))
        cos = sim.sum() / max(float(norms), 1e-6)
        out[i] = [
            cos,
            sim.max(),
            sim.mean(),
            sim.max(0).mean(),
            sim.max(1).mean(),
            sign * cos,
            sign * sim.max(),
        ]
    return torch.from_numpy(out).reshape(-1, 5, 7)


class FactIndex:
    """Sparse product with a shared sentence index, followed by nonlinear pooling."""

    def __init__(self, index, lex):
        if index["signature"] != lex["signature"] or index["vocab"] != {
            w: i for i, w in enumerate(lex["words"])
        }:
            raise ValueError("inconsistent memory")
        ind, ptr = index["ids"].numpy(), index["ptr"].numpy()
        if (
            len(ind) == 0
            or len(ptr) < 2
            or ptr[0] != 0
            or ptr[-1] != len(ind)
            or (np.diff(ptr) < 0).any()
            or ind.min() < 0
            or ind.max() >= len(lex["words"])
        ):
            raise ValueError("invalid posting coordinates")
        lengths = np.diff(ptr)
        scale = np.sqrt(2 / (1 + lengths / lengths.mean())).astype(np.float32)
        self.posts = csr_matrix(
            (np.repeat(scale, lengths), ind, ptr),
            shape=(len(lengths), len(lex["words"])),
        ).T.tocsr()
        self.idf = lex["idf"].numpy()

    def _lookup(self, rows):
        ptr = np.cumsum([0] + [len(r) for r in rows])
        ids = np.asarray([j for r in rows for j in r], dtype=np.int32)
        scale = np.repeat(np.maximum(1, np.diff(ptr)) ** -0.5, np.diff(ptr))
        x = csr_matrix(
            ((self.idf[ids] * scale).astype(np.float32), ids, ptr),
            shape=(len(rows), len(self.idf)),
        )
        return x @ self.posts

    def features(self, batch):
        if len(batch) % 5:
            raise ValueError("expected five padded slots")
        out = np.zeros((len(batch), 7), np.float32)
        for start in range(0, len(batch), 320):
            block = batch[start : start + 320]
            q = self._lookup([r[0] for r in block[::5]])
            a = self._lookup([r[1] for r in block])
            support = q[np.arange(len(block)) // 5].multiply(a).tocsr()
            for i, (_, _, sign, overlap) in enumerate(block):
                m = np.sqrt(support.data[support.indptr[i] : support.indptr[i + 1]])
                best = m.max(initial=0)
                top = np.partition(m, -4)[-4:].sum() if len(m) > 4 else m.sum()
                opt = a.data[a.indptr[i] : a.indptr[i + 1]].max(initial=0)
                out[start + i] = [
                    best,
                    top / 4,
                    np.log1p(len(m)),
                    overlap,
                    opt,
                    sign * best,
                    sign * top / 4,
                ]
        return torch.from_numpy(out).reshape(-1, 5, 7)


def uncertain(z, threshold):
    top = z.topk(2, dim=1).values
    return top[:, 0] - top[:, 1] <= threshold


def adaptive(batch, features, valid, readout, memory):
    z = combine({"native": features}, valid, readout["native"])
    ask = uncertain(z, readout["threshold"])
    if ask.any():
        subset = [
            x
            for i in ask.nonzero().flatten().tolist()
            for x in batch[i * 5 : i * 5 + 5]
        ]
        z[ask] = combine(
            {"native": features[ask], "facts": memory.features(subset)},
            valid[ask],
            readout["hybrid"],
        )
    return z, ask


def fanout(scores, docs, limit=32):
    """Length-normalized projection of a bounded set of facts onto connector words."""
    scores.eliminate_zeros()
    scores.sort_indices()
    for i in range(scores.shape[0]):
        sl = slice(scores.indptr[i], scores.indptr[i + 1])
        v = scores.data[sl]
        if len(v) > limit:
            v[np.argsort(-v, kind="stable")[limit:]] = 0
        if len(v):
            v[:] = (v / v.max()) ** 3
            v /= v.sum()
    scores.eliminate_zeros()
    return scores @ docs


def bridges(memory, batch):
    """Contraction over two distinct sentences and a common linking word."""
    docs = memory.posts.T.tocsr()
    out = np.zeros((len(batch), 6), np.float32)
    for start in range(0, len(batch), 320):
        block = batch[start : start + 320]
        q = memory._lookup([r[0] for r in block[::5]])[np.arange(len(block)) // 5]
        a = memory._lookup([r[1] for r in block])
        # Forbid direct evidence and repeated query/answer words as connectors.
        common = q.multiply(a).tocsr()
        common.data.fill(1)
        left = fanout(q - q.multiply(common), docs)
        right = fanout(a - a.multiply(common), docs)
        pair = left.multiply(right).tocsr()
        norms = np.sqrt(
            np.asarray(left.multiply(left).sum(1)).ravel()
            * np.asarray(right.multiply(right).sum(1)).ravel()
        )
        for i, (_, _, sign, _) in enumerate(block):
            sl = slice(pair.indptr[i], pair.indptr[i + 1])
            v = pair.data[sl]
            weights = memory.idf[pair.indices[sl]]
            cos = v.sum() / max(1e-6, float(norms[i]))
            mass = np.sqrt(v).dot(weights) if len(v) else 0.0
            best = (np.sqrt(v) * weights).max(initial=0)
            out[start + i] = [
                cos,
                mass,
                best,
                np.log1p(len(v)),
                sign * cos,
                sign * best,
            ]
    return torch.from_numpy(out).reshape(-1, 5, 6)


def protected(facts, hybrid, cutoff):
    """Permit semantic corrections only if the memory has little preference."""
    weak = uncertain(facts, cutoff)
    return torch.where(weak[:, None], hybrid, facts)


def term_states(net, tok, source, patch, lex, batch):
    """Temporary QA weights on an exclusive eval instance. Restore the original even on errors."""
    from copy import deepcopy

    if (
        net.training
        or source != patch["source"]
        or signature(lex["words"]) != patch["signature"]
    ):
        raise ValueError("mismatched QA model")
    selected = sorted({j for q, a, _, _ in batch for j in q + a})
    remap = {old: new for new, old in enumerate(selected)}
    small = [
        ([remap[j] for j in q], [remap[j] for j in a], s, v) for q, a, s, v in batch
    ]
    if not selected:
        return small, torch.empty((0, len(patch["mean"])))
    original = net.encoders["text"]
    proj = net.projections["text"]
    try:
        net.encoders["text"] = deepcopy(original)
        net.projections["text"] = deepcopy(proj)
        install(net, patch["state"])
        values = encode(net, tok, [lex["words"][j] for j in selected])
        return small, F.normalize(values - patch["mean"], dim=1)
    finally:
        net.encoders["text"] = original
        net.projections["text"] = proj
