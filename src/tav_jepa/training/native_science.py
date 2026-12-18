"""Fit V9 native shared language states to a masked-term prediction target."""

import json
import re
from collections import Counter
from zipfile import ZipFile

import numpy as np
import torch
from scipy.sparse import diags
from scipy.sparse.linalg import eigsh
from torch.nn import functional as F

from ..models.science_text import verbalize
from .atg_race import split
from .science_concepts import incidence
from .science_data import SCI, corpus, key, signature
from .science_memory import terms


def fitting_rows(root):
    rows, dev, facts = corpus(root)
    fit, search, cal, guard = split(rows)
    banned = set()
    with ZipFile(root / "sci.zip") as f:
        support = json.loads(f.read(SCI + "train.json"))
    for item in [rows[int(i)] for i in torch.cat((search, cal, guard))]:
        if item.dataset == "sciq":
            paragraph = support[int(item.name.split("-")[1])]["support"]
            banned.update(key(s) for s in re.split(r"(?<=[.!?])\s+", paragraph))
    strict = [s for s in facts if key(s) not in banned]
    # Only the fit questions supply gold information.
    train = [rows[i] for i in fit]
    pairs = [r.question + " " + r.choices[r.gold] for r in train]
    return strict, pairs, rows, dev


def postings(sentences):
    counts = Counter(w for s in sentences for w in terms(s))
    vocab = {w: i for i, w in enumerate(sorted(k for k, v in counts.items() if v >= 2))}
    if not 0 < len(vocab) <= 32768:
        raise ValueError("need 1-32768 recurrent words for int16 coordinates")
    x = incidence(sentences, vocab).tocsr()
    if x.nnz > np.iinfo(np.int32).max:
        raise ValueError("too many postings")
    x.sort_indices()
    return x, {
        "vocab": vocab,
        "ids": torch.tensor(x.indices, dtype=torch.int16),
        "ptr": torch.tensor(x.indptr, dtype=torch.int32),
        "signature": signature(sentences),
    }


def masked_kernel(x):
    # Every word predicts OTHER words in a training sentence. Normalize by
    # context length and damp rare associations before taking positive PMI.
    weights = 1 / np.maximum(1, np.diff(x.indptr) - 1)
    c = (x.T @ diags(weights) @ x).tocsr()
    c.setdiag(0)
    c.eliminate_zeros()
    c = c.tocoo()
    margin = np.bincount(c.row, weights=c.data, minlength=x.shape[1])
    if margin.sum() == 0:
        raise ValueError("no term pairs")
    expected = (margin[c.row] + 2) * (margin[c.col] + 2) / margin.sum()
    c.data = np.maximum(np.log(c.data / expected), 0) * np.sqrt(c.data / (c.data + 0.3))
    c = c.tocsr()
    c.eliminate_zeros()
    degree = np.asarray(c.sum(0)).ravel()
    scale = diags(np.maximum(degree, 1) ** (-0.45))
    return (scale @ c @ scale).tocsr()


def targets(x, width):
    kernel = masked_kernel(x)
    # Leading positive modes of a symmetric prediction operator. Local target
    # codes are computed once, never from validation/test contexts.
    values, vecs = eigsh(
        kernel,
        k=width + 1,
        which="LA",
        v0=np.random.default_rng(42).normal(size=x.shape[1]),
        tol=1e-5,
    )
    z = vecs[:, :-1] * np.sqrt(values[:-1].clip(min=0))
    return F.normalize(torch.from_numpy(z).float(), dim=1)


def token_ids(tok, words):
    return [tok.sp.encode(verbalize(w), out_type=int) for w in words]


def states(net, tok, seqs):
    ids = torch.nn.utils.rnn.pad_sequence(
        [torch.tensor(s, dtype=torch.long) for s in seqs],
        batch_first=True,
        padding_value=tok.pad_id,
    )
    mask = ids != tok.pad_id
    b = {
        "input_ids": ids,
        "attention_mask": mask,
        "type_ids": mask.long() * tok.text_type_id("user_instruction"),
        "language_ids": mask.long() * tok.language_id("en"),
        "time_values": mask.float() * 0.5,
    }
    out = net.projections["text"](net.encoders["text"](**b))
    return out.shared.sum(1) / mask.sum(1)[:, None].clamp_min(1)


@torch.no_grad()
def encode(net, tok, words):
    net.eval()
    seqs = token_ids(tok, words)
    order = sorted(range(len(words)), key=lambda i: len(seqs[i]))
    parts = []
    for start in range(0, len(order), 256):
        parts.append(states(net, tok, [seqs[i] for i in order[start : start + 256]]))
    return torch.cat(parts)[torch.argsort(torch.tensor(order))]


def train(net, tok, words, target, seed, epochs):
    torch.manual_seed(seed)
    net.eval().requires_grad_(False)
    text = net.encoders["text"].requires_grad_(True)
    proj = net.projections["text"].shared_head.requires_grad_(True)
    opt = torch.optim.AdamW(
        [
            {"params": [text.token_embedding.weight], "lr": 0.045, "weight_decay": 0.0},
            {
                "params": [
                    p
                    for n, p in text.named_parameters()
                    if n != "token_embedding.weight"
                ]
                + list(proj.parameters()),
                "lr": 0.001,
                "weight_decay": 0.01,
            },
        ]
    )
    ids = token_ids(tok, words)
    indices = torch.tensor(sorted({j for row in ids for j in row}))
    history = []
    for epoch in range(epochs):
        total = 0
        # Short buckets for CPU attention. Shuffle word order and avoid
        # homogeneous batches of long rows by interleaving random groups.
        for pool in torch.randperm(len(ids)).split(1536):
            order = sorted(pool.tolist(), key=lambda i: len(ids[i]))
            for k in range(0, len(order), 256):
                idx = order[k : k + 256]
                if len(idx) < 2:
                    continue
                h = states(net, tok, [ids[i] for i in idx])
                pred = F.normalize(h - h.mean(0), dim=-1)
                y = target[idx]
                logits = pred @ y.T / 0.07
                gold = torch.arange(len(idx))
                loss = (
                    (F.cross_entropy(logits, gold) + F.cross_entropy(logits.T, gold))
                    * 0.5
                    + 1
                    - (pred * y).sum(-1).mean()
                )
                opt.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(
                    [p for p in net.parameters() if p.requires_grad],
                    1.0,
                    error_if_nonfinite=True,
                )
                opt.step()
                total += float(loss.detach()) * len(idx)
        history.append(total / len(ids))
        print("epoch", epoch + 1, history[-1], flush=True)
    return indices, history


def patch(net, indices):
    text = net.encoders["text"]
    if indices.numel() == 0 or indices.max() > 32767:
        raise ValueError("invalid token rows")
    return {
        "rows": indices.to(torch.int16),
        "values": text.token_embedding.weight[indices].detach().clone(),
        "encoder": {
            k: v.detach().clone()
            for k, v in text.state_dict().items()
            if k != "token_embedding.weight"
        },
        "shared": net.projections["text"].shared_head.state_dict(),
    }


@torch.no_grad()
def install(net, pack):
    # Use only on a separately loaded QA instance. Do not change the AV model.
    text = net.encoders["text"]
    rows = pack["rows"].long()
    if (
        not len(rows)
        or rows.min() < 0
        or rows.max() >= text.vocab_size
        or not (rows[1:] > rows[:-1]).all()
    ):
        raise ValueError("bad token rows")
    text.token_embedding.weight.index_copy_(0, rows, pack["values"])
    text.load_state_dict(
        {**pack["encoder"], "token_embedding.weight": text.token_embedding.weight},
        strict=True,
    )
    net.projections["text"].shared_head.load_state_dict(pack["shared"], strict=True)
    return net.eval()
