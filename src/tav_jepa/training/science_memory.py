"""Sparse sentence memory. Query and candidate must independently support the same fact."""

import re
from collections import Counter
from math import log

import numpy as np
from scipy.sparse import csr_matrix

STOP = frozenset(
    [
        "a",
        "an",
        "the",
        "this",
        "these",
        "those",
        "that",
        "of",
        "to",
        "and",
        "or",
        "for",
        "in",
        "on",
        "only",
        "if",
        "there",
        "following",
        "which",
        "who",
        "what",
        "why",
        "when",
        "most",
        "likely",
        "can",
        "be",
        "are",
        "is",
        "do",
        "does",
        "you",
        "your",
        "his",
        "her",
        "their",
        "where",
        "some",
        "it",
        "its",
        "they",
        "he",
        "she",
        "was",
        "were",
        "would",
        "will",
        "should",
        "best",
        "describe",
        "describes",
        "correctly",
        "explain",
        "explains",
        "answer",
        "one",
        "has",
        "have",
        "how",
        "many",
        "had",
        "from",
        "about",
        "more",
        "may",
        "called",
        "any",
        "as",
        "with",
        "by",
        "at",
        "into",
        "such",
        "than",
        "also",
        "could",
        "two",
        "choice",
        "known",
        "each",
        "due",
        "been",
        "example",
        "statement",
        "information",
        "shown",
        "between",
        "very",
        "same",
        "used",
        "after",
        "being",
        "type",
        "we",
        "all",
        "usually",
    ]
)


def stem(s):
    if len(s) > 5 and s.endswith("ies"):
        return s[:-3] + "y"
    for suffix in ("ing", "ed", "s"):
        if (
            len(s) > len(suffix) + 3
            and s.endswith(suffix)
            and not s.endswith(("ss", "us", "is"))
        ):
            return s[: -len(suffix)]
    return s


def terms(text):
    return {stem(t) for t in re.findall("[a-z0-9]+", text.casefold()) if t not in STOP}


class Evidence:
    def __init__(self, facts):
        counter = Counter()
        groups = [sorted(terms(f)) for f in facts]
        for g in groups:
            counter.update(g)
        self.vocab = {w: i for i, w in enumerate(sorted(counter))}
        if not self.vocab:
            raise ValueError("empty fact index")
        n = len(groups)
        self.idf = {w: log((n + 1) / (c + 0.5)) for w, c in counter.items()}
        length = np.mean(list(map(len, groups)))
        ind = [self.vocab[w] for g in groups for w in g]
        ptr = np.cumsum([0, *map(len, groups)])
        weights = np.repeat(
            np.sqrt((1 + 9 / length) / (1 + np.diff(ptr) / length)), np.diff(ptr)
        )
        self.postings = csr_matrix(
            (weights.astype(np.float32), ind, ptr), shape=(n, len(counter))
        ).T.tocsr()

    def query(self, strings):
        rows = []
        used = []
        partial = []
        for q, options in strings:
            words = terms(q)
            used.append((len(rows), len(options)))
            rows.append(words)
            for option in options:
                other = terms(option)
                rows.append(other - words)
                partial.append(len(other & words) / max(len(other), 1))
        ids = []
        data = []
        ptr = [0]
        for row in rows:
            scale = max(1.0, len(row) ** 0.5)
            for w in sorted(row):
                if w in self.vocab:
                    ids.append(self.vocab[w])
                    data.append(self.idf[w] / scale)
            ptr.append(len(data))
        hits = (
            csr_matrix(
                (np.asarray(data, np.float32), ids, ptr),
                shape=(len(rows), len(self.vocab)),
            )
            @ self.postings
        ).toarray()
        result = np.zeros((len(strings), 5, 6), dtype=np.float32)
        h = 0
        for i, (start, n) in enumerate(used):
            q = hits[start]
            candidate = hits[start + 1 : start + n + 1]
            match = np.sqrt(candidate * q)
            k = min(4, match.shape[-1])
            negative = bool(
                re.search(r"\b(not|except|least|false)\b", strings[i][0].casefold())
            )
            result[i, :n, 0] = match.max(1)
            result[i, :n, 1] = np.partition(match, -k, axis=1)[:, -k:].mean(1)
            result[i, :n, 2] = np.log1p(np.count_nonzero(match, axis=1))
            result[i, :n, 3] = np.asarray(partial[h : h + n])
            result[i, :n, 4] = candidate.max(1)
            result[i, :n, 5] = result[i, :n, 0] * (-1.0 if negative else 1.0)
            h += n
        return result
