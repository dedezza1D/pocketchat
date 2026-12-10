"""Rank passages for a question: by shared words (BM25), by vectors (DenseIndex), or by merging rankings.

BM25 needs no model. A passage scores higher when it contains the question's words, more so for
words that are rare across all passages (idf) and for passages that are short (a match in a short
passage says more). k1 limits how much repeating a word keeps adding; b sets how much the passage
length counts. idf uses log(1 + (N - n + 0.5) / (n + 0.5)), which stays positive even for words in
most passages.

DenseIndex takes the embedding model as a function from texts to vectors, so this module imports
no model library.
"""

from __future__ import annotations

import math
import re
from collections import Counter
from collections.abc import Callable, Sequence

import numpy as np

_WORD = re.compile(r"[a-z0-9]+")


def words(text: str) -> list[str]:
    return _WORD.findall(text.lower())


class BM25:
    def __init__(self, passages: list[str], k1: float = 1.5, b: float = 0.75):
        self.k1, self.b = k1, b
        self.counts = [Counter(words(p)) for p in passages]
        self.lengths = [sum(c.values()) for c in self.counts]
        self.avg_length = sum(self.lengths) / len(passages)
        df = Counter(w for c in self.counts for w in c)
        self.idf = {w: math.log(1 + (len(passages) - n + 0.5) / (n + 0.5)) for w, n in df.items()}
        self.postings: dict[str, list[int]] = {}
        for i, c in enumerate(self.counts):
            for w in c:
                self.postings.setdefault(w, []).append(i)

    def scores(self, query: str) -> dict[int, float]:
        """Score of every passage that shares a word with the query; each query word counts once."""
        out: dict[int, float] = {}
        for w in set(words(query)):
            for i in self.postings.get(w, []):
                f = self.counts[i][w]
                norm = f + self.k1 * (1 - self.b + self.b * self.lengths[i] / self.avg_length)
                out[i] = out.get(i, 0.0) + self.idf[w] * f * (self.k1 + 1) / norm
        return out

    def search(self, query: str, k: int | None = None) -> list[int]:
        """Passage indices from best to worst; equal scores keep the passages' order."""
        s = self.scores(query)
        return sorted(s, key=lambda i: (-s[i], i))[:k]


class DenseIndex:
    """Passages ranked by the cosine between their vector and the question's, embedded once up front."""

    def __init__(self, passages: list[str], embed: Callable[[list[str]], np.ndarray], query_prefix: str = ""):
        self.embed, self.query_prefix = embed, query_prefix
        self.vectors = _unit(np.asarray(embed(passages), dtype=np.float32))

    def scores(self, query: str) -> np.ndarray:
        return self.vectors @ _unit(np.asarray(self.embed([self.query_prefix + query]), dtype=np.float32))[0]

    def search(self, query: str, k: int | None = None) -> list[int]:
        """Every passage from best to worst; equal scores keep the passages' order."""
        return np.argsort(-self.scores(query), kind="stable")[:k].tolist()


def _unit(v: np.ndarray) -> np.ndarray:
    return v / np.linalg.norm(v, axis=1, keepdims=True)


def fuse(rankings: list[list[int]], k: int = 60) -> list[int]:
    """Reciprocal Rank Fusion: a passage gets 1 / (k + rank) from each ranking it is in, and the sums decide.

    Only ranks count, so BM25 scores and cosines need no common scale. k = 60, from Cormack et al. (2009),
    keeps one first place from outweighing a passage that every ranking puts near the top.
    """
    score: dict[int, float] = {}
    for ranking in rankings:
        for r, i in enumerate(ranking, start=1):
            score[i] = score.get(i, 0.0) + 1 / (k + r)
    return sorted(score, key=lambda i: (-score[i], i))


def rerank(query: str, ranking: list[int], passages: list[str],
           score: Callable[[list[tuple[str, str]]], Sequence[float]], top: int = 20) -> list[int]:
    """The first `top` passages reordered by `score`, which reads question and passage together; the rest
    keep their places after them."""
    head = ranking[:top]
    s = score([(query, passages[i]) for i in head])
    return [head[j] for j in sorted(range(len(head)), key=lambda j: (-s[j], j))] + ranking[top:]


def rank_of(ranking: list[int], passage: int) -> int | None:
    return ranking.index(passage) + 1 if passage in ranking else None


def recall_at(ranks: list[int | None], k: int) -> float:
    return sum(r is not None and r <= k for r in ranks) / len(ranks)


def mrr(ranks: list[int | None]) -> float:
    """Mean of 1 / rank of the right passage, 0 when the ranking does not contain it."""
    return sum(1 / r for r in ranks if r) / len(ranks)
