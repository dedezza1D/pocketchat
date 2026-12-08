"""BM25: rank passages by how well their words match a question, with no model involved.

A passage scores higher when it contains the question's words, more so for words that are rare
across all passages (idf) and for passages that are short (a match in a short passage says more).
k1 limits how much repeating a word keeps adding; b sets how much the passage length counts.
idf uses log(1 + (N - n + 0.5) / (n + 0.5)), which stays positive even for words in most passages.
"""

from __future__ import annotations

import math
import re
from collections import Counter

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
