"""Hybrid retrieval: BM25 and TF-IDF cosine rankings merged with reciprocal rank fusion."""
import math
import re
from collections import Counter

from .chunker import Chunk

STOPWORDS = set("a an and are as at be by do does for from how i in is it my of on or the to was what when which with".split())


def tokenize(text: str) -> list[str]:
    return [t for t in re.findall(r"[a-z0-9]+", text.lower()) if t not in STOPWORDS]


class HybridRetriever:
    def __init__(self, chunks: list[Chunk], k1: float = 1.5, b: float = 0.75, rrf_k: int = 60):
        if not chunks:
            raise ValueError("at least one chunk is required")
        self.chunks, self.k1, self.b, self.rrf_k = chunks, k1, b, rrf_k
        self.counts = [Counter(tokenize(f"{c.heading} {c.text}")) for c in chunks]
        self.lengths = [sum(c.values()) for c in self.counts]
        self.avg_length = sum(self.lengths) / len(chunks) or 1.0
        self.df = Counter(term for counts in self.counts for term in counts)
        self.norms = [math.sqrt(sum((n * self._idf(t)) ** 2 for t, n in c.items())) for c in self.counts]

    def _idf(self, term: str) -> float:
        n, df = len(self.chunks), self.df[term]
        return math.log(1 + (n - df + 0.5) / (df + 0.5))

    def _bm25(self, terms: list[str], i: int) -> float:
        score = 0.0
        for term in terms:
            tf = self.counts[i][term]
            if tf:
                norm = self.k1 * (1 - self.b + self.b * self.lengths[i] / self.avg_length)
                score += self._idf(term) * tf * (self.k1 + 1) / (tf + norm)
        return score

    def _cosine(self, terms: list[str], i: int) -> float:
        query = Counter(terms)
        query_norm = math.sqrt(sum((n * self._idf(t)) ** 2 for t, n in query.items()))
        if not query_norm or not self.norms[i]:
            return 0.0
        dot = sum(n * self.counts[i][t] * self._idf(t) ** 2 for t, n in query.items())
        return dot / (query_norm * self.norms[i])

    def search(self, query: str, top_k: int = 3) -> list[tuple[Chunk, float]]:
        terms = tokenize(query)
        fused: Counter = Counter()
        for scorer in (self._bm25, self._cosine):
            scores = [(scorer(terms, i), i) for i in range(len(self.chunks))]
            ranked = sorted((s for s in scores if s[0] > 0), key=lambda s: (-s[0], s[1]))
            for rank, (_, i) in enumerate(ranked, start=1):
                fused[i] += 1 / (self.rrf_k + rank)
        return [(self.chunks[i], score) for i, score in fused.most_common(top_k)]
