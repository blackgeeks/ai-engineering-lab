"""Retrieval with BM25, TF-IDF cosine, or both merged with reciprocal rank fusion."""
import math
import re
from collections import Counter
from collections.abc import Callable

from .chunker import Chunk

STOPWORDS = set("a an and are as at be by do does for from how i in is it my of on or the to was what when which with".split())


MODES = ("bm25", "tfidf", "hybrid")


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

    def _rank(self, scorer: Callable[[list[str], int], float], terms: list[str]) -> list[tuple[float, int]]:
        """(score, chunk index) for every chunk that matches, best first; ties keep document order."""
        scores = ((scorer(terms, i), i) for i in range(len(self.chunks)))
        return sorted((s for s in scores if s[0] > 0), key=lambda s: (-s[0], s[1]))

    def search(self, query: str, top_k: int = 3, mode: str = "hybrid") -> list[tuple[Chunk, float]]:
        """Return up to top_k (chunk, score) pairs. Score scales differ between modes."""
        if mode not in MODES:
            raise ValueError(f"mode must be one of {MODES}, not {mode!r}")
        terms = tokenize(query)
        if mode != "hybrid":
            scorer = self._bm25 if mode == "bm25" else self._cosine
            return [(self.chunks[i], score) for score, i in self._rank(scorer, terms)[:top_k]]
        fused: Counter = Counter()
        for scorer in (self._bm25, self._cosine):
            for rank, (_, i) in enumerate(self._rank(scorer, terms), start=1):
                fused[i] += 1 / (self.rrf_k + rank)
        return [(self.chunks[i], score) for i, score in fused.most_common(top_k)]
