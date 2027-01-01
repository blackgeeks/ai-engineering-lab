"""Retrieval with BM25, TF-IDF cosine, or both merged with reciprocal rank fusion."""
import math
from collections import Counter
from collections.abc import Callable

from .chunker import Chunk
from .tokenizer import TOKENIZERS

MODES = ("bm25", "tfidf", "hybrid")


class HybridRetriever:
    def __init__(self, chunks: list[Chunk], k1: float = 1.5, b: float = 0.75, rrf_k: int = 60,
                 tokenizer: Callable[[str], list[str]] = TOKENIZERS["basic"]):
        if not chunks:
            raise ValueError("at least one chunk is required")
        self.chunks, self.k1, self.b, self.rrf_k = chunks, k1, b, rrf_k
        self.tokenizer = tokenizer
        self.counts = [Counter(tokenizer(f"{c.heading} {c.text}")) for c in chunks]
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

    def _coverage(self, terms: list[str], i: int) -> float:
        """Share of the query's IDF weight found in chunk i, from 0 to 1.

        Words that appear nowhere in the corpus get the highest IDF, so a question about an
        unknown subject scores low even when its other words match.
        """
        unique = dict.fromkeys(terms)  # distinct terms in a stable order
        total = sum(self._idf(t) for t in unique)
        return sum(self._idf(t) for t in unique if self.counts[i][t]) / total if total else 0.0

    def _rank(self, scorer: Callable[[list[str], int], float], terms: list[str],
              candidates: list[int]) -> list[tuple[float, int]]:
        """(score, chunk index) for every candidate that matches, best first; ties keep document order."""
        scores = ((scorer(terms, i), i) for i in candidates)
        return sorted((s for s in scores if s[0] > 0), key=lambda s: (-s[0], s[1]))

    def search(self, query: str, top_k: int = 3, mode: str = "hybrid",
               min_coverage: float = 0.0) -> list[tuple[Chunk, float]]:
        """Return up to top_k (chunk, score) pairs. Score scales differ between modes.

        min_coverage drops chunks that hold too little of the question (see _coverage), so the
        result can be empty. The default of 0 keeps every chunk that shares a term.
        """
        if mode not in MODES:
            raise ValueError(f"mode must be one of {MODES}, not {mode!r}")
        if not 0 <= min_coverage <= 1:
            raise ValueError(f"min_coverage must be between 0 and 1, not {min_coverage}")
        terms = self.tokenizer(query)
        candidates = [i for i in range(len(self.chunks)) if self._coverage(terms, i) >= min_coverage]
        if mode != "hybrid":
            scorer = self._bm25 if mode == "bm25" else self._cosine
            return [(self.chunks[i], score) for score, i in self._rank(scorer, terms, candidates)[:top_k]]
        fused: Counter = Counter()
        for scorer in (self._bm25, self._cosine):
            for rank, (_, i) in enumerate(self._rank(scorer, terms, candidates), start=1):
                fused[i] += 1 / (self.rrf_k + rank)
        return [(self.chunks[i], score) for i, score in fused.most_common(top_k)]
