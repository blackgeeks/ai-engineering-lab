"""Retrieval with BM25, TF-IDF cosine or embeddings, merged with reciprocal rank fusion."""
import math
from collections import Counter
from collections.abc import Callable

from .chunker import Chunk
from .embeddings import Embedder, unit
from .tokenizer import TOKENIZERS

MODES = ("bm25", "tfidf", "hybrid")  # need no embedder
ALL_MODES = (*MODES, "dense")


class HybridRetriever:
    def __init__(self, chunks: list[Chunk], k1: float = 1.5, b: float = 0.75, rrf_k: int = 60,
                 tokenizer: Callable[[str], list[str]] = TOKENIZERS["basic"],
                 embedder: Embedder | None = None):
        if not chunks:
            raise ValueError("at least one chunk is required")
        self.chunks, self.k1, self.b, self.rrf_k = chunks, k1, b, rrf_k
        self.tokenizer = tokenizer
        self.counts = [Counter(tokenizer(f"{c.heading} {c.text}")) for c in chunks]
        self.lengths = [sum(c.values()) for c in self.counts]
        self.avg_length = sum(self.lengths) / len(chunks) or 1.0
        self.df = Counter(term for counts in self.counts for term in counts)
        self.norms = [math.sqrt(sum((n * self._idf(t)) ** 2 for t, n in c.items())) for c in self.counts]
        self.embedder = embedder
        self.vectors = self._embed([f"{c.heading} {c.text}" for c in chunks]) if embedder else []

    def _embed(self, texts: list[str]) -> list[list[float]]:
        """Unit vectors from the embedder, checked so that a faulty backend fails loudly."""
        vectors = self.embedder.embed(texts)
        if len(vectors) != len(texts):
            raise ValueError(f"embedder returned {len(vectors)} vectors for {len(texts)} texts")
        return [unit(v) for v in vectors]

    def _dense(self, query: str) -> Callable[[list[str], int], float]:
        """Scorer for one question, so the question is embedded only once."""
        vector = self._embed([query])[0]
        # strict=True rejects a question vector whose size differs from the chunk vectors
        return lambda _, i: sum(a * b for a, b in zip(vector, self.vectors[i], strict=True))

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

        "dense" ranks by embedding similarity and needs an embedder. "hybrid" fuses BM25 and
        TF-IDF, plus the embedding ranking when there is an embedder.

        min_coverage drops chunks that hold too little of the question (see _coverage), so the
        result can be empty. The default of 0 keeps every chunk that shares a term.
        """
        if mode not in ALL_MODES:
            raise ValueError(f"mode must be one of {ALL_MODES}, not {mode!r}")
        if mode == "dense" and not self.embedder:
            raise ValueError("dense mode needs an embedder")
        if not 0 <= min_coverage <= 1:
            raise ValueError(f"min_coverage must be between 0 and 1, not {min_coverage}")
        terms = self.tokenizer(query)
        candidates = [i for i in range(len(self.chunks)) if self._coverage(terms, i) >= min_coverage]
        scorers = {"bm25": self._bm25, "tfidf": self._cosine}
        if self.embedder and mode in ("dense", "hybrid"):
            scorers["dense"] = self._dense(query)
        if mode != "hybrid":
            scorer = scorers[mode]
            return [(self.chunks[i], score) for score, i in self._rank(scorer, terms, candidates)[:top_k]]
        fused: Counter = Counter()
        for scorer in scorers.values():
            for rank, (_, i) in enumerate(self._rank(scorer, terms, candidates), start=1):
                fused[i] += 1 / (self.rrf_k + rank)
        return [(self.chunks[i], score) for i, score in fused.most_common(top_k)]
