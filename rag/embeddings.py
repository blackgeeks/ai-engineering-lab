"""Embedding backends: anything that turns texts into equal-length vectors.

To use a real model, write a class with an `embed` method that calls it and pass an instance to
HybridRetriever. The backend here needs no network and stands in for a model in tests and demos.
"""
import math
import zlib
from typing import Protocol

from .tokenizer import TOKENIZERS


class Embedder(Protocol):
    def embed(self, texts: list[str]) -> list[list[float]]:
        """Return one vector per text, in the same order."""
        ...


class TrigramEmbedder:
    """Offline fake: hashes each word's character trigrams into a fixed-size count vector.

    It matches spelling, not meaning. "arrived" lands near "arrives", but "cracked" is no closer
    to "damaged" than to any other word.
    """

    def __init__(self, dimensions: int = 1024):
        if dimensions < 1:
            raise ValueError("dimensions must be at least 1")
        self.dimensions = dimensions

    def embed(self, texts: list[str]) -> list[list[float]]:
        return [self._vector(text) for text in texts]

    def _vector(self, text: str) -> list[float]:
        vector = [0.0] * self.dimensions
        for word in TOKENIZERS["basic"](text):
            marked = f"<{word}>"
            for start in range(len(marked) - 2):
                # crc32 rather than hash(), which changes between Python processes
                vector[zlib.crc32(marked[start:start + 3].encode()) % self.dimensions] += 1.0
        return vector


def unit(vector: list[float]) -> list[float]:
    """Scale to length 1 so that a dot product is the cosine. A zero vector stays zero."""
    length = math.sqrt(sum(x * x for x in vector))
    return [x / length for x in vector] if length else list(vector)
