"""Split markdown into overlapping chunks that remember where they came from."""
from dataclasses import dataclass


@dataclass(frozen=True)
class Chunk:
    source: str
    heading: str
    text: str


def chunk_markdown(source: str, text: str, max_words: int = 80, overlap: int = 15) -> list[Chunk]:
    if not 0 <= overlap < max_words:
        raise ValueError("overlap must be at least 0 and smaller than max_words")

    chunks: list[Chunk] = []
    heading, words = "", []

    def flush() -> None:
        step = max_words - overlap
        for start in range(0, len(words), step):
            chunks.append(Chunk(source, heading, " ".join(words[start:start + max_words])))
            if start + max_words >= len(words):
                break

    for line in text.splitlines():
        if line.startswith("#"):
            flush()
            heading, words = line.lstrip("#").strip(), []
        else:
            words.extend(line.split())
    flush()
    return chunks
