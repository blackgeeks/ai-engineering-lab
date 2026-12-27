"""Build a grounded prompt. Any LLM client can take the returned string."""
from .chunker import Chunk


def build_prompt(question: str, chunks: list[Chunk]) -> str:
    context = "\n\n".join(
        f"[{n}] ({c.source}, {c.heading})\n{c.text}" for n, c in enumerate(chunks, start=1)
    ) or "(no matching context)"
    return (
        "Answer using only the context below and cite sources like [1]. "
        "If the context does not contain the answer, say you don't know.\n\n"
        f"Context:\n{context}\n\nQuestion: {question}"
    )
