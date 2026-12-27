from pathlib import Path

import pytest

from rag.__main__ import load
from rag.chunker import Chunk, chunk_markdown
from rag.evaluate import evaluate
from rag.prompt import build_prompt
from rag.retriever import HybridRetriever

DOCS = Path(__file__).parents[1] / "rag" / "docs"


def test_chunks_keep_headings_and_overlap():
    chunks = chunk_markdown("a.md", "# One\n" + " ".join(map(str, range(10))) + "\n# Two\nend", max_words=6, overlap=2)
    assert [(c.heading, c.text) for c in chunks] == [("One", "0 1 2 3 4 5"), ("One", "4 5 6 7 8 9"), ("Two", "end")]


def test_bad_overlap_is_rejected():
    with pytest.raises(ValueError):
        chunk_markdown("a.md", "text", max_words=5, overlap=5)


def test_unrelated_query_returns_nothing():
    assert load(DOCS).search("volcano eruption") == []


def test_top_k_is_respected():
    retriever = HybridRetriever([Chunk("a.md", str(i), "payment") for i in range(5)])
    assert len(retriever.search("payment", top_k=2)) == 2


def test_prompt_cites_sources():
    chunk = load(DOCS).search("How long do refunds take?")[0][0]
    prompt = build_prompt("How long do refunds take?", [chunk])
    assert "[1] (payments.md, Refund timing)" in prompt


def test_retrieval_quality_does_not_regress():
    assert evaluate(load(DOCS))["hit_rate@3"] >= 0.8
