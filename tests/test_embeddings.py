from pathlib import Path

import pytest

from rag.__main__ import load, main
from rag.chunker import Chunk
from rag.embeddings import TrigramEmbedder, unit
from rag.evaluate import embedding_ablation
from rag.retriever import HybridRetriever

DOCS = Path(__file__).parents[1] / "rag" / "docs"


class TopicEmbedder:
    """Fake model that knows a few synonyms: one dimension per topic."""

    TOPICS = (("damaged", "cracked", "broken"), ("delivery", "shipping", "parcel"))

    def __init__(self):
        self.calls: list[list[str]] = []

    def embed(self, texts):
        self.calls.append(texts)
        return [[float(sum(w in text.lower() for w in words)) for words in self.TOPICS] for text in texts]


CHUNKS = [Chunk("a.md", "", "damaged goods are replaced"), Chunk("b.md", "", "delivery takes two days")]


def test_dense_mode_finds_a_synonym_that_keywords_miss():
    assert HybridRetriever(CHUNKS).search("cracked mug") == []
    results = HybridRetriever(CHUNKS, embedder=TopicEmbedder()).search("cracked mug", mode="dense")
    assert [(c.source, score) for c, score in results] == [("a.md", pytest.approx(1.0))]


def test_hybrid_fuses_the_embedding_ranking():
    # Keywords match only b.md ("days"); the embedding matches only a.md, so both come back.
    retriever = HybridRetriever(CHUNKS, embedder=TopicEmbedder())
    assert {c.source for c, _ in retriever.search("cracked days")} == {"a.md", "b.md"}


def test_chunks_are_embedded_once_and_keyword_modes_do_not_call_the_embedder():
    embedder = TopicEmbedder()
    retriever = HybridRetriever(CHUNKS, embedder=embedder)
    retriever.search("days", mode="bm25")
    retriever.search("days", mode="tfidf")
    assert len(embedder.calls) == 1
    retriever.search("cracked", mode="dense")
    assert embedder.calls[1:] == [["cracked"]]


def test_min_coverage_still_applies_to_dense_results():
    retriever = HybridRetriever(CHUNKS, embedder=TopicEmbedder())
    assert retriever.search("cracked mug", mode="dense", min_coverage=0.1) == []


def test_dense_mode_without_an_embedder_is_rejected():
    with pytest.raises(ValueError, match="needs an embedder"):
        HybridRetriever(CHUNKS).search("days", mode="dense")


def test_embedder_returning_too_few_vectors_is_rejected():
    class Short:
        def embed(self, texts):
            return [[1.0]]

    with pytest.raises(ValueError, match="1 vectors for 2 texts"):
        HybridRetriever(CHUNKS, embedder=Short())


def test_embedder_changing_vector_size_is_rejected():
    class Shifting:
        def embed(self, texts):
            return [[1.0] * len(texts) for _ in texts]

    with pytest.raises(ValueError):
        HybridRetriever(CHUNKS, embedder=Shifting()).search("days", mode="dense")


def test_unit_scales_to_length_one_and_keeps_zero():
    assert unit([3.0, 4.0]) == [0.6, 0.8]
    assert unit([0.0, 0.0]) == [0.0, 0.0]


def test_trigram_embedder_puts_similar_spellings_closer():
    arrives, arrived, refund = (unit(v) for v in TrigramEmbedder().embed(["arrives", "arrived", "refund"]))
    assert sum(a * b for a, b in zip(arrives, arrived)) > sum(a * b for a, b in zip(arrives, refund))


def test_trigram_embedder_rejects_bad_size():
    with pytest.raises(ValueError):
        TrigramEmbedder(0)


def test_embedding_table_reports_each_ranker_from_its_own_results():
    chunks = [Chunk("a.md", "a", "damaged goods"), Chunk("b.md", "b", "delivery")]
    table = embedding_ablation(chunks, TopicEmbedder(), cases=[("cracked", "a")]).splitlines()
    assert table[2:] == ["| keyword hybrid | 0.00 | 0.00 | 0.00 |", "| dense only | 1.00 | 1.00 | 1.00 |",
                         "| hybrid + dense | 1.00 | 1.00 | 1.00 |"]


def test_cli_embedder(capsys):
    main(["--embedder", "trigram", "--mode", "dense", "How long do refunds take?"])
    assert "(payments.md, Refund timing)" in capsys.readouterr().out
    for argv in (["--mode", "dense", "x"], ["--ablation", "--embedder", "trigram"]):
        with pytest.raises(SystemExit):
            main(argv)
