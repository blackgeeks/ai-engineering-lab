from pathlib import Path

import pytest

from rag.__main__ import load, main
from rag.chunker import Chunk, chunk_markdown
from rag.evaluate import ablation, evaluate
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


def test_bm25_and_tfidf_can_disagree():
    # BM25 rewards repeating the term; cosine rewards a chunk made of nothing but the query.
    retriever = HybridRetriever([
        Chunk("a.md", "", "refund"),
        Chunk("b.md", "", "refund refund refund refund refund voucher"),
        Chunk("c.md", "", "shipping"),
    ])
    assert [c.source for c, _ in retriever.search("refund", mode="bm25")] == ["b.md", "a.md"]
    assert [c.source for c, _ in retriever.search("refund", mode="tfidf")] == ["a.md", "b.md"]


def test_single_modes_respect_top_k_and_skip_non_matches():
    retriever = HybridRetriever([Chunk("a.md", str(i), "payment") for i in range(5)])
    for mode in ("bm25", "tfidf"):
        assert len(retriever.search("payment", top_k=2, mode=mode)) == 2
        assert retriever.search("volcano", mode=mode) == []


def test_unknown_mode_is_rejected():
    with pytest.raises(ValueError):
        load(DOCS).search("refunds", mode="bm52")


def test_ablation_reports_each_mode_from_its_own_results():
    # Stopword headings label the chunks without adding any searchable terms.
    retriever = HybridRetriever([
        Chunk("a.md", "a", "refund"),
        Chunk("b.md", "the", "refund refund refund refund refund voucher"),
        Chunk("c.md", "of", "shipping"),
    ])
    table = ablation(retriever, cases=[("refund", "a")]).splitlines()
    assert table[0] == "| mode | hit_rate@1 | hit_rate@3 | mrr@3 |"
    assert "| bm25 | 0.00 | 1.00 | 0.50 |" in table
    assert "| tfidf | 1.00 | 1.00 | 1.00 |" in table


def test_cli_mode_and_ablation(capsys):
    main(["--mode", "bm25", "How long do refunds take?"])
    assert "[1] (payments.md, Refund timing)" in capsys.readouterr().out
    main(["--ablation"])
    assert "| hybrid |" in capsys.readouterr().out
    with pytest.raises(SystemExit):
        main(["--ablation", "stray question"])
