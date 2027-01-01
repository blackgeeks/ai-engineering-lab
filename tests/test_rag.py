from pathlib import Path

import pytest

from rag.__main__ import load, main
from rag.chunker import Chunk, chunk_markdown
from rag.evaluate import CASES, HELD_OUT_CASES, ablation, evaluate, threshold_ablation
from rag.prompt import build_prompt
from rag.retriever import HybridRetriever
from rag.tokenizer import TOKENIZERS, make_tokenizer, stem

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
    retriever = load(DOCS)
    assert evaluate(retriever, cases=CASES[:5])["hit_rate@3"] == 1.0  # direct questions
    assert evaluate(retriever)["hit_rate@3"] >= 0.75  # floor for the full set, paraphrases included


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


def test_corpus_and_cases_are_large_enough_and_consistent():
    chunks = load(DOCS).chunks
    headings = [c.heading for c in chunks]
    assert len({c.source for c in chunks}) >= 3
    assert len(set(headings)) == len(headings)  # cases identify sections by heading
    assert len(CASES) >= 20
    assert any(expected is None for _, expected in CASES)
    assert {expected for _, expected in CASES if expected} <= set(headings)


def test_unanswerable_cases_are_scored_separately():
    retriever = HybridRetriever([Chunk("a.md", "a", "refund")])
    cases = [("refund", "a"), ("volcano", None), ("refund please", None)]
    assert evaluate(retriever, cases) == {"hit_rate@3": 1.0, "mrr": 1.0, "no_answer_rejected": 0.5}


def test_cases_without_any_answerable_question_are_rejected():
    with pytest.raises(ValueError):
        evaluate(load(DOCS), cases=[("volcano", None)])


@pytest.mark.parametrize("words", [
    ("refund", "refunds", "refunded", "refunding"),
    ("charge", "charges", "charged", "charging"),
    ("ship", "ships", "shipped", "shipping"),
    ("policy", "policies"),
    ("address", "addresses"),
    ("add", "added", "adding"),
])
def test_stemmer_joins_word_forms(words):
    assert len({stem(w) for w in words}) == 1


def test_stemmer_leaves_short_and_non_plural_words_alone():
    for word in ("is", "bus", "status", "address", "need", "speed", "string", "2024"):
        assert stem(word) == word


def test_stemming_finds_a_different_word_form():
    chunks = [Chunk("a.md", "", "Damaged items: we replace a cracked product"), Chunk("b.md", "", "delivery")]
    assert HybridRetriever(chunks).search("cracks") == []
    stemmed = HybridRetriever(chunks, tokenizer=make_tokenizer(stemming=True))
    assert stemmed.search("cracks")[0][0].source == "a.md"


def test_full_stopword_list_ignores_filler_words():
    chunks = [Chunk("a.md", "", "you can have this")]
    assert HybridRetriever(chunks).search("can you have this")
    assert HybridRetriever(chunks, tokenizer=make_tokenizer(full_stopwords=True)).search("can you have this") == []


def test_cli_tokens_option_and_tokenizer_table(capsys):
    main(["--tokens", "stemming", "--ablation"])
    out = capsys.readouterr().out
    assert "| tokens |" in out
    assert all(f"| {name} |" in out for name in TOKENIZERS)


@pytest.mark.parametrize("mode", ["bm25", "tfidf", "hybrid"])
def test_min_coverage_drops_chunks_that_match_only_a_minor_part(mode):
    retriever = HybridRetriever([Chunk("a.md", "", "laptop stand"), Chunk("b.md", "", "warranty period rules")])
    query = "warranty period for laptop"
    assert [c.source for c, _ in retriever.search(query, mode=mode)] == ["b.md", "a.md"]
    assert [c.source for c, _ in retriever.search(query, mode=mode, min_coverage=0.5)] == ["b.md"]
    assert retriever.search(query, mode=mode, min_coverage=0.9) == []


def test_unknown_words_lower_coverage():
    retriever = HybridRetriever([Chunk("a.md", "", "pay by card"), Chunk("b.md", "", "delivery")])
    assert retriever.search("pay", min_coverage=1.0)
    assert retriever.search("pay cryptocurrency", min_coverage=0.5) == []


def test_repeating_a_word_does_not_change_coverage():
    retriever = HybridRetriever([Chunk("a.md", "", "refund"), Chunk("b.md", "", "voucher")])
    assert retriever.search("refund refund refund voucher", min_coverage=0.5)[1:]


@pytest.mark.parametrize("value", [-0.1, 1.5])
def test_out_of_range_coverage_is_rejected(value):
    with pytest.raises(ValueError):
        load(DOCS).search("refunds", min_coverage=value)


def test_threshold_improves_rejection_on_held_out_questions():
    retriever = load(DOCS)
    off = evaluate(retriever, HELD_OUT_CASES)
    on = evaluate(retriever, HELD_OUT_CASES, min_coverage=0.2)
    assert on["no_answer_rejected"] > off["no_answer_rejected"]
    assert on["hit_rate@3"] == off["hit_rate@3"]


def test_held_out_questions_are_separate_and_name_real_sections():
    assert not {q for q, _ in HELD_OUT_CASES} & {q for q, _ in CASES}
    assert {e for _, e in HELD_OUT_CASES if e} <= {c.heading for c in load(DOCS).chunks}


def test_threshold_table_reports_both_question_sets():
    retriever = HybridRetriever([Chunk("a.md", "a", "warranty rules"), Chunk("b.md", "b", "laptop")])
    cases = [("warranty", "a"), ("laptop warranty period length", None)]
    table = threshold_ablation(retriever, cases, [("laptop", "b"), ("volcano", None)], thresholds=(0.0, 0.9))
    assert table.splitlines()[2:] == ["| 0.00 | 1.00 | 0.00 | 1.00 | 1.00 |", "| 0.90 | 1.00 | 1.00 | 1.00 | 1.00 |"]


def test_cli_min_coverage(capsys):
    main(["--min-coverage", "0.9", "Do you have a physical store in Berlin?"])
    assert "(no matching context)" in capsys.readouterr().out
    for argv in (["--min-coverage", "2", "x"], ["--ablation", "--min-coverage", "0.2"]):
        with pytest.raises(SystemExit):
            main(argv)
