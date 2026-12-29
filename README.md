# AI Engineering Lab

Small, tested Python projects in retrieval (RAG), AI agents and MCP. The core algorithms are written from scratch so the behaviour is easy to read and test.

## Projects

| Folder | What it does |
|---|---|
| `rag/` | Splits markdown into chunks, ranks them with BM25, TF-IDF or both merged by reciprocal rank fusion (the default), and builds a prompt with citations |

## Retrieval ablation

Output of `python -m rag --ablation` on the sample corpus (4 documents, 23 answerable questions and 6 with no answer):

| mode | hit_rate@1 | hit_rate@3 | mrr@3 | no_answer_rejected |
|---|---|---|---|---|
| bm25 | 0.70 | 0.78 | 0.74 | 0.33 |
| tfidf | 0.65 | 0.78 | 0.72 | 0.33 |
| hybrid | 0.70 | 0.78 | 0.74 | 0.33 |

`no_answer_rejected` is the share of unanswerable questions for which retrieval returns nothing.

What this shows:

- Hybrid is no better than BM25 here. Both rankers match on the same words, so fusing them adds little.
- Keyword matching misses paraphrases: "My mug arrived cracked" does not find the section about broken items.
- Most unanswerable questions still retrieve something, because any shared word counts as a match.

## Tokenizer ablation

Second table from the same command: hybrid retrieval with each tokenizer variant. `stemming` strips common English endings with a small suffix stripper, and `stopwords` uses a longer list of ignored words.

| tokens | hit_rate@1 | hit_rate@3 | mrr@3 | no_answer_rejected |
|---|---|---|---|---|
| basic (default) | 0.70 | 0.78 | 0.74 | 0.33 |
| stopwords | 0.70 | 0.74 | 0.72 | 0.50 |
| stemming | 0.65 | 0.83 | 0.74 | 0.00 |
| both | 0.65 | 0.78 | 0.71 | 0.00 |

What this shows:

- Stemming finds more answers in the top 3: "arrived" now matches "arrives", so the mug question reaches the damaged goods section.
- It also joins words that mean different things here ("store" now matches "stored" card data), so no unanswerable question is rejected any more.
- The longer stopword list rejects more unanswerable questions but loses an answer that had matched on a filler word.
- Neither is a clear win, so the default is unchanged. With 29 questions, one question moves a score by several points.

See [ROADMAP.md](ROADMAP.md) for what comes next.

## Run

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

python -m rag "How long do refunds take?"   # prints the grounded prompt
python -m rag --mode bm25 "..."             # or tfidf, hybrid
python -m rag --eval                        # hit rate and MRR (also takes --mode)
python -m rag --tokens stemming "..."       # or basic (default), stopwords, both
python -m rag --ablation                    # compare methods and tokenizers
pytest -q
```

The tests need no API key and no network. The documents in `rag/docs` are made-up examples.

Built with help from Claude Code.
