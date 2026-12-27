# AI Engineering Lab

Small, tested Python projects in retrieval (RAG), AI agents and MCP. The core algorithms are written from scratch so the behaviour is easy to read and test.

## Projects

| Folder | What it does |
|---|---|
| `rag/` | Splits markdown into chunks, ranks them with BM25, TF-IDF or both merged by reciprocal rank fusion (the default), and builds a prompt with citations |

## Retrieval ablation

Output of `python -m rag --ablation` on the sample corpus:

| mode | hit_rate@1 | hit_rate@3 | mrr@3 |
|---|---|---|---|
| bm25 | 1.00 | 1.00 | 1.00 |
| tfidf | 1.00 | 1.00 | 1.00 |
| hybrid | 1.00 | 1.00 | 1.00 |

All three tie because the corpus is tiny (one document, five questions), so this does not show that hybrid is better. A larger corpus with harder questions is on the roadmap.

See [ROADMAP.md](ROADMAP.md) for what comes next.

## Run

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

python -m rag "How long do refunds take?"   # prints the grounded prompt
python -m rag --mode bm25 "..."             # or tfidf, hybrid
python -m rag --eval                        # hit rate and MRR (also takes --mode)
python -m rag --ablation                    # compare the three methods
pytest -q
```

The tests need no API key and no network. The documents in `rag/docs` are made-up examples.

Built with help from Claude Code.
