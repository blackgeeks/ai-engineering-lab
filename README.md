# AI Engineering Lab

Small, tested Python projects in retrieval (RAG), AI agents and MCP. The core algorithms are written from scratch so the behaviour is easy to read and test.

## Projects

| Folder | What it does |
|---|---|
| `rag/` | Splits markdown into chunks, ranks them with BM25 + TF-IDF merged by reciprocal rank fusion, and builds a prompt with citations |

See [ROADMAP.md](ROADMAP.md) for what comes next.

## Run

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

python -m rag "How long do refunds take?"   # prints the grounded prompt
python -m rag --eval                        # hit rate and MRR
pytest -q
```

The tests need no API key and no network. The documents in `rag/docs` are made-up examples.

Built with help from Claude Code.
