# AI Engineering Lab

Small, tested Python projects in retrieval (RAG), AI agents and MCP. The core algorithms are written from scratch so the behaviour is easy to read and test.

## Projects

| Folder | What it does |
|---|---|
| `rag/` | Splits markdown into chunks, ranks them with BM25, TF-IDF or both merged by reciprocal rank fusion (the default), optionally adds embedding ranking from a pluggable backend, builds a prompt with citations, and serves both over HTTP |
| `agent/` | A tool registry for agents: builds each tool's JSON schema from Python type hints and checks a model's arguments before the function runs |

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

## Coverage threshold

A chunk can be required to hold a minimum share of the question before it is returned. The share is weighted by IDF, so a word the corpus has never seen (such as "cryptocurrency") counts heavily against a match. Third table from the same command, hybrid retrieval with the basic tokenizer. The held-out columns use 12 extra questions (6 with no answer) that were written before the first threshold sweep.

| min_coverage | hit_rate@3 | no_answer_rejected | held_out_hit_rate@3 | held_out_rejected |
|---|---|---|---|---|
| 0.00 (default) | 0.78 | 0.33 | 1.00 | 0.00 |
| 0.15 | 0.74 | 0.67 | 1.00 | 0.33 |
| 0.20 | 0.74 | 0.67 | 1.00 | 0.67 |
| 0.25 | 0.57 | 0.67 | 1.00 | 1.00 |
| 0.30 | 0.52 | 1.00 | 0.83 | 1.00 |

What this shows:

- `--min-coverage 0.2` rejects twice as many unanswerable questions in the main set and costs one answerable question. 0.15 ties with it there; 0.2 does better on the held-out questions.
- Going higher loses answers quickly. 0.25 looks perfect on the held-out questions but drops many answers in the main set, so the small held-out set is not enough to choose a value.
- No threshold rejects everything without losing answers, so it is off by default and the prompt still tells the model to say when it does not know.
- Stemming does not become the default: with it, a 0.2 threshold lowers hit_rate@3 from 0.83 to 0.65.

## Embedding backends

An embedding backend is any object with `embed(texts) -> list of vectors`. Pass one to `HybridRetriever(chunks, embedder=...)` to get a `dense` mode and to add its ranking to `hybrid`:

```python
class MyEmbedder:
    def embed(self, texts: list[str]) -> list[list[float]]:
        return my_model.encode(texts)  # your model or API client
```

The repository ships no real model. `TrigramEmbedder` is an offline stand-in that hashes character trigrams, so it matches spelling and not meaning. Fourth table from `python -m rag --ablation`:

| rankers | hit_rate@1 | hit_rate@3 | mrr@3 | no_answer_rejected |
|---|---|---|---|---|
| keyword hybrid (default) | 0.70 | 0.78 | 0.74 | 0.33 |
| dense only (trigram) | 0.70 | 0.83 | 0.76 | 0.00 |
| hybrid + dense | 0.74 | 0.91 | 0.82 | 0.00 |

What this shows:

- Adding the trigram ranking finds more answers in the top 3, even without a model, because it tolerates different word forms. "My mug arrived cracked" now reaches the damaged goods section.
- No unanswerable question is rejected any more: almost any two texts share some trigrams. A similarity cut-off would be needed before using this where "I don't know" matters.
- `--min-coverage` still counts exact words, so it can drop a chunk that only the embedding found.

## HTTP API

```bash
uvicorn rag.api:create_app --factory    # http://127.0.0.1:8000, interactive docs at /docs
curl -s localhost:8000/search -H 'content-type: application/json' \
  -d '{"question": "How long do refunds take?", "top_k": 2}'
```

| endpoint | returns |
|---|---|
| `GET /health` | number of indexed chunks |
| `POST /search` | ranked chunks with source, heading, text and score |
| `POST /prompt` | the grounded prompt and its sources in citation order |

Both `POST` endpoints take `question`, and optionally `top_k` (1 to 20), `mode` and `min_coverage`. Invalid or unknown fields get a 422 that says where and why, without echoing the input. The server has no authentication or rate limiting, so keep it on your own machine. The default server has no embedder; pass a retriever that has one to `create_app` to use `dense` mode.

## Agent tools

Register a typed function with a docstring. The registry turns its signature into the JSON schema a model needs, and checks the arguments the model sends back before anything runs.

```python
from typing import Literal

from agent.registry import ToolError, ToolRegistry

registry = ToolRegistry()


@registry.register
def convert(amount: float, unit: Literal["km", "miles"] = "km") -> float:
    """Convert a distance to the other unit."""
    return amount * 0.621371 if unit == "km" else amount / 0.621371


registry.specs()                          # name, description and input_schema for each tool
registry.call("convert", {"amount": 10})  # 6.21371
try:
    registry.call("convert", {"amount": "10", "unit": "feet"})
except ToolError as error:
    print(error)  # convert: invalid arguments: amount: expected number, got string; unit: must be one of ["km", "miles"]
```

- Supported hints: `str`, `int`, `float`, `bool`, `list`, `dict` with string keys, `Literal` and `X | None`. Anything else is rejected when the tool is registered, not when it is called.
- Checks are strict: `"10"` is not a number and `true` is not an integer. `2.0` is accepted as the integer 2.
- All problems are reported in one message, so a model can fix them in one retry.
- Errors raised inside a tool are not caught yet.

## Run

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

python -m rag "How long do refunds take?"   # prints the grounded prompt
python -m rag --mode bm25 "..."             # or tfidf, hybrid
python -m rag --eval                        # hit rate and MRR (also takes --mode)
python -m rag --tokens stemming "..."       # or basic (default), stopwords, both
python -m rag --min-coverage 0.2 "..."      # return nothing for weak matches
python -m rag --embedder trigram "..."      # add embedding ranking (also --mode dense)
python -m rag --ablation                    # compare methods, tokenizers, thresholds and embeddings
pytest -q
```

The tests need no API key and no network. The documents in `rag/docs` are made-up examples.

Built with help from Claude Code.
