# Roadmap

One item at a time, each with tests. Finished items move to Done.

## Next
- [ ] rag: a score or term-coverage threshold so unanswerable questions return nothing, measured on the no-answer cases (then re-check whether stemming should be the default)
- [ ] rag: pluggable embedding backend with an offline fake for tests
- [ ] rag: FastAPI endpoint for search and prompt building
- [ ] agent: tool registry with JSON schema validation from Python type hints
- [ ] agent: ReAct loop with a step limit, tested against a scripted fake LLM
- [ ] agent: retries, timeouts and error messages the model can recover from
- [ ] agent: use the rag package as a tool
- [ ] agent: trace log and a small evaluation suite (task success, steps used)
- [ ] mcp: server that exposes the rag search as an MCP tool
- [ ] mcp: read-only SQLite query tool with an SQL allowlist
- [ ] guardrails: prompt-injection checks on retrieved text, with test cases
- [ ] ci: GitHub Actions workflow that runs the tests

## Done
- [x] rag: chunking, hybrid retrieval, grounded prompt, evaluation
- [x] rag: BM25-only and TF-IDF-only modes, plus an ablation table comparing them with hybrid
- [x] rag: larger sample corpus (4 documents) and 29 evaluation questions, 6 of them with no answer
- [x] rag: optional stemming and a fuller stopword list, measured with a tokenizer ablation table
