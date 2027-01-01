"""HTTP API for search and prompt building. Run: uvicorn rag.api:create_app --factory"""
from pathlib import Path
from typing import Literal

from fastapi import FastAPI, HTTPException, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from pydantic import BaseModel, ConfigDict, Field

from .__main__ import load
from .chunker import Chunk
from .prompt import build_prompt
from .retriever import ALL_MODES, HybridRetriever


class SearchRequest(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)  # a misspelt field is an error

    question: str = Field(min_length=1, max_length=1000)
    top_k: int = Field(default=3, ge=1, le=20)
    mode: Literal[ALL_MODES] = "hybrid"
    min_coverage: float = Field(default=0.0, ge=0, le=1)


class Result(BaseModel):
    source: str
    heading: str
    text: str
    score: float


class SearchResponse(BaseModel):
    results: list[Result]


class PromptResponse(BaseModel):
    prompt: str
    sources: list[Result]  # in citation order: sources[0] is [1]


def create_app(retriever: HybridRetriever | None = None) -> FastAPI:
    """Build the app around a retriever; by default one over the sample documents."""
    retriever = retriever or load(Path(__file__).parent / "docs")
    app = FastAPI(title="RAG search")

    @app.exception_handler(RequestValidationError)
    def invalid_request(_: Request, error: RequestValidationError) -> JSONResponse:
        # FastAPI's default handler echoes the bad input back, and crashes with a 500 when that
        # input is NaN, Infinity or half a surrogate pair. Report where and why only.
        return JSONResponse({"detail": [{"loc": e["loc"], "msg": e["msg"]} for e in error.errors()]}, 422)

    def search_chunks(request: SearchRequest) -> list[tuple[Chunk, float]]:
        if request.mode == "dense" and not retriever.embedder:
            raise HTTPException(422, "dense mode needs an embedder, and this server has none")
        return retriever.search(request.question, top_k=request.top_k, mode=request.mode,
                                min_coverage=request.min_coverage)

    def to_results(found: list[tuple[Chunk, float]]) -> list[Result]:
        return [Result(source=c.source, heading=c.heading, text=c.text, score=score) for c, score in found]

    @app.get("/health")
    def health() -> dict[str, int]:
        return {"chunks": len(retriever.chunks)}

    @app.post("/search")
    def search(request: SearchRequest) -> SearchResponse:
        return SearchResponse(results=to_results(search_chunks(request)))

    @app.post("/prompt")
    def prompt(request: SearchRequest) -> PromptResponse:
        found = search_chunks(request)
        return PromptResponse(prompt=build_prompt(request.question, [c for c, _ in found]),
                              sources=to_results(found))

    return app
