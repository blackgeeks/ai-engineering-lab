import pytest
from fastapi.testclient import TestClient

from rag.api import create_app
from rag.chunker import Chunk
from rag.embeddings import TrigramEmbedder
from rag.retriever import HybridRetriever


@pytest.fixture(scope="module")
def client():
    return TestClient(create_app())


def test_health_reports_the_indexed_chunks(client):
    assert client.get("/health").json()["chunks"] > 0


def test_search_returns_ranked_results_with_their_source(client):
    results = client.post("/search", json={"question": "How long do refunds take?"}).json()["results"]
    assert (results[0]["source"], results[0]["heading"]) == ("payments.md", "Refund timing")
    assert [r["score"] for r in results] == sorted((r["score"] for r in results), reverse=True)


def test_top_k_limits_the_results(client):
    body = {"question": "How long do refunds take?", "top_k": 1}
    assert len(client.post("/search", json=body).json()["results"]) == 1


def test_prompt_cites_the_returned_sources_in_order(client):
    data = client.post("/prompt", json={"question": "How long do refunds take?"}).json()
    for n, source in enumerate(data["sources"], start=1):
        assert f"[{n}] ({source['source']}, {source['heading']})" in data["prompt"]


def test_no_match_says_so_in_the_prompt(client):
    data = client.post("/prompt", json={"question": "volcano eruption"}).json()
    assert data["sources"] == []
    assert "(no matching context)" in data["prompt"]


@pytest.mark.parametrize("body", [
    {},
    {"question": "   "},
    {"question": "x" * 1001},
    {"question": "refunds", "top_k": 0},
    {"question": "refunds", "top_k": 21},
    {"question": "refunds", "mode": "magic"},
    {"question": "refunds", "min_coverage": 1.5},
    {"question": "refunds", "topk": 5},
    {"question": "refunds", "mode": "dense"},  # the default server has no embedder
])
def test_bad_requests_are_rejected(client, body):
    assert client.post("/search", json=body).status_code == 422
    assert client.post("/prompt", json=body).status_code == 422


def test_dense_mode_works_when_the_server_has_an_embedder():
    retriever = HybridRetriever([Chunk("a.md", "Parcels", "delivery times")], embedder=TrigramEmbedder())
    response = TestClient(create_app(retriever)).post("/search", json={"question": "deliveries", "mode": "dense"})
    assert response.json()["results"][0]["source"] == "a.md"


@pytest.mark.parametrize("raw", [
    '{"question": "refunds", "min_coverage": NaN}',
    '{"question": "refunds", "top_k": Infinity}',
    r'{"question": "\ud800"}',
    "not json",
])
def test_unserialisable_input_is_a_422_not_a_crash(client, raw):
    response = client.post("/search", content=raw, headers={"content-type": "application/json"})
    assert response.status_code == 422
    assert response.json()["detail"][0]["msg"]
