"""Measure retrieval quality: hit rate at k and mean reciprocal rank."""
from .retriever import HybridRetriever

# (question, heading of the section that answers it)
CASES = [
    ("How long do refunds take?", "Refund timing"),
    ("What happens when a payment fails?", "Failed payments"),
    ("Which report do I use to match bank records?", "Reconciliation"),
    ("How do I stop a duplicate charge?", "Idempotency keys"),
    ("Who can see card numbers?", "Card data"),
]


def evaluate(retriever: HybridRetriever, cases=CASES, k: int = 3) -> dict[str, float]:
    ranks = []
    for question, expected in cases:
        headings = [chunk.heading for chunk, _ in retriever.search(question, k)]
        ranks.append(headings.index(expected) + 1 if expected in headings else None)
    return {
        f"hit_rate@{k}": sum(r is not None for r in ranks) / len(ranks),
        "mrr": sum(1 / r for r in ranks if r) / len(ranks),
    }
