"""Measure retrieval quality: hit rate at k and mean reciprocal rank."""
from .retriever import MODES, HybridRetriever

# (question, heading of the section that answers it)
CASES = [
    ("How long do refunds take?", "Refund timing"),
    ("What happens when a payment fails?", "Failed payments"),
    ("Which report do I use to match bank records?", "Reconciliation"),
    ("How do I stop a duplicate charge?", "Idempotency keys"),
    ("Who can see card numbers?", "Card data"),
]


def evaluate(retriever: HybridRetriever, cases=CASES, k: int = 3, mode: str = "hybrid") -> dict[str, float]:
    ranks = []
    for question, expected in cases:
        headings = [chunk.heading for chunk, _ in retriever.search(question, k, mode)]
        ranks.append(headings.index(expected) + 1 if expected in headings else None)
    return {
        f"hit_rate@{k}": sum(r is not None for r in ranks) / len(ranks),
        "mrr": sum(1 / r for r in ranks if r) / len(ranks),
    }


def ablation(retriever: HybridRetriever, cases=CASES, ks: tuple[int, ...] = (1, 3)) -> str:
    """Markdown table comparing every retrieval mode on the same questions."""
    rows = []
    for mode in MODES:
        metrics: dict[str, float] = {}
        for k in ks:
            result = evaluate(retriever, cases, k, mode)
            metrics[f"hit_rate@{k}"] = result[f"hit_rate@{k}"]
        metrics[f"mrr@{max(ks)}"] = evaluate(retriever, cases, max(ks), mode)["mrr"]
        if not rows:
            rows = [f"| mode | {' | '.join(metrics)} |", "|---" * (len(metrics) + 1) + "|"]
        rows.append(f"| {mode} | {' | '.join(f'{v:.2f}' for v in metrics.values())} |")
    return "\n".join(rows)
