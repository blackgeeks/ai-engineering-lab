"""Measure retrieval quality: hit rate at k and mean reciprocal rank."""
from .chunker import Chunk
from .embeddings import Embedder
from .retriever import MODES, HybridRetriever
from .tokenizer import TOKENIZERS

# (question, heading of the section that answers it, or None if the corpus has no answer)
CASES: list[tuple[str, str | None]] = [
    ("How long do refunds take?", "Refund timing"),
    ("What happens when a payment fails?", "Failed payments"),
    ("Which report do I use to match bank records?", "Reconciliation"),
    ("How do I stop a duplicate charge?", "Idempotency keys"),
    ("Who can see card numbers?", "Card data"),
    ("If I buy something in the morning, when does it ship?", "Dispatch times"),
    ("Is there a faster shipping choice?", "Delivery options"),
    ("Where is my package right now?", "Tracking a parcel"),
    ("I typed the wrong street, can I fix it?", "Changing the address"),
    ("How many days do I have to send something back?", "Returning items"),
    ("My mug arrived cracked, what should I do?", "Damaged goods"),
    ("Will I pay customs fees on an overseas order?", "International orders"),
    ("I forgot my password", "Password reset"),
    ("How do I add an authenticator app?", "Two-step verification"),
    ("Why is my account locked?", "Locked accounts"),
    ("Can I use a different email address?", "Changing your email"),
    ("How do I delete my profile for good?", "Closing an account"),
    ("Can I download my order history?", "Data export"),
    ("When is live chat open?", "Contact hours"),
    ("Which problems wake up an engineer?", "Priority levels"),
    ("Nobody has answered my ticket", "Escalation"),
    ("Do gift cards run out?", "Gift cards"),
    ("Can I combine two promo codes?", "Discount codes"),
    ("Do you have a physical store in Berlin?", None),
    ("Can I pay with cryptocurrency?", None),
    ("What is the warranty period for laptops?", None),
    ("Is there a student discount?", None),
    ("How do I apply for a job here?", None),
    ("Which programming languages does your API support?", None),
]


# Kept apart from CASES: written before the first threshold sweep, as a check on unseen questions.
HELD_OUT_CASES: list[tuple[str, str | None]] = [
    ("When will my money be returned after a refund is approved?", "Refund timing"),
    ("How fast is express delivery?", "Delivery options"),
    ("How long is the password reset email valid?", "Password reset"),
    ("Do discount codes work on sale items?", "Discount codes"),
    ("How can I get a copy of my data?", "Data export"),
    ("Can I change the delivery address after ordering?", "Changing the address"),
    ("Do you sell gift wrapping?", None),
    ("Can I pay in monthly instalments?", None),
    ("Is there a mobile app for Android?", None),
    ("What is your phone number?", None),
    ("Do you offer a discount for charities?", None),
    ("Can I rent equipment instead of buying it?", None),
]

THRESHOLDS = (0.0, 0.15, 0.2, 0.25, 0.3)


def evaluate(retriever: HybridRetriever, cases=CASES, k: int = 3, mode: str = "hybrid",
             min_coverage: float = 0.0) -> dict[str, float]:
    """Hit rate and MRR over answerable cases, plus the share of unanswerable ones that return nothing."""
    ranks, rejected = [], []
    for question, expected in cases:
        headings = [chunk.heading for chunk, _ in retriever.search(question, k, mode, min_coverage)]
        if expected is None:
            rejected.append(not headings)
        else:
            ranks.append(headings.index(expected) + 1 if expected in headings else None)
    if not ranks:
        raise ValueError("at least one answerable case is required")
    metrics = {
        f"hit_rate@{k}": sum(r is not None for r in ranks) / len(ranks),
        "mrr": sum(1 / r for r in ranks if r) / len(ranks),
    }
    if rejected:
        metrics["no_answer_rejected"] = sum(rejected) / len(rejected)
    return metrics


def _table(label: str, runs: list[tuple[str, HybridRetriever, str]], cases, ks: tuple[int, ...]) -> str:
    """Markdown table with one row per (name, retriever, mode) run."""
    rows: list[str] = []
    for name, retriever, mode in runs:
        metrics: dict[str, float] = {}
        for k in ks:
            result = evaluate(retriever, cases, k, mode)
            metrics[f"hit_rate@{k}"] = result[f"hit_rate@{k}"]
        deepest = evaluate(retriever, cases, max(ks), mode)
        metrics[f"mrr@{max(ks)}"] = deepest["mrr"]
        if "no_answer_rejected" in deepest:
            metrics["no_answer_rejected"] = deepest["no_answer_rejected"]
        if not rows:
            rows = [f"| {label} | {' | '.join(metrics)} |", "|---" * (len(metrics) + 1) + "|"]
        rows.append(f"| {name} | {' | '.join(f'{v:.2f}' for v in metrics.values())} |")
    return "\n".join(rows)


def ablation(retriever: HybridRetriever, cases=CASES, ks: tuple[int, ...] = (1, 3)) -> str:
    """Compare every retrieval mode on the same questions."""
    return _table("mode", [(mode, retriever, mode) for mode in MODES], cases, ks)


def tokenizer_ablation(chunks: list[Chunk], cases=CASES, ks: tuple[int, ...] = (1, 3), mode: str = "hybrid") -> str:
    """Compare every tokenizer variant, using one retrieval mode."""
    runs = [(name, HybridRetriever(chunks, tokenizer=t), mode) for name, t in TOKENIZERS.items()]
    return _table("tokens", runs, cases, ks)


def embedding_ablation(chunks: list[Chunk], embedder: Embedder, cases=CASES, ks: tuple[int, ...] = (1, 3)) -> str:
    """Compare keyword hybrid, embeddings alone, and the two fused."""
    keyword = HybridRetriever(chunks)
    embedded = HybridRetriever(chunks, embedder=embedder)
    runs = [("keyword hybrid", keyword, "hybrid"), ("dense only", embedded, "dense"),
            ("hybrid + dense", embedded, "hybrid")]
    return _table("rankers", runs, cases, ks)


def threshold_ablation(retriever: HybridRetriever, cases=CASES, held_out=HELD_OUT_CASES,
                       thresholds: tuple[float, ...] = THRESHOLDS, mode: str = "hybrid") -> str:
    """Compare coverage thresholds on the tuning questions and on the held-out ones."""
    rows = ["| min_coverage | hit_rate@3 | no_answer_rejected | held_out_hit_rate@3 | held_out_rejected |",
            "|---|---|---|---|---|"]
    for threshold in thresholds:
        values: list[float] = []
        for group in (cases, held_out):
            result = evaluate(retriever, group, 3, mode, threshold)
            values += [result["hit_rate@3"], result["no_answer_rejected"]]
        rows.append(f"| {threshold:.2f} | {' | '.join(f'{v:.2f}' for v in values)} |")
    return "\n".join(rows)
