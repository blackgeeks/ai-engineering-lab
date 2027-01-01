import argparse
from collections.abc import Callable
from pathlib import Path

from .chunker import chunk_markdown
from .embeddings import Embedder, TrigramEmbedder
from .evaluate import ablation, embedding_ablation, evaluate, threshold_ablation, tokenizer_ablation
from .prompt import build_prompt
from .retriever import ALL_MODES, HybridRetriever
from .tokenizer import TOKENIZERS


def load(folder: Path, tokenizer: Callable[[str], list[str]] = TOKENIZERS["basic"],
         embedder: Embedder | None = None) -> HybridRetriever:
    chunks = [c for p in sorted(folder.glob("*.md")) for c in chunk_markdown(p.name, p.read_text())]
    return HybridRetriever(chunks, tokenizer=tokenizer, embedder=embedder)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="python -m rag")
    parser.add_argument("question", nargs="*", help="question to build a grounded prompt for")
    parser.add_argument("--mode", choices=ALL_MODES, default="hybrid", help="retrieval method (default: hybrid)")
    parser.add_argument("--embedder", choices=["trigram"],
                        help="add embedding ranking; trigram is an offline stand-in for a model")
    parser.add_argument("--tokens", choices=TOKENIZERS, default="basic",
                        help="stemming and stopword variant (default: basic)")
    parser.add_argument("--min-coverage", type=float, default=0.0, metavar="0-1",
                        help="drop chunks holding less than this share of the question (default: 0, off)")
    action = parser.add_mutually_exclusive_group()
    action.add_argument("--eval", action="store_true", help="print hit rate and MRR for --mode")
    action.add_argument("--ablation", action="store_true", help="compare retrieval methods, tokenizers, thresholds and embeddings")
    args = parser.parse_args(argv)
    if args.question and (args.eval or args.ablation):
        parser.error("--eval and --ablation do not take a question")

    if not 0 <= args.min_coverage <= 1:
        parser.error("--min-coverage must be between 0 and 1")

    if args.ablation and args.min_coverage:
        parser.error("--ablation compares its own thresholds; drop --min-coverage")

    if args.ablation and (args.embedder or args.mode == "dense"):
        parser.error("--ablation compares embeddings itself; drop --embedder and --mode dense")
    if args.mode == "dense" and not args.embedder:
        parser.error("--mode dense needs --embedder")

    embedder = TrigramEmbedder() if args.embedder else None
    retriever = load(Path(__file__).parent / "docs", TOKENIZERS[args.tokens], embedder)
    if args.ablation:
        print(ablation(retriever))
        print()
        print(tokenizer_ablation(retriever.chunks, mode=args.mode))
        print()
        print(threshold_ablation(retriever, mode=args.mode))
        print()
        print(embedding_ablation(retriever.chunks, TrigramEmbedder()))
    elif args.eval:
        for name, value in evaluate(retriever, mode=args.mode, min_coverage=args.min_coverage).items():
            print(f"{name}: {value:.2f}")
    elif args.question:
        question = " ".join(args.question)
        results = retriever.search(question, mode=args.mode, min_coverage=args.min_coverage)
        print(build_prompt(question, [c for c, _ in results]))
    else:
        parser.print_usage()


if __name__ == "__main__":
    main()
