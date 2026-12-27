import argparse
from pathlib import Path

from .chunker import chunk_markdown
from .evaluate import ablation, evaluate
from .prompt import build_prompt
from .retriever import MODES, HybridRetriever


def load(folder: Path) -> HybridRetriever:
    return HybridRetriever([c for p in sorted(folder.glob("*.md")) for c in chunk_markdown(p.name, p.read_text())])


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="python -m rag")
    parser.add_argument("question", nargs="*", help="question to build a grounded prompt for")
    parser.add_argument("--mode", choices=MODES, default="hybrid", help="retrieval method (default: hybrid)")
    action = parser.add_mutually_exclusive_group()
    action.add_argument("--eval", action="store_true", help="print hit rate and MRR for --mode")
    action.add_argument("--ablation", action="store_true", help="compare all retrieval methods")
    args = parser.parse_args(argv)
    if args.question and (args.eval or args.ablation):
        parser.error("--eval and --ablation do not take a question")

    retriever = load(Path(__file__).parent / "docs")
    if args.ablation:
        print(ablation(retriever))
    elif args.eval:
        for name, value in evaluate(retriever, mode=args.mode).items():
            print(f"{name}: {value:.2f}")
    elif args.question:
        question = " ".join(args.question)
        print(build_prompt(question, [c for c, _ in retriever.search(question, mode=args.mode)]))
    else:
        parser.print_usage()


if __name__ == "__main__":
    main()
