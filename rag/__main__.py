import sys
from pathlib import Path

from .chunker import chunk_markdown
from .evaluate import evaluate
from .prompt import build_prompt
from .retriever import HybridRetriever


def load(folder: Path) -> HybridRetriever:
    return HybridRetriever([c for p in sorted(folder.glob("*.md")) for c in chunk_markdown(p.name, p.read_text())])


def main() -> None:
    retriever = load(Path(__file__).parent / "docs")
    if sys.argv[1:] == ["--eval"]:
        for name, value in evaluate(retriever).items():
            print(f"{name}: {value:.2f}")
    elif len(sys.argv) > 1:
        question = " ".join(sys.argv[1:])
        print(build_prompt(question, [c for c, _ in retriever.search(question)]))
    else:
        print('usage: python -m rag "your question"  |  python -m rag --eval')


if __name__ == "__main__":
    main()
