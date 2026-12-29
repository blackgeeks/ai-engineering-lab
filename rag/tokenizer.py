"""Turn text into search terms: lowercase words, minus stopwords, optionally stemmed."""
import re
from collections.abc import Callable

BASIC_STOPWORDS = frozenset(
    "a an and are as at be by do does for from how i in is it my of on or the to was what when which with".split()
)

FULL_STOPWORDS = BASIC_STOPWORDS | frozenset(
    """about after again all already also am any because been before being both but can could did
    doing down during each few further had has have having he her here hers him his if into its
    just may me might more most must no nor not now off once only other our ours out over own
    same shall she should so some such than that their theirs them then there these they this
    those through too under until up very we were where while who whom why will would you your
    yours""".split()
)

VOWELS = "aeiouy"


def stem(word: str) -> str:
    """Strip common English endings so that "refunds", "refunded" and "refund" match.

    A deliberately small suffix stripper, not the Porter algorithm. A stem need not be a real
    word ("charge" and "charging" both become "charg"), and irregular forms are not handled.
    """
    if len(word) <= 3 or not word.isalpha():
        return word

    if word.endswith(("ies", "ied")) and len(word) > 4:
        return word[:-3] + "y"
    if word.endswith(("sses", "xes", "ches", "shes")):
        word = word[:-2]
    elif word.endswith("s") and not word.endswith(("ss", "us", "is")):
        word = word[:-1]

    for suffix in ("ing", "ed"):
        root = word.removesuffix(suffix)
        if root == word or word.endswith("eed"):
            continue
        if len(root) >= 3 and any(c in VOWELS for c in root):
            # "shipp" -> "ship", while "add", "call" and "pass" keep their double letter
            if len(root) > 3 and root[-1] == root[-2] and root[-1] not in VOWELS + "lsz":
                root = root[:-1]
            word = root
        break

    return word[:-1] if len(word) > 3 and word.endswith("e") else word


def make_tokenizer(stemming: bool = False, full_stopwords: bool = False) -> Callable[[str], list[str]]:
    """Build a tokenizer: lowercase words, drop stopwords, then optionally stem what is left."""
    stopwords = FULL_STOPWORDS if full_stopwords else BASIC_STOPWORDS

    def tokenize(text: str) -> list[str]:
        words = (w for w in re.findall(r"[a-z0-9]+", text.lower()) if w not in stopwords)
        return [stem(w) for w in words] if stemming else list(words)

    return tokenize


# The variants compared by `python -m rag --ablation`.
TOKENIZERS = {
    "basic": make_tokenizer(),
    "stopwords": make_tokenizer(full_stopwords=True),
    "stemming": make_tokenizer(stemming=True),
    "both": make_tokenizer(stemming=True, full_stopwords=True),
}
