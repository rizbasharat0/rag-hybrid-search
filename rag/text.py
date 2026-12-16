"""Tokenising shared by BM25, the lexical reranker and citation checks."""

from __future__ import annotations

import re

STOPWORDS = frozenset(
    [
        "a",
        "an",
        "and",
        "are",
        "as",
        "at",
        "be",
        "been",
        "but",
        "by",
        "can",
        "could",
        "did",
        "do",
        "does",
        "for",
        "from",
        "had",
        "has",
        "have",
        "how",
        "i",
        "if",
        "in",
        "into",
        "is",
        "it",
        "its",
        "may",
        "me",
        "might",
        "must",
        "my",
        "no",
        "not",
        "of",
        "on",
        "or",
        "our",
        "should",
        "so",
        "than",
        "that",
        "the",
        "their",
        "them",
        "then",
        "there",
        "these",
        "they",
        "this",
        "to",
        "up",
        "us",
        "was",
        "we",
        "were",
        "what",
        "when",
        "where",
        "which",
        "who",
        "why",
        "will",
        "with",
        "would",
        "you",
        "your",
        "yours",
    ]
)

_TOKEN = re.compile(r"\$?\d+(?:[.,]\d+)*%?|[a-z][a-z'-]*")
_NUMBER = re.compile(r"\d+(?:[.,]\d+)*")


def _stem(word: str) -> str:
    # Deliberately tiny: plural "s" only. Enough to match "receipts" with "receipt".
    if len(word) > 3 and word.endswith("s") and not word.endswith("ss"):
        return word[:-1]
    return word


def tokens(text: str) -> list[str]:
    """Lower-case word and number tokens, stopwords removed, plurals folded."""
    out = []
    for t in _TOKEN.findall(text.lower()):
        t = t.strip("'-")
        if t and t not in STOPWORDS:
            out.append(_stem(t))
    return out


def numbers(text: str) -> set[str]:
    """Every number in the text, normalised ("1,500" -> "1500"). Used to check cited amounts."""
    return {n.replace(",", "") for n in _NUMBER.findall(text)}


def sentences(text: str) -> list[str]:
    parts = re.split(r"(?<=[.!?])\s+(?=[A-Z\"'(\[])", text.strip())
    return [p.strip() for p in parts if p.strip()]


def normalise(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip()
