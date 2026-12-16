"""Check that each sentence of an answer is supported by the sources it cites.

Two rules, both cheap and explainable:
  1. Every number in the sentence must appear in a cited source ("$75", "22 days").
     Wrong amounts and limits are the most harmful mistake in a policy assistant.
  2. At least half of the sentence's content words must appear in the cited sources.
A sentence with no citation, or citing a source number that doesn't exist, fails.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

from .generate import NOT_FOUND
from .store import Hit
from .text import numbers, sentences, tokens

_CITE = re.compile(r"\[(\d+)\]")
# "Text. [1][2] Next" -> "Text [1][2]. Next": citations written after the full stop belong
# to the sentence before them, not to the one that follows.
_TRAILING_CITES = re.compile(r"([.!?])\s*((?:\[\d+\]\s*)+)")


@dataclass
class SentenceCheck:
    sentence: str
    cited: list[int]
    supported: bool
    reason: str = ""
    coverage: float = 0.0
    missing_numbers: list[str] = field(default_factory=list)


@dataclass
class Verification:
    grounded: bool
    checks: list[SentenceCheck]

    @property
    def supported_ratio(self) -> float:
        return sum(c.supported for c in self.checks) / len(self.checks) if self.checks else 1.0


def verify(answer: str, hits: list[Hit], min_coverage: float = 0.5) -> Verification:
    if answer.strip() == NOT_FOUND:
        return Verification(grounded=True, checks=[])
    attached = _TRAILING_CITES.sub(lambda m: f" {m.group(2).strip()}{m.group(1)} ", answer)
    checks = [_check(s, hits, min_coverage) for s in sentences(attached)]
    return Verification(grounded=all(c.supported for c in checks), checks=checks)


def _check(sentence: str, hits: list[Hit], min_coverage: float) -> SentenceCheck:
    cited = [int(n) for n in _CITE.findall(sentence)]
    claim = _CITE.sub("", sentence)
    if not cited:
        return SentenceCheck(sentence, [], False, "no citation")
    if any(n < 1 or n > len(hits) for n in cited):
        return SentenceCheck(sentence, cited, False, "cites a source that does not exist")

    source = " ".join(hits[n - 1].chunk.indexed_text for n in cited)
    missing = sorted(numbers(claim) - numbers(source))
    words = set(tokens(claim)) - {n for n in numbers(claim)}
    coverage = len(words & set(tokens(source))) / len(words) if words else 1.0

    if missing:
        return SentenceCheck(sentence, cited, False, "numbers not in the cited source", coverage, missing)
    if coverage < min_coverage:
        return SentenceCheck(sentence, cited, False, "too little of the sentence is in the source", coverage)
    return SentenceCheck(sentence, cited, True, "", coverage)
