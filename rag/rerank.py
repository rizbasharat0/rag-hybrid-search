"""Second-stage reranking of the fused candidates."""

from __future__ import annotations

from typing import Protocol

from .store import Hit
from .text import tokens


class Reranker(Protocol):
    def rerank(self, query: str, hits: list[Hit]) -> list[Hit]: ...


class CrossEncoderReranker:
    """A cross-encoder reads the query and each chunk together, so it judges relevance
    much better than comparing two separate embeddings. Too slow for the whole corpus,
    which is why it only sees the ~20 fused candidates."""

    def __init__(self, model: str):
        from fastembed.rerank.cross_encoder import TextCrossEncoder

        self._model = TextCrossEncoder(model)

    def rerank(self, query: str, hits: list[Hit]) -> list[Hit]:
        if not hits:
            return hits
        scores = list(self._model.rerank(query, [h.chunk.indexed_text for h in hits]))
        ranked = sorted(zip(scores, hits, strict=True), key=lambda p: p[0], reverse=True)
        return [Hit(h.chunk, float(s)) for s, h in ranked]


class LexicalReranker:
    """Offline fallback: fraction of query terms present in the chunk, tie-broken by fused rank."""

    def rerank(self, query: str, hits: list[Hit]) -> list[Hit]:
        q = set(tokens(query))
        if not q:
            return hits

        def score(item):
            rank, hit = item
            covered = len(q & set(tokens(hit.chunk.indexed_text))) / len(q)
            return (covered, -rank)

        ranked = sorted(enumerate(hits), key=score, reverse=True)
        return [Hit(h.chunk, score((r, h))[0]) for r, h in ranked]


class NoReranker:
    def rerank(self, query: str, hits: list[Hit]) -> list[Hit]:
        return hits
