"""Dense embeddings: FastEmbed (BGE-small, ONNX, CPU) or a dependency-free hashing embedder."""

from __future__ import annotations

import hashlib
import math
from typing import Protocol

from .text import tokens


class Embedder(Protocol):
    dim: int

    def embed_documents(self, texts: list[str]) -> list[list[float]]: ...

    def embed_query(self, text: str) -> list[float]: ...


class FastEmbedEmbedder:
    def __init__(self, model: str):
        from fastembed import TextEmbedding

        self._model = TextEmbedding(model)
        self.dim = len(next(iter(self._model.embed(["dimension probe"]))))

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [v.tolist() for v in self._model.passage_embed(texts)]

    def embed_query(self, text: str) -> list[float]:
        # BGE models expect an instruction prefix on queries; query_embed adds it.
        return next(iter(self._model.query_embed([text]))).tolist()


class HashingEmbedder:
    """Feature hashing of words and word pairs. No model download: used in tests and CI.

    It only captures word overlap, not meaning, so it is a weak baseline. Real runs use BGE.
    """

    def __init__(self, dim: int = 512):
        self.dim = dim

    def _vector(self, text: str) -> list[float]:
        words = tokens(text)
        features = words + [f"{a} {b}" for a, b in zip(words, words[1:], strict=False)]
        v = [0.0] * self.dim
        for f in features:
            h = int.from_bytes(hashlib.blake2b(f.encode(), digest_size=8).digest(), "big")
            v[h % self.dim] += 1.0 if (h >> 63) & 1 else -1.0
        norm = math.sqrt(sum(x * x for x in v)) or 1.0
        return [x / norm for x in v]

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [self._vector(t) for t in texts]

    def embed_query(self, text: str) -> list[float]:
        return self._vector(text)
