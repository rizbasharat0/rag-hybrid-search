"""BM25 as sparse vectors, so keyword search runs inside Qdrant next to the dense search.

The client computes the BM25 term-frequency part for each chunk; Qdrant applies
IDF itself (the collection's sparse vector uses `Modifier.IDF`) using the
document frequencies it already has. Queries are just the bag of query terms.
"""

from __future__ import annotations

import zlib
from collections import Counter

from qdrant_client import models

from .text import tokens


def term_index(term: str) -> int:
    return zlib.crc32(term.encode())


class BM25Encoder:
    def __init__(self, k1: float = 1.2, b: float = 0.75, avg_doc_words: float = 80.0):
        self.k1, self.b, self.avg = k1, b, avg_doc_words

    def encode_document(self, text: str) -> models.SparseVector:
        terms = tokens(text)
        length_norm = 1 - self.b + self.b * len(terms) / self.avg
        weights: dict[int, float] = {}
        for term, tf in Counter(terms).items():
            weights[term_index(term)] = tf * (self.k1 + 1) / (tf + self.k1 * length_norm)
        return models.SparseVector(indices=list(weights), values=list(weights.values()))

    def encode_query(self, text: str) -> models.SparseVector:
        idx = sorted({term_index(t) for t in tokens(text)})
        return models.SparseVector(indices=idx, values=[1.0] * len(idx))
