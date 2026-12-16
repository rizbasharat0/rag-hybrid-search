"""Qdrant collection with a dense and a BM25 sparse vector per chunk, and the three search modes."""

from __future__ import annotations

import warnings
from dataclasses import dataclass
from typing import Literal

from qdrant_client import QdrantClient, models

from .chunking import Chunk

Mode = Literal["dense", "sparse", "hybrid"]


@dataclass
class Hit:
    chunk: Chunk
    score: float


class VectorStore:
    def __init__(self, client: QdrantClient, collection: str, dim: int):
        self.client = client
        self.collection = collection
        self.dim = dim

    def ensure_collection(self) -> None:
        if self.client.collection_exists(self.collection):
            return
        self.client.create_collection(
            self.collection,
            vectors_config={"dense": models.VectorParams(size=self.dim, distance=models.Distance.COSINE)},
            sparse_vectors_config={"bm25": models.SparseVectorParams(modifier=models.Modifier.IDF)},
        )
        with warnings.catch_warnings():
            # Embedded (local) Qdrant ignores payload indexes and warns; a Qdrant server uses them.
            warnings.simplefilter("ignore", UserWarning)
            for field in ("doc_id", "department"):
                self.client.create_payload_index(self.collection, field, models.PayloadSchemaType.KEYWORD)

    def upsert(
        self, chunks: list[Chunk], dense: list[list[float]], sparse: list[models.SparseVector], doc_hash: str
    ) -> None:
        points = [
            models.PointStruct(
                id=c.id,
                vector={"dense": d, "bm25": s},
                payload={**c.__dict__, "content_hash": doc_hash},
            )
            for c, d, s in zip(chunks, dense, sparse, strict=True)
        ]
        self.client.upsert(self.collection, points=points, wait=True)

    def delete_document(self, doc_id: str) -> None:
        self.client.delete(
            self.collection,
            points_selector=models.FilterSelector(filter=_eq("doc_id", doc_id)),
            wait=True,
        )

    def documents(self) -> dict[str, dict]:
        """doc_id -> {title, department, content_hash, chunks}."""
        docs: dict[str, dict] = {}
        offset = None
        while True:
            points, offset = self.client.scroll(self.collection, limit=256, offset=offset, with_payload=True)
            for p in points:
                d = docs.setdefault(
                    p.payload["doc_id"],
                    {
                        "title": p.payload["title"],
                        "department": p.payload["department"],
                        "content_hash": p.payload["content_hash"],
                        "chunks": 0,
                    },
                )
                d["chunks"] += 1
            if offset is None:
                return docs

    def search(
        self,
        mode: Mode,
        dense: list[float],
        sparse: models.SparseVector,
        limit: int,
        candidates: int,
        department: str | None = None,
    ) -> list[Hit]:
        flt = _eq("department", department) if department else None
        if mode == "dense":
            res = self.client.query_points(
                self.collection, query=dense, using="dense", limit=limit, query_filter=flt, with_payload=True
            )
        elif mode == "sparse":
            res = self.client.query_points(
                self.collection, query=sparse, using="bm25", limit=limit, query_filter=flt, with_payload=True
            )
        else:
            # Hybrid: both retrievers run inside Qdrant, then Reciprocal Rank Fusion merges them.
            res = self.client.query_points(
                self.collection,
                prefetch=[
                    models.Prefetch(query=dense, using="dense", limit=candidates, filter=flt),
                    models.Prefetch(query=sparse, using="bm25", limit=candidates, filter=flt),
                ],
                query=models.FusionQuery(fusion=models.Fusion.RRF),
                limit=limit,
                with_payload=True,
            )
        return [Hit(_chunk(p.payload), p.score) for p in res.points]


def _eq(key: str, value: str) -> models.Filter:
    return models.Filter(must=[models.FieldCondition(key=key, match=models.MatchValue(value=value))])


def _chunk(payload: dict) -> Chunk:
    return Chunk(**{k: payload[k] for k in Chunk.__dataclass_fields__})
