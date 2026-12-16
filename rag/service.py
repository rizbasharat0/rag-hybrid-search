"""The RAG service: ingest documents, retrieve with hybrid search, answer, verify citations."""

from __future__ import annotations

import time
from dataclasses import dataclass
from pathlib import Path

import httpx
from qdrant_client import QdrantClient

from .chunking import chunk_document, parse_document
from .citations import Verification, verify
from .config import Settings
from .embeddings import Embedder, FastEmbedEmbedder, HashingEmbedder
from .generate import NOT_FOUND, AnthropicGenerator, ExtractiveGenerator, Generator, OpenAIGenerator
from .rerank import CrossEncoderReranker, LexicalReranker, NoReranker, Reranker
from .sparse import BM25Encoder
from .store import Hit, Mode, VectorStore


@dataclass
class IngestResult:
    added: list[str]
    updated: list[str]
    unchanged: list[str]
    removed: list[str]
    chunks: int


@dataclass
class Retrieval:
    hits: list[Hit]
    candidates: int
    timings_ms: dict[str, int]


@dataclass
class Answer:
    question: str
    answer: str
    generator: str
    sources: list[Hit]
    verification: Verification
    timings_ms: dict[str, int]
    abstained: bool = False


class RagService:
    def __init__(
        self,
        settings: Settings,
        store: VectorStore,
        embedder: Embedder,
        reranker: Reranker,
        generator: Generator,
    ):
        self.settings = settings
        self.store = store
        self.embedder = embedder
        self.reranker = reranker
        self.generator = generator
        self.bm25 = BM25Encoder(avg_doc_words=settings.bm25_avg_doc_words)

    # --- ingestion -----------------------------------------------------------------

    def ingest_document(self, doc_id: str, markdown: str, known_hash: str | None = None) -> tuple[str, int]:
        """Returns ("added" | "updated" | "unchanged", chunk count)."""
        doc = parse_document(doc_id, markdown)
        if known_hash == doc.content_hash:
            return "unchanged", 0
        chunks = chunk_document(doc, self.settings.chunk_words)
        texts = [c.indexed_text for c in chunks]
        dense = self.embedder.embed_documents(texts)
        sparse = [self.bm25.encode_document(t) for t in texts]
        # Replace, not merge: a shorter new version must not leave old chunks behind.
        self.store.delete_document(doc_id)
        self.store.upsert(chunks, dense, sparse, doc.content_hash)
        return ("updated" if known_hash else "added"), len(chunks)

    def ingest_directory(self, directory: Path, prune: bool = True) -> IngestResult:
        known = {d: meta["content_hash"] for d, meta in self.store.documents().items()}
        result = IngestResult([], [], [], [], 0)
        seen = set()
        for path in sorted(directory.glob("*.md")):
            seen.add(path.name)
            status, n = self.ingest_document(path.name, path.read_text(), known.get(path.name))
            getattr(result, status).append(path.name)
            result.chunks += n
        if prune:
            for doc_id in sorted(set(known) - seen):
                self.store.delete_document(doc_id)
                result.removed.append(doc_id)
        return result

    # --- retrieval -----------------------------------------------------------------

    def retrieve(
        self,
        query: str,
        mode: Mode = "hybrid",
        rerank: bool = True,
        k: int | None = None,
        department: str | None = None,
    ) -> Retrieval:
        k = k or self.settings.top_k
        t0 = time.perf_counter()
        dense = self.embedder.embed_query(query)
        sparse = self.bm25.encode_query(query)
        t1 = time.perf_counter()
        limit = self.settings.candidates if rerank else k
        dept = department.strip().lower() if department else None
        hits = self.store.search(mode, dense, sparse, limit, self.settings.candidates, dept)
        t2 = time.perf_counter()
        candidates = len(hits)
        if rerank:
            hits = self.reranker.rerank(query, hits)
        t3 = time.perf_counter()
        return Retrieval(
            hits=hits[:k],
            candidates=candidates,
            timings_ms={
                "embed": round((t1 - t0) * 1000),
                "search": round((t2 - t1) * 1000),
                "rerank": round((t3 - t2) * 1000),
            },
        )

    async def ask(self, question: str, department: str | None = None, k: int | None = None) -> Answer:
        retrieval = self.retrieve(question, "hybrid", True, k, department)
        abstain = self.should_abstain(retrieval.hits)
        t0 = time.perf_counter()
        # Don't hand the LLM sources that don't answer the question: it may stretch them.
        text = NOT_FOUND if abstain else await self.generator.answer(question, retrieval.hits)
        t1 = time.perf_counter()
        verification = verify(text, retrieval.hits)
        timings = {**retrieval.timings_ms, "generate": round((t1 - t0) * 1000)}
        return Answer(question, text, self.generator.name, retrieval.hits, verification, timings, abstain)

    def should_abstain(self, hits: list[Hit]) -> bool:
        if not hits:
            return True
        return isinstance(self.reranker, CrossEncoderReranker) and hits[0].score < self.settings.min_relevance


def build_service(settings: Settings, http: httpx.AsyncClient | None = None) -> RagService:
    if settings.qdrant_url:
        client = QdrantClient(url=settings.qdrant_url)
    elif settings.qdrant_path == ":memory:":
        client = QdrantClient(":memory:")
    else:
        client = QdrantClient(path=settings.qdrant_path)

    embedder: Embedder = (
        FastEmbedEmbedder(settings.embed_model) if settings.embedder == "fastembed" else HashingEmbedder()
    )
    store = VectorStore(client, settings.collection, embedder.dim)
    store.ensure_collection()

    reranker: Reranker
    if settings.reranker == "cross-encoder":
        reranker = CrossEncoderReranker(settings.rerank_model)
    elif settings.reranker == "lexical":
        reranker = LexicalReranker()
    else:
        reranker = NoReranker()

    return RagService(settings, store, embedder, reranker, choose_generator(settings, http))


def choose_generator(settings: Settings, http: httpx.AsyncClient | None) -> Generator:
    http = http or httpx.AsyncClient()
    wanted = settings.llm
    if wanted in ("auto", "anthropic") and settings.anthropic_api_key:
        return AnthropicGenerator(settings.anthropic_api_key, settings.anthropic_model, http)
    if wanted in ("auto", "openai") and settings.openai_api_key:
        return OpenAIGenerator(settings.openai_api_key, settings.openai_model, http)
    if wanted in ("anthropic", "openai"):
        raise ValueError(f"LLM={wanted} but no API key is set for it")
    return ExtractiveGenerator()
