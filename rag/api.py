"""HTTP API: ask, search, and manage the indexed documents."""

from __future__ import annotations

import re
from contextlib import asynccontextmanager
from typing import Literal

import httpx
from fastapi import FastAPI, HTTPException, Request
from pydantic import BaseModel, Field

from .config import Settings
from .service import RagService, build_service

DOC_ID = re.compile(r"^[a-z0-9][a-z0-9._-]{0,100}\.md$")


class AskRequest(BaseModel):
    question: str = Field(min_length=3, max_length=1000)
    department: str | None = Field(default=None, description="Only search this department's documents")
    top_k: int = Field(default=5, ge=1, le=10)


class SearchRequest(AskRequest):
    mode: Literal["dense", "sparse", "hybrid"] = "hybrid"
    rerank: bool = True


class DocumentIn(BaseModel):
    doc_id: str = Field(examples=["parking.md"])
    markdown: str = Field(min_length=1, max_length=500_000)


def _source(i: int, hit) -> dict:
    c = hit.chunk
    return {
        "n": i,
        "doc_id": c.doc_id,
        "title": c.title,
        "section": c.heading_path,
        "text": c.text,
        "score": hit.score,
    }


def create_app(settings: Settings | None = None, service: RagService | None = None) -> FastAPI:
    settings = settings or Settings()

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        if service is not None:
            app.state.rag = service
            yield
            return
        async with httpx.AsyncClient() as http:
            rag = build_service(settings, http)
            if settings.auto_ingest and settings.docs_dir.exists():
                rag.ingest_directory(settings.docs_dir, prune=False)
            app.state.rag = rag
            yield

    app = FastAPI(
        title="RAG with hybrid search",
        version="1.0.0",
        description="Grounded answers over internal documents: dense + BM25 retrieval in Qdrant, "
        "RRF fusion, cross-encoder reranking, and verified citations. Sample data is fictional.",
        lifespan=lifespan,
    )

    def rag(request: Request) -> RagService:
        return request.app.state.rag

    @app.post("/ask")
    async def ask(body: AskRequest, request: Request):
        """Answer a question with numbered citations, and report which sentences the sources support."""
        result = await rag(request).ask(body.question, body.department, body.top_k)
        v = result.verification
        return {
            "question": result.question,
            "answer": result.answer,
            "grounded": v.grounded,
            "abstained": result.abstained,
            "generator": result.generator,
            "sentences": [
                {
                    "text": c.sentence,
                    "cites": c.cited,
                    "supported": c.supported,
                    "reason": c.reason or None,
                    "missing_numbers": c.missing_numbers or None,
                }
                for c in v.checks
            ],
            "sources": [_source(i, h) for i, h in enumerate(result.sources, 1)],
            "timings_ms": result.timings_ms,
        }

    @app.post("/search")
    async def search(body: SearchRequest, request: Request):
        """Retrieval only, in any mode. Useful for comparing dense, BM25 and hybrid side by side."""
        r = rag(request).retrieve(body.question, body.mode, body.rerank, body.top_k, body.department)
        return {
            "mode": body.mode,
            "reranked": body.rerank,
            "candidates": r.candidates,
            "results": [_source(i, h) for i, h in enumerate(r.hits, 1)],
            "timings_ms": r.timings_ms,
        }

    @app.get("/documents")
    async def documents(request: Request):
        return [{"doc_id": d, **meta} for d, meta in sorted(rag(request).store.documents().items())]

    @app.put("/documents")
    async def put_document(body: DocumentIn, request: Request):
        """Add or replace one Markdown document (front matter: title, department)."""
        if not DOC_ID.match(body.doc_id):
            raise HTTPException(
                400, "doc_id must be lower-case, end in .md and use only a-z, 0-9, '.', '_', '-'"
            )
        service = rag(request)
        known = service.store.documents().get(body.doc_id, {}).get("content_hash")
        status, chunks = service.ingest_document(body.doc_id, body.markdown, known)
        return {"doc_id": body.doc_id, "status": status, "chunks": chunks}

    @app.delete("/documents/{doc_id}", status_code=204)
    async def delete_document(doc_id: str, request: Request):
        service = rag(request)
        if doc_id not in service.store.documents():
            raise HTTPException(404, "Document not found")
        service.store.delete_document(doc_id)

    @app.get("/health")
    async def health(request: Request):
        service = rag(request)
        return {
            "status": "ok",
            "documents": len(service.store.documents()),
            "embedder": type(service.embedder).__name__,
            "reranker": type(service.reranker).__name__,
            "generator": service.generator.name,
        }

    return app


app = create_app()
