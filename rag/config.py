"""All settings come from environment variables (or .env)."""

from __future__ import annotations

from pathlib import Path
from typing import Literal

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    # Vector store: a Qdrant server URL, or a local folder (embedded mode), or ":memory:".
    qdrant_url: str | None = None
    qdrant_path: str = "qdrant_data"
    collection: str = "handbook"

    # Retrieval models. "hashing" and "lexical" need no downloads (used in tests and CI).
    embedder: Literal["fastembed", "hashing"] = "fastembed"
    embed_model: str = "BAAI/bge-small-en-v1.5"
    reranker: Literal["cross-encoder", "lexical", "none"] = "cross-encoder"
    rerank_model: str = "Xenova/ms-marco-MiniLM-L-6-v2"

    # Answer generation. "auto" uses Claude if a key is set, then OpenAI, else the extractive fallback.
    llm: Literal["auto", "anthropic", "openai", "extractive"] = "auto"
    anthropic_api_key: str = ""
    anthropic_model: str = "claude-sonnet-5-5"
    openai_api_key: str = ""
    openai_model: str = "gpt-4o-mini"

    # Chunking and retrieval knobs.
    chunk_words: int = 120
    candidates: int = 20  # per retriever, before fusion
    top_k: int = 5  # chunks given to the LLM
    bm25_avg_doc_words: float = 80.0
    # Abstain (answer "can't find this") when the best cross-encoder score is below this.
    # Picked from data/eval.jsonl vs data/out_of_scope.txt; see docs/EVAL.md. Only applies
    # to the cross-encoder, whose scores are on a known scale.
    min_relevance: float = -7.0

    docs_dir: Path = Path("data/handbook")
    auto_ingest: bool = True  # ingest docs_dir on startup (skips unchanged files)
