from pathlib import Path

import pytest

from rag.config import Settings
from rag.service import build_service

ROOT = Path(__file__).resolve().parents[1]
HANDBOOK = ROOT / "data" / "handbook"


def offline_settings(**overrides) -> Settings:
    """No model downloads, no API keys, no Qdrant server: runs anywhere."""
    base = dict(
        qdrant_url=None,
        qdrant_path=":memory:",
        embedder="hashing",
        reranker="lexical",
        llm="extractive",
        anthropic_api_key="",
        openai_api_key="",
        auto_ingest=False,
        docs_dir=HANDBOOK,
    )
    return Settings(_env_file=None, **{**base, **overrides})


@pytest.fixture
def service():
    svc = build_service(offline_settings())
    svc.ingest_directory(HANDBOOK)
    return svc


@pytest.fixture
def empty_service():
    return build_service(offline_settings())
