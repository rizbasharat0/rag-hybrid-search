"""Answer generation from numbered sources, with Claude, OpenAI or an extractive fallback."""

from __future__ import annotations

from typing import Protocol

import httpx

from .store import Hit
from .text import sentences, tokens

SYSTEM_PROMPT = """You answer questions about Northwind Freight's internal documents.
Use ONLY the numbered sources. After every sentence, cite the source(s) it relies on like [1] or [2][3].
Copy numbers, amounts and limits exactly as the source states them.
If the sources do not contain the answer, reply exactly: I can't find this in the documents."""

NOT_FOUND = "I can't find this in the documents."


def format_sources(hits: list[Hit]) -> str:
    return "\n\n".join(
        f"[{i}] {h.chunk.heading_path} ({h.chunk.doc_id})\n{h.chunk.text}" for i, h in enumerate(hits, 1)
    )


class Generator(Protocol):
    name: str

    async def answer(self, question: str, hits: list[Hit]) -> str: ...


class AnthropicGenerator:
    name = "anthropic"

    def __init__(self, api_key: str, model: str, client: httpx.AsyncClient):
        self._key, self._model, self._client = api_key, model, client

    async def answer(self, question: str, hits: list[Hit]) -> str:
        r = await self._client.post(
            "https://api.anthropic.com/v1/messages",
            headers={"x-api-key": self._key, "anthropic-version": "2023-06-01"},
            json={
                "model": self._model,
                "max_tokens": 600,
                "temperature": 0,
                "system": SYSTEM_PROMPT,
                "messages": [
                    {"role": "user", "content": f"Sources:\n\n{format_sources(hits)}\n\nQuestion: {question}"}
                ],
            },
            timeout=60,
        )
        r.raise_for_status()
        return "".join(b.get("text", "") for b in r.json()["content"] if b.get("type") == "text").strip()


class OpenAIGenerator:
    name = "openai"

    def __init__(self, api_key: str, model: str, client: httpx.AsyncClient):
        self._key, self._model, self._client = api_key, model, client

    async def answer(self, question: str, hits: list[Hit]) -> str:
        r = await self._client.post(
            "https://api.openai.com/v1/chat/completions",
            headers={"authorization": f"Bearer {self._key}"},
            json={
                "model": self._model,
                "temperature": 0,
                "max_tokens": 600,
                "messages": [
                    {"role": "system", "content": SYSTEM_PROMPT},
                    {
                        "role": "user",
                        "content": f"Sources:\n\n{format_sources(hits)}\n\nQuestion: {question}",
                    },
                ],
            },
            timeout=60,
        )
        r.raise_for_status()
        return (r.json()["choices"][0]["message"]["content"] or "").strip()


class ExtractiveGenerator:
    """No LLM: answers with the source sentences that best match the question, each cited.

    Keeps the service useful (and testable) without an API key. It can't paraphrase or
    combine facts, but everything it says is copied from a source.
    """

    name = "extractive"

    def __init__(self, max_sentences: int = 2, min_overlap: int = 1):
        self._max = max_sentences
        self._min = min_overlap

    async def answer(self, question: str, hits: list[Hit]) -> str:
        q = set(tokens(question))
        scored = []
        for i, hit in enumerate(hits, 1):
            for s in sentences(hit.chunk.text):
                overlap = len(q & set(tokens(s)))
                # Prefer higher-ranked sources when overlap ties.
                scored.append((overlap, -i, s, i))
        scored.sort(reverse=True)
        picked = [(s, i) for overlap, _, s, i in scored[: self._max] if overlap >= self._min]
        if not picked:
            return NOT_FOUND
        return " ".join(f"{s.rstrip('.')}. [{i}]" for s, i in picked)
