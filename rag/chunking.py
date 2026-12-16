"""Heading-aware chunking for Markdown documents.

Each chunk stays inside one section and remembers its heading path, e.g.
"Travel and expenses > Meals". The path is prepended to the text that gets
embedded, so a short paragraph like "Up to $75 per day" still carries the
context that it is about meals on business trips.
"""

from __future__ import annotations

import hashlib
import re
import uuid
from dataclasses import dataclass

import yaml

from .text import sentences

_FRONT_MATTER = re.compile(r"^---\n(.*?)\n---\n", re.DOTALL)
_HEADING = re.compile(r"^(#{1,6})\s+(.*)$")
_NAMESPACE = uuid.UUID("6f1c3c8e-3a57-4b5e-9a39-2c0a7d7e4b11")


@dataclass(frozen=True)
class Chunk:
    id: str
    doc_id: str
    title: str
    department: str
    heading_path: str
    text: str
    ordinal: int

    @property
    def indexed_text(self) -> str:
        """What gets embedded and BM25-indexed: section context + body."""
        return f"{self.heading_path}\n{self.text}"


@dataclass(frozen=True)
class Document:
    doc_id: str
    title: str
    department: str
    body: str
    content_hash: str


def parse_document(doc_id: str, markdown: str) -> Document:
    meta: dict = {}
    body = markdown
    match = _FRONT_MATTER.match(markdown)
    if match:
        meta = yaml.safe_load(match.group(1)) or {}
        body = markdown[match.end() :]
    title = str(meta.get("title") or doc_id.rsplit(".", 1)[0].replace("-", " ").capitalize())
    return Document(
        doc_id=doc_id,
        title=title,
        department=str(meta.get("department", "general")).strip().lower(),
        body=body,
        content_hash=hashlib.sha256(markdown.encode()).hexdigest(),
    )


def _sections(body: str, title: str) -> list[tuple[str, str]]:
    """(heading path, text) for each section. Text before the first heading belongs to the title."""
    stack: list[tuple[int, str]] = []
    current: list[str] = []
    out: list[tuple[str, str]] = []

    def flush():
        text = "\n".join(current).strip()
        if text:
            names = [h for _, h in stack] or [title]
            if names[0] != title:
                names = [title, *names]
            out.append((" > ".join(names), text))
        current.clear()

    for line in body.splitlines():
        m = _HEADING.match(line)
        if m:
            flush()
            level = len(m.group(1))
            stack = [s for s in stack if s[0] < level] + [(level, m.group(2).strip())]
        else:
            current.append(line)
    flush()
    return out


def chunk_document(doc: Document, max_words: int = 120) -> list[Chunk]:
    """Split each section into chunks of at most ~max_words, on sentence boundaries.

    Consecutive chunks of the same section share one sentence of overlap, so a fact
    split across the boundary is still whole in one of them.
    """
    chunks: list[Chunk] = []
    for heading_path, text in _sections(doc.body, doc.title):
        parts = sentences(" ".join(text.split()))
        window: list[str] = []
        for sentence in parts:
            if window and len(" ".join([*window, sentence]).split()) > max_words:
                chunks.append(_make(doc, heading_path, " ".join(window), len(chunks)))
                window = window[-1:]  # one sentence of overlap
            window.append(sentence)
        if window:
            chunks.append(_make(doc, heading_path, " ".join(window), len(chunks)))
    return chunks


def _make(doc: Document, heading_path: str, text: str, ordinal: int) -> Chunk:
    return Chunk(
        # Stable IDs: re-ingesting the same document overwrites the same points.
        id=str(uuid.uuid5(_NAMESPACE, f"{doc.doc_id}#{ordinal}")),
        doc_id=doc.doc_id,
        title=doc.title,
        department=doc.department,
        heading_path=heading_path,
        text=text,
        ordinal=ordinal,
    )
