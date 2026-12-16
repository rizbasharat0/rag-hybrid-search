"""Measure retrieval quality on the labelled question set.

    python -m rag.evaluate                 # BGE-small + cross-encoder (downloads models once)
    python -m rag.evaluate --offline       # hashing embedder + lexical reranker, no downloads

A retrieved chunk counts as correct when it comes from the expected document AND
contains the evidence phrase. Labels name a phrase, not a chunk ID, so they stay
valid when chunk size changes.
"""

from __future__ import annotations

import argparse
import asyncio
import json
from pathlib import Path

from .citations import verify
from .config import Settings
from .generate import NOT_FOUND, ExtractiveGenerator
from .service import build_service
from .text import normalise

CONFIGS = [
    ("Dense only", "dense", False),
    ("BM25 only", "sparse", False),
    ("Hybrid (RRF)", "hybrid", False),
    ("Hybrid + rerank", "hybrid", True),
]


def _is_hit(hit, item) -> bool:
    return (
        hit.chunk.doc_id == item["doc"]
        and normalise(item["evidence"]).lower() in normalise(hit.chunk.text).lower()
    )


def run(offline: bool, eval_path: Path, docs_dir: Path, out_path: Path) -> str:
    settings = Settings(
        qdrant_url=None,
        qdrant_path=":memory:",
        embedder="hashing" if offline else "fastembed",
        reranker="lexical" if offline else "cross-encoder",
        llm="extractive",
        auto_ingest=False,
    )
    service = build_service(settings)
    ingest = service.ingest_directory(docs_dir)
    items = [json.loads(line) for line in eval_path.read_text().splitlines() if line.strip()]

    rows = []
    for label, mode, rerank in CONFIGS:
        ranks = []
        for item in items:
            hits = service.retrieve(item["question"], mode, rerank, k=10).hits
            ranks.append(next((i for i, h in enumerate(hits, 1) if _is_hit(h, item)), None))
        n = len(items)
        recall = {k: sum(1 for r in ranks if r and r <= k) / n for k in (1, 3, 5)}
        mrr = sum(1 / r for r in ranks if r) / n
        rows.append((label, recall[1], recall[3], recall[5], mrr))

    # Abstention: questions the handbook can't answer vs ones it can.
    out_of_scope = [q for q in out_path.read_text().splitlines() if q.strip()]
    abstain_out = sum(service.should_abstain(service.retrieve(q, "hybrid", True).hits) for q in out_of_scope)
    abstain_in = sum(
        service.should_abstain(service.retrieve(i["question"], "hybrid", True).hits) for i in items
    )

    # Extractive answers over the full pipeline: is the answer grounded, and does it state the fact?
    grounded = correct = 0
    gen = ExtractiveGenerator()
    for item in items:
        hits = service.retrieve(item["question"], "hybrid", True).hits
        answer = (
            NOT_FOUND if service.should_abstain(hits) else asyncio.run(gen.answer(item["question"], hits))
        )
        grounded += verify(answer, hits).grounded
        correct += normalise(item["evidence"]).lower() in normalise(answer).lower()

    models = (
        "hashing embedder + lexical reranker"
        if offline
        else f"{settings.embed_model} + {settings.rerank_model}"
    )
    lines = [
        f"Questions: {len(items)}, documents: {len(ingest.added)}, chunks: {ingest.chunks}.",
        f"Models: {models}.",
        "",
        "| Retrieval | Recall@1 | Recall@3 | Recall@5 | MRR |",
        "|---|---|---|---|---|",
        *[f"| {label} | {r1:.2f} | {r3:.2f} | {r5:.2f} | {mrr:.2f} |" for label, r1, r3, r5, mrr in rows],
        "",
        f"Extractive answers (no LLM) on hybrid + rerank: {correct}/{len(items)} state the labelled fact, "
        f"{grounded}/{len(items)} pass citation verification.",
    ]
    if not offline:
        lines += [
            "",
            f"Abstain threshold {settings.min_relevance} (cross-encoder score of the top chunk): "
            f"abstains on {abstain_out}/{len(out_of_scope)} out-of-scope questions "
            f"and on {abstain_in}/{len(items)} answerable ones.",
        ]
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--offline", action="store_true", help="no model downloads")
    parser.add_argument("--eval", type=Path, default=Path("data/eval.jsonl"))
    parser.add_argument("--docs", type=Path, default=Path("data/handbook"))
    parser.add_argument("--out-of-scope", type=Path, default=Path("data/out_of_scope.txt"))
    args = parser.parse_args()
    print(run(args.offline, args.eval, args.docs, args.out_of_scope))


if __name__ == "__main__":
    main()
