# rag-hybrid-search

Answers questions about a company's internal documents with **cited, checked** answers. Retrieval
combines dense embeddings and BM25 in Qdrant, fuses them with Reciprocal Rank Fusion, and reranks
with a cross-encoder. Every answer is verified sentence by sentence against the sources it cites,
and the service says "I can't find this" instead of stretching weak matches.

The sample corpus is a fictional company handbook (Northwind Freight).

```
question ─► embed (BGE-small, 384-d) ─┐
         └► BM25 sparse vector ───────┤  Qdrant: prefetch 20 + 20 ─► RRF fusion
                                      ▼
                         cross-encoder rerank (MiniLM) ─► top score < −7 ? ─► "can't find this"
                                      ▼
                      top 5 chunks ─► Claude / OpenAI / extractive ─► answer with [n] citations
                                                                          ▼
                                              verifier: every sentence cited, numbers match,
                                              ≥50% of its key words found in the cited source
```

## Results

From `python -m rag.evaluate` on 35 labelled questions ([full write-up](docs/EVAL.md)):

| Retrieval | Recall@1 | Recall@5 | MRR |
|---|---|---|---|
| Dense only | 0.86 | 1.00 | 0.92 |
| BM25 only | 0.80 | 0.97 | 0.86 |
| Hybrid (RRF) | 0.86 | 1.00 | 0.92 |
| Hybrid + rerank | **0.97** | **1.00** | **0.99** |

Abstention catches 9 of 10 out-of-scope questions at the cost of 1 of 35 answerable ones. The set
is small, and EVAL.md says what the numbers do and don't show.

## Try it

Docker (Qdrant server + API, models baked into the image):

```bash
git clone https://github.com/rizbasharat0/rag-hybrid-search && cd rag-hybrid-search
docker compose up --build        # API on http://localhost:8000, docs at /docs
```

Or locally with embedded Qdrant (no server needed):

```bash
python -m venv .venv && . .venv/bin/activate
pip install -e ".[dev]"
uvicorn rag.api:app --reload     # indexes data/handbook on first start
```

Ask a question:

```bash
curl -s localhost:8000/ask -H 'content-type: application/json' \
  -d '{"question": "How long do I have to file an expense claim?"}'
```

```json
{
  "answer": "Submit every claim in Ledgerly within 30 days of the expense. [1] Claims older than 90 days are not paid. [1]",
  "grounded": true,
  "abstained": false,
  "generator": "extractive",
  "sentences": [{"text": "Submit every claim in Ledgerly within 30 days of the expense [1].", "cites": [1], "supported": true}, "..."],
  "sources": [{"n": 1, "doc_id": "travel-and-expenses.md", "section": "Travel and expenses", "...": "..."}],
  "timings_ms": {"embed": 20, "search": 2, "rerank": 237, "generate": 0}
}
```

Without an API key the service answers **extractively**: it copies the best-matching source
sentences, with citations. Set `ANTHROPIC_API_KEY` (or `OPENAI_API_KEY`) in `.env` to get written
answers from Claude (or GPT); the same verifier checks them.

## API

| Method | Path | What it does |
|---|---|---|
| POST | `/ask` | Answer + per-sentence verification + sources. Optional `department` filter, `top_k` |
| POST | `/search` | Retrieval only, `mode`: `dense` / `sparse` / `hybrid`, `rerank` on/off, for comparing |
| GET | `/documents` | Indexed documents with title, department, chunk count, content hash |
| PUT | `/documents` | Add or replace a Markdown document; unchanged content is skipped |
| DELETE | `/documents/{doc_id}` | Remove a document and all its chunks |
| GET | `/health` | Status, document count, which models are active |

## Design notes

- **Hybrid in the database, not in Python.** Qdrant stores a dense vector and a BM25 sparse vector
  per chunk (IDF computed by Qdrant via `Modifier.IDF`) and fuses both candidate lists with RRF in
  one query. RRF uses ranks, not scores, so cosine and BM25 scales never need calibrating.
- **Chunks know where they are.** Splitting follows Markdown headings; each chunk is indexed with
  its heading path ("Travel and expenses > Hotels > Europe"), so a body that never says "hotel"
  still matches a hotel question. Long sections split at sentences with one sentence of overlap.
- **Re-indexing is cheap and correct.** Each document stores a content hash; unchanged files are
  skipped. An update deletes the document's old chunks before writing new ones, so a shorter new
  version can't leave stale chunks behind. Files deleted from disk are pruned.
- **Abstain before generating.** If the reranker's best score is below the threshold, the LLM is
  never called; weak sources invite a confident wrong answer. The threshold was picked from the
  labelled sets, not guessed (see EVAL.md).
- **Verify after generating.** A sentence passes only if it cites a source that exists, every
  number in it appears in the cited source, and at least half its key words do. `grounded` is
  false if any sentence fails, with a reason per sentence, so a UI can flag the exact claim.
- **Runs with no keys and no downloads.** Tests use a hashing embedder, a lexical reranker,
  in-memory Qdrant and the extractive generator; the LLM clients are tested against mocked HTTP.

## Configuration

Environment variables (or `.env`): `QDRANT_URL` (unset = embedded at `./qdrant_data`),
`EMBEDDER` (`fastembed`/`hashing`), `RERANKER` (`cross-encoder`/`lexical`/`none`),
`LLM` (`auto`/`anthropic`/`openai`/`extractive`), `ANTHROPIC_API_KEY`, `OPENAI_API_KEY`,
`CHUNK_WORDS` (120), `CANDIDATES` (20), `TOP_K` (5), `MIN_RELEVANCE` (−7.0). See `rag/config.py`.

## Development

```bash
pytest -q                          # 40 tests, offline
ruff check . && ruff format --check .
python -m rag.evaluate             # retrieval metrics with the real models
python -m rag.ingest data/handbook # index a folder from the CLI
```

## Limits

- The verifier checks word and number overlap, not meaning: a sentence that reuses a source's
  words to say something it doesn't would pass. An NLI model would catch more, at a latency cost.
- Department filtering is a metadata filter, not access control.
- One collection, English only, Markdown only.

## Project layout

```
rag/        config, chunking, embeddings, sparse (BM25), store (Qdrant), rerank,
            generate (LLM clients + extractive), citations (verifier), service, api, evaluate, ingest
data/       handbook/ (10 docs), eval.jsonl (35 labelled questions), out_of_scope.txt
tests/      chunking, BM25/embeddings, citations, service, API + mocked LLMs
docs/       EVAL.md, WALKTHROUGH.md
```

MIT licensed.
