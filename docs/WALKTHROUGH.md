# Walkthrough

A 10-minute tour for a reviewer. Start the service (`docker compose up --build` or
`uvicorn rag.api:app`) and open http://localhost:8000/docs.

1. **A plain answer.** `POST /ask` with "How long do I have to file an expense claim?" Note the
   `[1]` citations, `sentences[].supported`, and `sources[0].section`, which shows the heading
   path the chunk came from.

2. **Retrievers disagree.** `POST /search` with "Can unused holiday roll over to next year?" three
   times: `mode: dense`, `sparse`, `hybrid`, all with `rerank: false`. BM25 ranks the right chunk
   first on the exact words "unused" and "next year"; dense ranks it third. Then try
   "Can I work from Spain for a month?", where it's the other way round.

3. **Reranking.** "How many vacation days do I get each year?" in `hybrid` with `rerank: false`
   puts the right chunk at 4; with `rerank: true` it's 1.

4. **Abstaining.** `/ask` with "What is the capital of Peru?" returns `abstained: true` and
   "I can't find this in the documents." Look at `rag/service.py::should_abstain`, then the
   threshold reasoning in `docs/EVAL.md`.

5. **Live document updates.** `PUT /documents` with
   `{"doc_id": "parking.md", "markdown": "# Parking\n\nVisitors park in bays 7 to 9."}` then ask
   "Where do visitors park?" Send the same body again: `status` is `unchanged`. `DELETE` it.

6. **The verifier.** `tests/test_citations.py` shows what fails: a wrong number, a number from a
   different source, no citation, a citation to a source that doesn't exist, unrelated words.

7. **Code to read first:** `rag/store.py` (`search`: the prefetch + RRF query),
   `rag/service.py` (`ingest_document`, `ask`), `rag/citations.py`, `rag/evaluate.py`.
