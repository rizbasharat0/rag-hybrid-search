# Retrieval evaluation

Reproduce with `python -m rag.evaluate` (real models; downloads ~90 MB once) or
`python -m rag.evaluate --offline` (no downloads). The CI `eval` job runs the first and posts the
table to the job summary.

## Setup

- **Corpus:** 10 fictional Northwind Freight handbook pages (`data/handbook/`), 44 chunks at 120 words.
- **Questions:** 35 in `data/eval.jsonl`, written in the way an employee would ask, deliberately
  **not** reusing the document's wording where possible ("vacation days" vs. "annual leave",
  "laptop might be hacked" vs. "suspected compromise").
- **Label:** the expected document plus an evidence phrase. A retrieved chunk counts as correct if
  it is from that document and contains the phrase, so labels survive changes to chunk size.
- **Out of scope:** 10 questions in `data/out_of_scope.txt` that the handbook does not answer.

## Results: BGE-small-en-v1.5 + ms-marco-MiniLM-L-6-v2 cross-encoder

| Retrieval | Recall@1 | Recall@3 | Recall@5 | MRR |
|---|---|---|---|---|
| Dense only | 0.86 | 1.00 | 1.00 | 0.92 |
| BM25 only | 0.80 | 0.89 | 0.97 | 0.86 |
| Hybrid (RRF) | 0.86 | 0.97 | 1.00 | 0.92 |
| Hybrid + rerank | **0.97** | **1.00** | **1.00** | **0.99** |

- Extractive answers (no LLM) on hybrid + rerank: 31/35 contain the labelled fact; 35/35 pass
  citation verification.
- Abstaining when the top cross-encoder score is below −7.0 catches 9/10 out-of-scope questions
  and wrongly abstains on 1/35 answerable ones (a question whose correct chunk the reranker had
  already ranked below the top).

## What the numbers say, and don't

- **The reranker is the biggest win:** it lifts Recall@1 from 0.86 to 0.97. With a top-5 context
  window, the bigger effect on answers is that the right chunk is *first*, where an LLM pays it
  the most attention.
- **RRF on its own did not beat dense here.** Its value is robustness: it is never the worst mode
  on a question, and it gives the reranker a candidate pool that contains both retrievers' hits.
  Per-question ranks (dense / BM25 / hybrid / hybrid+rerank) show each side winning:
  - "Can unused holiday roll over to next year?": 3 / **1** / 2 / 1. The page shares the
    exact words "unused" and "next year" with the question.
  - "How fast must a sev1 page be acknowledged?": 2 / **1** / 1 / 1. The page uses the exact
    words "pages" and "acknowledged"; dense first returns the incident-response section on
    status-page updates.
  - "Can I work from Spain for a month?": **1** / 4 / 1 / 1. The page says "working abroad",
    so there is no lexical overlap and meaning wins.
  - "How many vacation days do I get each year?": 2 / 6 / 4 / **1**. Only the reranker reads
    the question and chunk together well enough to fix it.
- **The set is small.** 35 questions means one question moves Recall@1 by 0.03. These numbers
  show the method, not a benchmark result; on a real corpus I'd grow the labelled set from
  logged queries first.
- **Offline mode** (hashing embedder + lexical reranker) is for tests and CI, not quality:
  Recall@1 0.66 (hybrid) / 0.77 (with lexical rerank). BM25 alone is the same in both modes,
  0.80 / 0.89 / 0.97 / 0.86, because it does not depend on a model.

## Not measured

- Answer quality with Claude or OpenAI. The citation verifier runs on every LLM answer and returns
  `grounded` with per-sentence reasons, but I have no labelled LLM runs to report.
- Latency at scale. Locally, a query takes ~20 ms to embed and ~2 ms to search; reranking 20
  candidates on CPU takes ~240 ms.
