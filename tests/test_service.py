import asyncio

import pytest

from tests.conftest import HANDBOOK


def test_ingest_is_idempotent(service):
    again = service.ingest_directory(HANDBOOK)
    assert again.added == again.updated == again.removed == []
    assert len(again.unchanged) == len(list(HANDBOOK.glob("*.md")))
    assert again.chunks == 0


def test_updating_a_document_replaces_all_its_chunks(empty_service):
    long = "---\ntitle: Pets\n---\n# Pets\n\n" + " ".join(f"Rule {i} about dogs at work." for i in range(60))
    assert empty_service.ingest_document("pets.md", long)[0] == "added"
    before = empty_service.store.documents()["pets.md"]
    status, n = empty_service.ingest_document(
        "pets.md", "# Pets\n\nNo pets in the office.", before["content_hash"]
    )
    assert status == "updated" and n == 1
    hits = empty_service.retrieve("dogs at work rule", "hybrid", False, k=10).hits
    assert [h.chunk.text for h in hits] == ["No pets in the office."]


def test_files_deleted_from_disk_are_pruned(service, tmp_path):
    (tmp_path / "only.md").write_text("# Only\n\nThe only document left.")
    result = service.ingest_directory(tmp_path)
    assert result.added == ["only.md"]
    assert len(result.removed) == len(list(HANDBOOK.glob("*.md")))
    assert list(service.store.documents()) == ["only.md"]


@pytest.mark.parametrize("mode", ["dense", "sparse", "hybrid"])
def test_every_mode_returns_k_ranked_hits(service, mode):
    r = service.retrieve("How many days of annual leave do I get?", mode, False, k=3)
    assert len(r.hits) == 3
    assert set(r.timings_ms) == {"embed", "search", "rerank"}


def test_department_filter(service):
    departments = {
        c for c in (h.chunk.department for h in service.retrieve("policy", "hybrid", False, 10).hits)
    }
    assert len(departments) > 1
    only = service.retrieve("policy", "hybrid", False, 10, department="Finance").hits
    assert only and {h.chunk.department for h in only} == {"finance"}


def test_ask_returns_a_grounded_cited_answer(service):
    answer = asyncio.run(service.ask("What is the daily meal allowance when travelling?"))
    assert answer.generator == "extractive"
    assert "[1]" in answer.answer or "[2]" in answer.answer
    assert answer.verification.grounded
    assert "generate" in answer.timings_ms


def test_abstains_when_the_cross_encoder_finds_nothing_relevant(service):
    from rag.chunking import Chunk
    from rag.rerank import CrossEncoderReranker
    from rag.store import Hit

    service.reranker = object.__new__(CrossEncoderReranker)  # scale-aware threshold, no model load
    weak = [Hit(Chunk("1", "a.md", "T", "x", "T", "Unrelated text.", 0), -9.0)]
    strong = [Hit(Chunk("1", "a.md", "T", "x", "T", "Relevant text.", 0), 3.0)]
    assert service.should_abstain(weak)
    assert not service.should_abstain(strong)
    assert service.should_abstain([])


def test_lexical_reranker_never_abstains_on_score(service):
    hits = service.retrieve("annual leave", "hybrid", True).hits
    assert not service.should_abstain(hits)
