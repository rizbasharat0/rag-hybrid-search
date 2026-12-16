from rag.chunking import Chunk
from rag.citations import verify
from rag.generate import NOT_FOUND
from rag.store import Hit


def hit(text, n=0):
    return Hit(Chunk(str(n), "a.md", "T", "HR", "T > S", text, n), 1.0)


SOURCES = [
    hit("Meals are reimbursed up to $75 per day while travelling, including tips.", 0),
    hit("Hotel bookings in Europe are capped at EUR 180 per night.", 1),
]


def test_supported_answer_is_grounded():
    v = verify(
        "Meals are reimbursed up to $75 per day [1]. Hotels in Europe are capped at 180 a night [2].", SOURCES
    )
    assert v.grounded
    assert [c.cited for c in v.checks] == [[1], [2]]


def test_citation_after_the_full_stop_belongs_to_that_sentence():
    v = verify("Meals are reimbursed up to $75 per day. [1] Hotels in Europe are capped at 180. [2]", SOURCES)
    assert v.grounded
    assert len(v.checks) == 2


def test_wrong_number_fails():
    v = verify("Meals are reimbursed up to $90 per day [1].", SOURCES)
    assert not v.grounded
    assert v.checks[0].missing_numbers == ["90"]


def test_number_from_the_other_source_fails():
    v = verify("Meals are reimbursed up to 180 per day [1].", SOURCES)
    assert not v.grounded


def test_uncited_sentence_fails():
    assert not verify("Meals are reimbursed up to $75 per day.", SOURCES).grounded


def test_citing_a_source_that_does_not_exist_fails():
    v = verify("Meals are reimbursed up to $75 per day [3].", SOURCES)
    assert not v.grounded
    assert "does not exist" in v.checks[0].reason


def test_unrelated_words_fail_coverage():
    v = verify("The quarterly roadmap prioritises mobile onboarding work [1].", SOURCES)
    assert not v.grounded


def test_refusal_counts_as_grounded():
    assert verify(NOT_FOUND, SOURCES).grounded
