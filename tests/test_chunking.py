from rag.chunking import chunk_document, parse_document

DOC = """---
title: Travel policy
department: Finance
---
# Travel policy

Intro sentence about travel.

## Meals

You can claim up to $75 per day for meals. Alcohol is not reimbursed.

## Hotels

### Europe

Book through the portal. The nightly cap is EUR 180.
"""


def test_front_matter_is_parsed():
    doc = parse_document("travel.md", DOC)
    assert doc.title == "Travel policy"
    assert doc.department == "finance"  # normalised so filters are case-insensitive
    assert not doc.body.startswith("---")


def test_title_falls_back_to_file_name():
    doc = parse_document("remote-work.md", "Just text.")
    assert doc.title == "Remote work"


def test_chunks_carry_their_heading_path():
    chunks = chunk_document(parse_document("travel.md", DOC))
    paths = [c.heading_path for c in chunks]
    assert any(p.endswith("Meals") for p in paths)
    europe = next(c for c in chunks if "EUR 180" in c.text)
    assert "Hotels" in europe.heading_path and "Europe" in europe.heading_path
    # The heading path is indexed with the text, so "hotel cap in Europe" can match a body
    # that never says "hotel".
    assert europe.heading_path in europe.indexed_text


def test_long_sections_split_under_the_limit_with_overlap():
    sentences = [f"Sentence number {i} has a handful of ordinary words in it." for i in range(40)]
    doc = parse_document("long.md", "# Long\n\n" + " ".join(sentences))
    chunks = chunk_document(doc, max_words=60)
    assert len(chunks) > 3
    for c in chunks:
        # one overlap sentence may push a chunk slightly past the limit
        assert len(c.text.split()) <= 60 + 12
    # consecutive chunks share a sentence, so a fact on a boundary isn't cut in half
    first_tail = chunks[0].text.split(". ")[-1].rstrip(".")
    assert first_tail in chunks[1].text


def test_chunk_ids_are_stable_and_unique():
    a = chunk_document(parse_document("travel.md", DOC))
    b = chunk_document(parse_document("travel.md", DOC))
    assert [c.id for c in a] == [c.id for c in b]
    assert len({c.id for c in a}) == len(a)


def test_content_hash_changes_with_content():
    assert parse_document("t.md", DOC).content_hash != parse_document("t.md", DOC + "x").content_hash
