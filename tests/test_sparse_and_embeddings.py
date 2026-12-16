import math

from rag.embeddings import HashingEmbedder
from rag.sparse import BM25Encoder, term_index


def test_bm25_query_is_unweighted_term_set():
    q = BM25Encoder().encode_query("parking permit permit")
    assert len(q.indices) == len(set(q.indices)) == 2
    assert all(v == 1.0 for v in q.values)


def test_bm25_document_saturates_term_frequency():
    enc = BM25Encoder(avg_doc_words=10)
    one = enc.encode_document("permit and some other words here")
    many = enc.encode_document("permit permit permit permit and some words")
    w1 = dict(zip(one.indices, one.values, strict=True))[term_index("permit")]
    w4 = dict(zip(many.indices, many.values, strict=True))[term_index("permit")]
    assert w1 < w4 < 4 * w1  # more is better, with diminishing returns


def test_stopwords_are_not_indexed():
    assert BM25Encoder().encode_query("the of and").indices == []


def test_hashing_embedder_is_normalised_and_deterministic():
    e = HashingEmbedder()
    a = e.embed_query("overtime approval")
    assert math.isclose(sum(x * x for x in a), 1.0, rel_tol=1e-6)
    assert a == e.embed_documents(["overtime approval"])[0]
    assert len(a) == e.dim
