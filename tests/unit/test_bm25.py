import math

import pytest

from ragwatch.index.bm25 import BM25Index

DOCS = [("d1", ["cat", "sat", "mat"]), ("d2", ["dog", "sat"]), ("d3", ["cat", "cat", "dog"])]


def expected_weight(tf, doc_len, df, n=3, avgdl=8 / 3, k1=1.2, b=0.75):
    idf = math.log(1 + (n - df + 0.5) / (df + 0.5))
    return idf * tf * (k1 + 1) / (tf + k1 * (1 - b + b * doc_len / avgdl))


def test_scores_match_the_bm25_formula():
    index = BM25Index.build(DOCS)
    scores = dict(zip(index.doc_ids, index.scores(["cat"]), strict=True))
    assert scores["d1"] == pytest.approx(expected_weight(tf=1, doc_len=3, df=2))
    assert scores["d3"] == pytest.approx(expected_weight(tf=2, doc_len=3, df=2))
    assert scores["d2"] == 0.0


def test_search_ranks_and_drops_non_matching_documents():
    index = BM25Index.build(DOCS)
    assert [doc for doc, _ in index.search(["cat"], k=10)] == ["d3", "d1"]
    assert index.search(["unknown"], k=5) == []


@pytest.mark.parametrize("k", [0, -1])
def test_search_with_a_non_positive_k_returns_nothing(k):
    assert BM25Index.build(DOCS).search(["cat"], k=k) == []


def test_repeated_query_terms_count_more():
    index = BM25Index.build(DOCS)
    single = dict(index.search(["dog"], k=3))
    double = dict(index.search(["dog", "dog"], k=3))
    assert double["d2"] == pytest.approx(2 * single["d2"])
