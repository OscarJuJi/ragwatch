"""Okapi BM25 over a sparse document-term matrix, implemented from scratch."""

from __future__ import annotations

from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
from scipy import sparse


@dataclass
class BM25Index:
    doc_ids: list[str]
    vocabulary: dict[str, int]
    weights: sparse.csr_matrix  # (documents, terms): per-term BM25 contribution
    k1: float
    b: float

    @classmethod
    def build(
        cls, documents: Sequence[tuple[str, Sequence[str]]], k1: float = 1.2, b: float = 0.75
    ) -> BM25Index:
        doc_ids = [doc_id for doc_id, _ in documents]
        vocabulary: dict[str, int] = {}
        rows: list[int] = []
        cols: list[int] = []
        term_freqs: list[float] = []
        lengths = np.zeros(len(documents), dtype=np.float64)
        for row, (_, tokens) in enumerate(documents):
            lengths[row] = len(tokens)
            for term, count in Counter(tokens).items():
                rows.append(row)
                cols.append(vocabulary.setdefault(term, len(vocabulary)))
                term_freqs.append(float(count))
        n_docs, n_terms = len(documents), len(vocabulary)
        row_idx, col_idx = np.asarray(rows, dtype=np.int64), np.asarray(cols, dtype=np.int64)
        tf = np.asarray(term_freqs, dtype=np.float64)
        df = np.bincount(col_idx, minlength=n_terms)
        idf = np.log1p((n_docs - df + 0.5) / (df + 0.5))
        avgdl = float(lengths.mean()) if n_docs else 0.0
        length_norm = k1 * (1 - b + b * lengths[row_idx] / avgdl) if avgdl > 0 else k1
        values = idf[col_idx] * tf * (k1 + 1) / (tf + length_norm)
        weights = sparse.csr_matrix((values, (row_idx, col_idx)), shape=(n_docs, n_terms))
        return cls(doc_ids, vocabulary, weights, k1, b)

    def scores(self, query_tokens: Sequence[str]) -> np.ndarray:
        columns = [self.vocabulary[t] for t in query_tokens if t in self.vocabulary]
        if not columns:
            return np.zeros(len(self.doc_ids), dtype=np.float64)
        query = np.bincount(columns, minlength=len(self.vocabulary)).astype(np.float64)
        return np.asarray(self.weights @ query).ravel()

    def search(self, query_tokens: Sequence[str], k: int) -> list[tuple[str, float]]:
        scores = self.scores(query_tokens)
        k = min(k, int(np.count_nonzero(scores > 0)))
        if k <= 0:
            return []
        top = np.argpartition(-scores, k - 1)[:k]
        top = top[np.argsort(-scores[top], kind="stable")]
        return [(self.doc_ids[i], float(scores[i])) for i in top]
