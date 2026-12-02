"""The three drift statistics of a window of queries (design §9).

- `js_topic`: Jensen-Shannon divergence between the window's histogram over the reference
  clusters and the reference histogram.
- `ood_rate`: the share of the window's queries whose best chunk similarity is below `p5`, the
  5th percentile of the in-domain reference queries.
- `lang_es_share`: the share of the window's queries that are Spanish.

Calibration (`ragwatch.drift.calibrate`) and the worker both call `window_summary`, so a window
is measured the way the thresholds were.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np

from ragwatch.drift import cluster
from ragwatch.drift.language import is_spanish
from ragwatch.drift.reference import DriftReference


def _unit_rows(matrix: np.ndarray, name: str) -> np.ndarray:
    data = np.asarray(matrix, dtype=np.float64)
    if data.ndim != 2:
        raise ValueError(f"{name} must be a 2-D array")
    norms = np.linalg.norm(data, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    return data / norms


def best_chunk_similarity(queries: np.ndarray, chunks: np.ndarray) -> np.ndarray:
    """The largest cosine similarity between each query and the chunk vectors. Both sides are
    normalised first, so the result is a cosine whatever the length of the vectors."""
    left = _unit_rows(queries, "queries")
    right = _unit_rows(chunks, "chunks")
    if left.shape[1] != right.shape[1]:
        raise ValueError("queries and chunks must have the same dimension")
    if len(right) == 0:
        raise ValueError("at least one chunk vector is needed")
    return (left @ right.T).max(axis=1)


def ood_rate(best_sims: np.ndarray, p5: float) -> float:
    """The share of `best_sims` strictly below `p5`."""
    sims = np.asarray(best_sims, dtype=np.float64)
    if sims.size == 0:
        raise ValueError("a window needs at least one query")
    if not np.isfinite(sims).all():
        raise ValueError("best chunk similarities must be finite")
    return float(np.mean(sims < p5))


def window_summary(
    labels: np.ndarray,
    best_sims: np.ndarray,
    spanish: np.ndarray,
    *,
    histogram: np.ndarray,
    p5: float,
    smoothing: float,
) -> dict[str, float]:
    """The statistics of a window whose queries are already clustered (`labels`, the index of
    the nearest reference centroid), scored (`best_sims`) and classified (`spanish`)."""
    labels = np.asarray(labels)
    spanish = np.asarray(spanish, dtype=bool)
    if labels.ndim != 1 or len(labels) == 0:
        raise ValueError("a window needs at least one query")
    if len(np.asarray(best_sims)) != len(labels) or len(spanish) != len(labels):
        raise ValueError("labels, best_sims and spanish must have the same length")
    counts = cluster.histogram(labels, len(histogram))
    return {
        "js_topic": cluster.js_divergence(counts, histogram, smoothing=smoothing),
        "ood_rate": ood_rate(best_sims, p5),
        "lang_es_share": float(spanish.mean()),
        "n": len(labels),
    }


def window_stats(
    embeddings: np.ndarray,
    best_sims: np.ndarray,
    texts: Sequence[str],
    *,
    reference: DriftReference,
) -> dict[str, float]:
    """The statistics of a window of queries against a reference: `embeddings` are the query
    vectors, `best_sims` their best chunk similarities and `texts` the questions."""
    if not len(embeddings) == len(best_sims) == len(texts):
        raise ValueError("embeddings, best_sims and texts must have the same length")
    if len(texts) == 0:
        raise ValueError("a window needs at least one query")
    labels = cluster.assign(reference.centroids, embeddings)
    spanish = np.array([is_spanish(text) for text in texts])
    return window_summary(
        labels,
        best_sims,
        spanish,
        histogram=reference.histogram,
        p5=reference.p5,
        smoothing=reference.smoothing,
    )
