"""k-means, silhouette and Jensen-Shannon divergence for drift detection, numpy only (design §9).

Distance. Query embeddings are L2-normalised, and for two unit vectors the squared Euclidean
distance is `2 - 2 * cosine`. Clustering with the Euclidean distance therefore keeps the
textbook Lloyd update, where a centroid is the mean of its points. That mean is not a unit
vector: the saved centroids have norms of 0.64 to 0.75, so the identity does not hold between a
point and a centroid, and `assign` is not a cosine argmax. Against the 1,140 reference
questions, an argmax of the raw dot product disagrees with `assign` on 132 and an argmax of the
cosine against normalised centroids on 5. `assign` is the one assignment rule: fitting,
calibration and the worker all call it, so a window is clustered the way the reference was.

Everything is deterministic under a seed. Computations run in float64.
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass

import numpy as np

DEFAULT_SMOOTHING = 0.5  # pseudo-count added to every bin of a histogram by `js_divergence`
DEFAULT_RESTARTS = 5
DEFAULT_MAX_ITER = 300
# Unit-norm data: a squared centroid movement below this is far under the noise of the points.
DEFAULT_TOL = 1e-8


@dataclass(frozen=True)
class KMeansModel:
    centroids: np.ndarray  # (k, d): the mean of each cluster's points
    labels: np.ndarray  # (n,): `assign(centroids, points)` for the fitted points
    inertia: float  # sum of squared distances of the points to their centroids
    iterations: int  # Lloyd iterations of the kept restart


@dataclass(frozen=True)
class KChoice:
    k: int
    silhouette: float
    model: KMeansModel
    curve: list[dict]  # {"k", "silhouette", "inertia"} for every k tried, in order


def _as_matrix(points: object) -> np.ndarray:
    matrix = np.asarray(points, dtype=np.float64)
    if matrix.ndim != 2:
        raise ValueError("points must be a 2-D array")
    if not np.isfinite(matrix).all():
        raise ValueError("points must be finite")
    return matrix


def _squared_distances(points: np.ndarray, centers: np.ndarray) -> np.ndarray:
    squared = (
        np.sum(points**2, axis=1)[:, None]
        - 2.0 * points @ centers.T
        + np.sum(centers**2, axis=1)[None, :]
    )
    return np.maximum(squared, 0.0)  # rounding can leave -1e-16 for identical points


def assign(centroids: np.ndarray, points: np.ndarray) -> np.ndarray:
    """The index of the nearest centroid (squared Euclidean distance) of each point; a tie goes
    to the lower index.

    The centroids are cluster means, so they are shorter than unit length (0.64 to 0.75 in the
    saved reference): this is not an argmax of the cosine or of the dot product, and neither
    should be used to label a window.
    """
    distances = _squared_distances(_as_matrix(points), _as_matrix(centroids))
    return np.argmin(distances, axis=1)


def _seed_centers(points: np.ndarray, k: int, rng: np.random.Generator) -> np.ndarray:
    """k-means++: the first centre is a random point, each next one a point drawn with
    probability proportional to its squared distance to the nearest centre so far."""
    n = len(points)
    centers = [points[int(rng.integers(n))]]
    nearest = np.sum((points - centers[0]) ** 2, axis=1)
    for _ in range(1, k):
        total = nearest.sum()
        # Every point equals a chosen centre (fewer than k distinct points): any point will do.
        index = int(rng.integers(n)) if total <= 0 else int(rng.choice(n, p=nearest / total))
        centers.append(points[index])
        nearest = np.minimum(nearest, np.sum((points - points[index]) ** 2, axis=1))
    return np.array(centers)


def _update(points: np.ndarray, labels: np.ndarray, centers: np.ndarray) -> np.ndarray:
    """The mean of each cluster; an empty cluster restarts at the point farthest from its own
    centroid."""
    k = len(centers)
    counts = np.bincount(labels, minlength=k)
    member = np.zeros((len(points), k))
    member[np.arange(len(points)), labels] = 1.0
    updated = centers.copy()
    filled = counts > 0
    updated[filled] = (member.T @ points)[filled] / counts[filled, None]
    labels = labels.copy()
    for cluster in np.flatnonzero(~filled):
        farthest = int(np.argmax(np.sum((points - updated[labels]) ** 2, axis=1)))
        updated[cluster] = points[farthest]
        labels[farthest] = cluster  # it is no longer the farthest point for the next empty one
    return updated


def _lloyd(points: np.ndarray, centers: np.ndarray, max_iter: int, tol: float) -> KMeansModel:
    iterations = 0
    while iterations < max_iter:
        iterations += 1
        updated = _update(points, assign(centers, points), centers)
        shift = float(np.sum((updated - centers) ** 2))
        centers = updated
        if shift <= tol:
            break
    labels = assign(centers, points)  # consistent with the final centroids
    inertia = float(np.sum((points - centers[labels]) ** 2))
    return KMeansModel(centers, labels, inertia, iterations)


def fit_kmeans(
    points: np.ndarray,
    k: int,
    *,
    seed: int,
    restarts: int = DEFAULT_RESTARTS,
    max_iter: int = DEFAULT_MAX_ITER,
    tol: float = DEFAULT_TOL,
) -> KMeansModel:
    """k-means++ seeding and Lloyd iterations, repeated `restarts` times from independent
    streams of `seed`; the run with the lowest inertia is kept (the first, on a tie).

    Lloyd stops when the squared movement of the centroids, summed over clusters, is at most
    `tol`, or after `max_iter` iterations."""
    data = _as_matrix(points)
    if not 1 <= k <= len(data):
        raise ValueError(f"k must be between 1 and {len(data)}, got {k}")
    if restarts < 1:
        raise ValueError("restarts must be at least 1")
    if max_iter < 1:
        raise ValueError("max_iter must be at least 1")
    best: KMeansModel | None = None
    for stream in np.random.SeedSequence(seed).spawn(restarts):
        rng = np.random.default_rng(stream)
        model = _lloyd(data, _seed_centers(data, k, rng), max_iter, tol)
        if best is None or model.inertia < best.inertia:
            best = model
    assert best is not None
    return best


def _pairwise_distances(points: np.ndarray) -> np.ndarray:
    squared = _squared_distances(points, points)
    np.fill_diagonal(squared, 0.0)
    return np.sqrt(squared)


def _mean_silhouette(distances: np.ndarray, labels: np.ndarray) -> float:
    clusters, own = np.unique(labels, return_inverse=True)
    own = own.ravel()
    if len(clusters) < 2:
        raise ValueError("the silhouette needs at least two clusters")
    n = len(own)
    rows = np.arange(n)
    member = np.zeros((n, len(clusters)))
    member[rows, own] = 1.0
    sizes = member.sum(axis=0)
    totals = distances @ member  # [i, c]: summed distance from point i to the points of cluster c
    inside = totals[rows, own] / np.maximum(sizes[own] - 1.0, 1.0)  # a(i): the point itself is 0
    others = totals / sizes
    others[rows, own] = np.inf
    nearest = others.min(axis=1)  # b(i): the closest other cluster, by mean distance
    widest = np.maximum(inside, nearest)
    score = np.divide(nearest - inside, widest, out=np.zeros(n), where=widest > 0)
    score[sizes[own] == 1] = 0.0  # a singleton cluster scores 0
    return float(score.mean())


def silhouette(points: np.ndarray, labels: np.ndarray) -> float:
    """The mean silhouette coefficient, exact: for point i, `(b - a) / max(a, b)` with `a` the
    mean Euclidean distance to the other points of its cluster and `b` the least mean distance
    to the points of another cluster. A point alone in its cluster scores 0."""
    data = _as_matrix(points)
    labels = np.asarray(labels)
    if labels.shape != (len(data),):
        raise ValueError("labels must hold one cluster per point")
    return _mean_silhouette(_pairwise_distances(data), labels)


def choose_k(
    points: np.ndarray,
    ks: Iterable[int],
    *,
    seed: int,
    restarts: int = DEFAULT_RESTARTS,
    max_iter: int = DEFAULT_MAX_ITER,
    tol: float = DEFAULT_TOL,
) -> KChoice:
    """Fit k-means for every k of `ks` and keep the one with the highest mean silhouette (the
    smallest k on a tie). A k below 2 or not below the number of points has no silhouette and is
    skipped, as is a fit that leaves fewer than two non-empty clusters."""
    data = _as_matrix(points)
    candidates = list(ks)
    distances = _pairwise_distances(data)
    curve: list[dict] = []
    best: tuple[float, KMeansModel] | None = None
    for k in candidates:
        if not 2 <= k < len(data):
            continue
        model = fit_kmeans(data, k, seed=seed, restarts=restarts, max_iter=max_iter, tol=tol)
        if len(np.unique(model.labels)) < 2:
            continue
        score = _mean_silhouette(distances, model.labels)
        curve.append({"k": k, "silhouette": score, "inertia": model.inertia})
        if best is None or score > best[0]:
            best = (score, model)
    if best is None:
        raise ValueError(
            f"no k in {candidates} fits {len(data)} points: k must be at least 2 and below "
            "the number of points"
        )
    return KChoice(len(best[1].centroids), best[0], best[1], curve)


def histogram(labels: np.ndarray, k: int) -> np.ndarray:
    """Counts of the cluster labels 0..k-1."""
    labels = np.asarray(labels, dtype=np.int64)
    if labels.size and (labels.min() < 0 or labels.max() >= k):
        raise ValueError(f"cluster label out of range 0..{k - 1}")
    return np.bincount(labels, minlength=k)


def _kl_bits(p: np.ndarray, m: np.ndarray) -> float:
    positive = p > 0  # 0 * log(0) is 0
    return float(np.sum(p[positive] * np.log2(p[positive] / m[positive])))


def js_divergence(p: np.ndarray, q: np.ndarray, *, smoothing: float = DEFAULT_SMOOTHING) -> float:
    """The Jensen-Shannon divergence of two histograms, in bits, so it lies in [0, 1]: 0 for
    equal distributions, 1 for distributions with disjoint support. It is symmetric.

    Each histogram of counts (or weights) first gets `smoothing` added to every bin, then is
    divided by its sum (additive smoothing), so that an empty bin of a small window is not a
    hard zero. The same smoothing must be used for the thresholds and for the windows they
    judge. `smoothing=0` is the plain divergence of the normalised histograms. A histogram
    with no counts has no distribution and raises ValueError.
    """
    p = np.asarray(p, dtype=np.float64)
    q = np.asarray(q, dtype=np.float64)
    if p.ndim != 1 or p.shape != q.shape:
        raise ValueError("histograms must be 1-D arrays of the same length")
    if (p < 0).any() or (q < 0).any():
        raise ValueError("histograms must not be negative")
    if smoothing < 0:
        raise ValueError("smoothing must not be negative")
    if p.sum() == 0 or q.sum() == 0:
        raise ValueError("a histogram is empty")
    p = (p + smoothing) / (p.sum() + smoothing * p.size)
    q = (q + smoothing) / (q.sum() + smoothing * q.size)
    m = (p + q) / 2.0
    divergence = 0.5 * _kl_bits(p, m) + 0.5 * _kl_bits(q, m)
    return min(max(divergence, 0.0), 1.0)  # rounding can leave 1 + 2e-16
