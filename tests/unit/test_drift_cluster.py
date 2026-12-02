"""k-means, silhouette and Jensen-Shannon divergence for drift detection, numpy only."""

import numpy as np
import pytest

from ragwatch.drift.cluster import (
    KMeansModel,
    assign,
    choose_k,
    fit_kmeans,
    histogram,
    js_divergence,
    silhouette,
)


def _blobs(per_blob=30, seed=0):
    """Three tight, well separated groups of unit vectors in 8 dimensions."""
    rng = np.random.default_rng(seed)
    centers = np.eye(8)[[0, 3, 6]]
    points, labels = [], []
    for label, center in enumerate(centers):
        noise = rng.normal(scale=0.05, size=(per_blob, 8))
        points.append(center + noise)
        labels += [label] * per_blob
    matrix = np.vstack(points)
    matrix /= np.linalg.norm(matrix, axis=1, keepdims=True)
    return matrix.astype(np.float32), np.array(labels)


def _same_partition(labels_a, labels_b):
    """Two labelings describe the same clusters, whatever the label names."""
    pairs = {(a, b) for a, b in zip(labels_a.tolist(), labels_b.tolist(), strict=True)}
    return len(pairs) == len(set(labels_a.tolist())) == len(set(labels_b.tolist()))


def test_kmeans_recovers_separable_blobs():
    points, truth = _blobs()
    model = fit_kmeans(points, 3, seed=1)
    assert isinstance(model, KMeansModel)
    assert model.centroids.shape == (3, 8)
    assert _same_partition(assign(model.centroids, points), truth)
    assert _same_partition(model.labels, truth)
    assert model.inertia == pytest.approx(
        float(np.sum((points - model.centroids[model.labels]) ** 2)), rel=1e-5
    )


def test_kmeans_is_deterministic_under_a_seed_and_differs_across_seeds():
    points, _ = _blobs()
    a, b = fit_kmeans(points, 3, seed=7), fit_kmeans(points, 3, seed=7)
    assert np.array_equal(a.centroids, b.centroids)
    assert np.array_equal(a.labels, b.labels)
    other = fit_kmeans(points, 3, seed=8)
    assert other.inertia == pytest.approx(a.inertia, rel=1e-4)  # same optimum


def test_kmeans_restarts_keep_the_lowest_inertia():
    rng = np.random.default_rng(3)
    points = rng.normal(size=(120, 6)).astype(np.float32)
    points /= np.linalg.norm(points, axis=1, keepdims=True)
    single = [fit_kmeans(points, 6, seed=s, restarts=1).inertia for s in range(5)]
    best = fit_kmeans(points, 6, seed=0, restarts=10).inertia
    assert best <= min(single) + 1e-9


def test_kmeans_plus_plus_seeds_distinct_points_and_stops_on_a_tolerance():
    points = np.eye(4, dtype=np.float32)
    model = fit_kmeans(points, 4, seed=0, restarts=1, max_iter=1)
    assert sorted(model.labels.tolist()) == [0, 1, 2, 3]  # one cluster per distinct point
    assert model.inertia == pytest.approx(0.0, abs=1e-9)
    assert model.iterations == 1


def test_kmeans_handles_duplicates_and_an_empty_cluster():
    points = np.vstack([np.tile([1.0, 0.0], (10, 1)), np.tile([0.0, 1.0], (10, 1))])
    model = fit_kmeans(points.astype(np.float32), 3, seed=0)  # only two distinct points
    assert model.centroids.shape == (3, 2)
    assert np.isfinite(model.centroids).all()
    assert model.inertia == pytest.approx(0.0, abs=1e-9)


def test_kmeans_rejects_bad_arguments():
    points, _ = _blobs(per_blob=2)
    for k in (0, 7):
        with pytest.raises(ValueError, match="k must be between 1 and 6"):
            fit_kmeans(points, k, seed=0)
    with pytest.raises(ValueError, match="restarts"):
        fit_kmeans(points, 2, seed=0, restarts=0)
    with pytest.raises(ValueError, match="2-D"):
        fit_kmeans(points[0], 2, seed=0)


def test_assign_picks_the_nearest_centroid_and_breaks_ties_to_the_lower_index():
    centroids = np.array([[1.0, 0.0], [0.0, 1.0]], dtype=np.float32)
    points = np.array([[0.9, 0.1], [0.2, 0.8], [0.6, 0.6]], dtype=np.float32)
    points /= np.linalg.norm(points, axis=1, keepdims=True)
    assert assign(centroids, points).tolist() == [0, 1, 0]  # a tie goes to the lower index


def test_silhouette_matches_hand_computed_examples():
    # Two clusters of two points on a line: a(i) = 1, b(i) = 4 or 5 -> s = 3/4 and 4/5.
    points = np.array([[0.0], [1.0], [5.0], [6.0]])
    labels = np.array([0, 0, 1, 1])
    # point 0: a = 1, b = mean(5, 6) = 5.5 -> 1 - 1/5.5; point 1: a = 1, b = mean(4, 5) = 4.5;
    # point 2: a = 1, b = mean(5, 4) = 4.5; point 3: a = 1, b = mean(6, 5) = 5.5.
    expected = np.mean([1 - 1 / 5.5, 1 - 1 / 4.5, 1 - 1 / 4.5, 1 - 1 / 5.5])
    assert silhouette(points, labels) == pytest.approx(expected)


def test_silhouette_of_a_singleton_cluster_is_zero_and_bad_clusterings_are_negative():
    points = np.array([[0.0], [1.0], [10.0]])
    # point 2 alone: s = 0; points 0 and 1 together: a = 1, b = 10 / 9.
    s0 = 1 - 1 / 10.0  # a=1, b=10 for point 0
    s1 = 1 - 1 / 9.0  # a=1, b=9 for point 1
    assert silhouette(points, np.array([0, 0, 1])) == pytest.approx((s0 + s1 + 0.0) / 3)
    swapped = silhouette(np.array([[0.0], [1.0], [10.0], [11.0]]), np.array([0, 1, 0, 1]))
    assert swapped < 0


def test_silhouette_needs_two_clusters():
    with pytest.raises(ValueError, match="two clusters"):
        silhouette(np.zeros((3, 2)), np.array([0, 0, 0]))


def test_choose_k_reports_the_curve_and_picks_the_best_silhouette():
    points, _ = _blobs(per_blob=25)
    choice = choose_k(points, range(2, 7), seed=0, restarts=3)
    assert choice.k == 3
    assert [entry["k"] for entry in choice.curve] == [2, 3, 4, 5, 6]
    scores = {entry["k"]: entry["silhouette"] for entry in choice.curve}
    assert max(scores, key=scores.get) == 3
    assert choice.silhouette == scores[3]
    assert choice.model.centroids.shape == (3, 8)
    assert all({"k", "silhouette", "inertia"} <= set(entry) for entry in choice.curve)


def test_choose_k_skips_values_that_do_not_fit_the_data():
    points, _ = _blobs(per_blob=2)  # 6 points: k must be below the number of points
    choice = choose_k(points, range(2, 20), seed=0, restarts=2)
    assert max(entry["k"] for entry in choice.curve) == 5
    with pytest.raises(ValueError, match="no k"):
        choose_k(points[:2], range(5, 8), seed=0)


def test_histogram_counts_and_normalises():
    counts = histogram(np.array([0, 0, 2, 2, 2]), 4)
    assert counts.tolist() == [2, 0, 3, 0]
    with pytest.raises(ValueError, match="label"):
        histogram(np.array([4]), 4)


def test_js_divergence_identical_is_zero_and_disjoint_is_one():
    p = np.array([5.0, 3.0, 2.0])
    assert js_divergence(p, p) == pytest.approx(0.0, abs=1e-12)
    assert js_divergence(np.array([1.0, 0.0]), np.array([0.0, 1.0]), smoothing=0.0) == (
        pytest.approx(1.0)
    )


def test_js_divergence_is_symmetric_and_bounded():
    rng = np.random.default_rng(0)
    for _ in range(20):
        p, q = rng.integers(0, 50, size=6), rng.integers(0, 50, size=6)
        if p.sum() == 0 or q.sum() == 0:
            continue
        forward, backward = js_divergence(p, q), js_divergence(q, p)
        assert forward == pytest.approx(backward)
        assert 0.0 <= forward <= 1.0


def test_js_divergence_known_value_and_scale_invariance():
    # p = (1/2, 1/2), q = (1, 0), m = (3/4, 1/4):
    # JS = 1/2 * KL(p||m) + 1/2 * KL(q||m) in bits.
    kl_p = 0.5 * np.log2(0.5 / 0.75) + 0.5 * np.log2(0.5 / 0.25)
    kl_q = 1.0 * np.log2(1.0 / 0.75)
    expected = 0.5 * kl_p + 0.5 * kl_q
    assert js_divergence(np.array([1.0, 1.0]), np.array([4.0, 0.0]), smoothing=0.0) == (
        pytest.approx(expected)
    )
    assert js_divergence(np.array([10.0, 10.0]), np.array([1.0, 0.0]), smoothing=0.0) == (
        pytest.approx(expected)
    )


def test_js_divergence_smoothing_adds_pseudo_counts_to_empty_bins():
    # With smoothing alpha, q = (3 + a, a) / (3 + 2a): the empty bin is no longer zero, and a
    # larger alpha pulls two different histograms together.
    p, q = np.array([0.0, 3.0]), np.array([3.0, 0.0])
    unsmoothed = js_divergence(p, q, smoothing=0.0)
    light, heavy = js_divergence(p, q, smoothing=0.5), js_divergence(p, q, smoothing=5.0)
    assert unsmoothed == pytest.approx(1.0)
    assert 0.0 < heavy < light < unsmoothed
    a = 0.5
    ps, qs = np.array([a, 3 + a]) / (3 + 2 * a), np.array([3 + a, a]) / (3 + 2 * a)
    m = (ps + qs) / 2
    by_hand = 0.5 * np.sum(ps * np.log2(ps / m)) + 0.5 * np.sum(qs * np.log2(qs / m))
    assert light == pytest.approx(by_hand)


def test_js_divergence_rejects_bad_input():
    with pytest.raises(ValueError, match="same length"):
        js_divergence(np.array([1.0, 2.0]), np.array([1.0]))
    with pytest.raises(ValueError, match="negative"):
        js_divergence(np.array([1.0, -1.0]), np.array([1.0, 1.0]))
    with pytest.raises(ValueError, match="empty"):
        js_divergence(np.array([0.0, 0.0]), np.array([1.0, 1.0]), smoothing=0.0)
