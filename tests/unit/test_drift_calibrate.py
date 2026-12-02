"""Bootstrap thresholds, the group-wise held-out check and the reference calibration, on synthetic
data.

No network and no corpus: every input is built here.
"""

import inspect
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

import ragwatch
from ragwatch.drift import cluster
from ragwatch.drift.calibrate import (
    METHOD,
    MIN_SPLITS,
    CalibrationSettings,
    ReferenceQuestion,
    build_reference,
    calibrate_thresholds,
    embed_questions,
    group_halves,
    reference_questions,
    require_enough_questions,
    split_check,
    threshold_from_null,
)
from ragwatch.drift.cluster import assign, fit_kmeans
from ragwatch.drift.reference import CALIBRATED_SIZES, STATISTICS, DriftReference
from ragwatch.drift.window import best_chunk_similarity, window_summary
from ragwatch.evaluation.cache import PRIMING_QUERY, query_sha256
from ragwatch.evaluation.dataset import GoldenQuestion, GoldenSet
from ragwatch.index.embed import EMBEDDING_DIM, EmbeddingError, HashingEmbedder
from tests.support.drift import RecordingEmbedder, calibration_chunks, calibration_question


def _unit(matrix):
    return matrix / np.linalg.norm(matrix, axis=1, keepdims=True)


def _points(rng, n, centers, noise=0.25):
    labels = rng.integers(0, len(centers), size=n)
    return _unit(centers[labels] + rng.normal(scale=noise, size=(n, centers.shape[1])))


def test_threshold_is_the_ninety_ninth_percentile_with_bootstrap_uncertainty():
    null = np.linspace(0.0, 1.0, 1001)
    found = threshold_from_null(null, rng=np.random.default_rng(0), repeats=300)
    assert found["value"] == pytest.approx(0.99)
    assert found["null_exceedance"] == pytest.approx(0.01, abs=0.002)
    low, high = found["ci95"]
    assert low <= found["value"] <= high
    assert 0.0 < found["se"] < 0.02


def test_bootstrap_thresholds_give_about_one_percent_false_alarms_on_fresh_windows():
    rng = np.random.default_rng(11)
    centers = _unit(rng.normal(size=(4, 16)))
    chunks = _unit(rng.normal(size=(60, 16)))
    points = _points(rng, 600, centers)
    sims = (points @ chunks.T).max(axis=1)
    spanish = rng.random(600) < 0.03
    model = fit_kmeans(points, 4, seed=3)
    p5 = float(np.percentile(sims, 5))
    thresholds = calibrate_thresholds(
        points,
        sims,
        spanish,
        centroids=model.centroids,
        p5=p5,
        smoothing=0.5,
        sizes=(50,),
        windows=2000,
        repeats=200,
        seed=5,
    )
    reference_histogram = np.bincount(assign(model.centroids, points), minlength=4)
    fresh = _points(rng, 5000, centers)
    fresh_sims = (fresh @ chunks.T).max(axis=1)
    fresh_labels = assign(model.centroids, fresh)
    fresh_spanish = rng.random(5000) < 0.03
    windows = 4000
    alerts = dict.fromkeys(STATISTICS, 0)
    for _ in range(windows):
        idx = rng.choice(5000, size=50, replace=False)
        stats = window_summary(
            fresh_labels[idx],
            fresh_sims[idx],
            fresh_spanish[idx],
            histogram=reference_histogram,
            p5=p5,
            smoothing=0.5,
        )
        for stat in STATISTICS:
            alerts[stat] += stats[stat] > thresholds[50][stat]["value"]
    rates = {stat: alerts[stat] / windows for stat in STATISTICS}
    # The topic divergence is continuous: its rate is about 1 % (a little more, as the reference
    # histogram is itself a sample). The two proportions are discrete (a 50-question window has 51
    # possible shares), and a discrete 99th percentile is exceeded less often than 1 %, by an
    # amount that depends on how well 600 questions pinned down the 5th percentile: this
    # reference has 2.8 % of the fresh queries below its p5, not 5 %. So only the upper bound is
    # what the threshold guarantees; the exact values are checked in the next test.
    assert 0.003 <= rates["js_topic"] <= 0.02, rates
    assert rates["ood_rate"] <= 0.015, rates
    assert rates["lang_es_share"] <= 0.015, rates


def _false_alarm_rate_of_the_topic_threshold(seed, *, resample_reference):
    """A reference of 200 questions, windows of 100: the share of fresh windows, drawn from the
    distribution the reference was drawn from, above the `js_topic` threshold."""
    rng = np.random.default_rng(seed)
    centers = _unit(rng.normal(size=(4, 16)))
    chunks = _unit(rng.normal(size=(60, 16)))
    points = _points(rng, 200, centers)
    sims = (points @ chunks.T).max(axis=1)
    model = fit_kmeans(points, 4, seed=3)
    p5 = float(np.percentile(sims, 5))
    threshold = calibrate_thresholds(
        points,
        sims,
        np.zeros(200, dtype=bool),
        centroids=model.centroids,
        p5=p5,
        smoothing=0.5,
        sizes=(100,),
        windows=2000,
        repeats=2,
        seed=seed,
        resample_reference=resample_reference,
    )[100]["js_topic"]["value"]
    histogram = np.bincount(model.labels, minlength=4)
    fresh = _points(rng, 20000, centers)
    fresh_sims = (fresh @ chunks.T).max(axis=1)
    fresh_labels = assign(model.centroids, fresh)
    alerts = 0
    for _ in range(1500):
        idx = rng.integers(0, 20000, size=100)
        stats = window_summary(
            fresh_labels[idx],
            fresh_sims[idx],
            np.zeros(100, dtype=bool),
            histogram=histogram,
            p5=p5,
            smoothing=0.5,
        )
        alerts += stats["js_topic"] > threshold
    return alerts / 1500


def test_resampling_the_reference_keeps_the_false_alarm_rate_when_the_reference_is_small():
    # The reference histogram is itself a sample. A window is compared with it, so the divergence
    # of a live window varies with the reference's noise too; a null that scores each bootstrap
    # window against the very histogram it was drawn from lacks that part and alerts too often
    # when the window is not much smaller than the reference (here 100 against 200).
    rate = _false_alarm_rate_of_the_topic_threshold
    plain = np.mean([rate(seed, resample_reference=False) for seed in range(4)])
    nested = np.mean([rate(seed, resample_reference=True) for seed in range(4)])
    assert 0.003 <= nested <= 0.025, (plain, nested)
    assert plain >= 2 * nested, (plain, nested)


def test_a_discrete_threshold_is_the_percentile_of_its_exact_null_and_language_has_a_floor():
    # 1,000 reference queries, exactly 5 % of them below p5, none of them Spanish. A bootstrap
    # window of 50 holds Binomial(50, 0.05) queries below p5: P(X > 6) = 1.18 % and P(X > 7) =
    # 0.32 %, so the 99th percentile is 7 of 50, or 6 of 50 plus a fraction when the 2,000 windows
    # drawn happen to put fewer than 1 % at 7 or more.
    rng = np.random.default_rng(0)
    points = _unit(rng.normal(size=(1000, 8)))
    sims = np.linspace(0.0, 1.0, 1000)
    p5 = float(np.percentile(sims, 5))
    assert np.mean(sims < p5) == pytest.approx(0.05)
    model = fit_kmeans(points, 3, seed=1)
    settings = {
        "centroids": model.centroids,
        "p5": p5,
        "smoothing": 0.5,
        "sizes": (50,),
        "windows": 2000,
        "repeats": 100,
        "seed": 2,
    }
    spanish_flags = np.zeros(1000, dtype=bool)
    # Against the fixed reference the null is exactly that binomial.
    plain = calibrate_thresholds(points, sims, spanish_flags, resample_reference=False, **settings)
    fixed = plain[50]
    assert 6 / 50 <= fixed["ood_rate"]["value"] <= 7 / 50
    assert fixed["ood_rate"]["null_exceedance"] <= 0.0105
    # Against resampled references the 5th percentile varies too: the null is wider, and the
    # threshold is the 99th percentile of that mixture, so it is not below the fixed one.
    found = calibrate_thresholds(points, sims, spanish_flags, **settings)[50]
    assert found["ood_rate"]["value"] >= fixed["ood_rate"]["value"]
    assert found["ood_rate"]["null_exceedance"] <= 0.0105
    # The null of the Spanish share is 0 in every window, so its 99th percentile says nothing:
    # the threshold is the floor of one query, and a window alerts from two Spanish queries.
    spanish = found["lang_es_share"]
    assert spanish["value"] == pytest.approx(1 / 50) and spanish["floor"] == pytest.approx(1 / 50)
    assert spanish["null_exceedance"] == 0.0 and spanish["se"] == 0.0
    assert spanish["ci95"] == [spanish["value"], spanish["value"]]
    assert found["js_topic"]["floor"] == 0.0 and found["ood_rate"]["floor"] == 0.0


def _layout(*sizes):
    """The group of each question when `sizes[i]` consecutive questions come from group `g{i}`."""
    return [f"g{index}" for index, size in enumerate(sizes) for _ in range(size)]


def _partition(first, second):
    """Two halves as one value that does not depend on which of them is called first."""
    return frozenset([tuple(first.tolist()), tuple(second.tolist())])


def test_group_halves_cover_every_question_once_and_keep_each_group_whole():
    groups = [f"chunk-{number % 40}" for number in range(200)] + [f"single-{n}" for n in range(6)]
    first, second = group_halves(groups, seed=3)
    assert np.issubdtype(first.dtype, np.integer) and np.issubdtype(second.dtype, np.integer)
    assert first.tolist() == sorted(first.tolist()) and second.tolist() == sorted(second.tolist())
    assert sorted([*first.tolist(), *second.tolist()]) == list(range(len(groups)))
    assert not {groups[i] for i in first} & {groups[i] for i in second}
    # 40 groups of 5 fill 100 questions in each half; the 6 singletons make 3 more in each.
    assert len(first) == len(second) == 103


@pytest.mark.parametrize(
    "sizes",
    [(5,) * 40 + (1,) * 6, (120,) + (10,) * 8, (7, 3, 3, 2, 2, 1, 1, 1), (1,) * 9],
    ids=["40 groups of 5 and 6 singletons", "one group of 120", "uneven groups", "singletons"],
)
def test_group_halves_differ_in_size_by_at_most_the_largest_group(sizes):
    first, second = group_halves(_layout(*sizes), seed=5)
    assert abs(len(first) - len(second)) <= max(sizes)


def test_group_halves_give_the_largest_group_first_and_then_the_lighter_half():
    # The big group goes first, to half 0 (the tie goes to half 0); each small group then goes to
    # the lighter half, which stays half 1 until both hold 6. Any seed gives the same halves.
    groups = ["big"] * 6 + [f"small-{n}" for n in range(6)]
    for seed in range(4):
        first, second = group_halves(groups, seed=seed)
        assert first.tolist() == [0, 1, 2, 3, 4, 5]
        assert second.tolist() == [6, 7, 8, 9, 10, 11]


def test_group_halves_are_the_same_for_the_same_seed_and_change_with_it():
    groups = _layout(*[4] * 12)  # twelve groups of equal size: the seed alone decides the halves
    first, second = group_halves(groups, seed=1)
    again = group_halves(groups, seed=1)
    assert (first.tolist(), second.tolist()) == (again[0].tolist(), again[1].tolist())
    partitions = {_partition(*group_halves(groups, seed=seed)) for seed in range(10)}
    assert len(partitions) > 1


def test_group_halves_do_not_depend_on_the_hash_seed_of_the_process():
    # Iterating a set of strings follows the hash seed of the process, which changes from run to
    # run; the halves, and so the held-out check, must not.
    code = (
        "from ragwatch.drift.calibrate import group_halves\n"
        "groups = [f'chunk-{number % 40}' for number in range(200)]\n"
        "first, second = group_halves(groups, seed=3)\n"
        "print(first.tolist(), second.tolist())\n"
    )
    source = str(Path(ragwatch.__file__).resolve().parents[1])
    printed = set()
    for hash_seed in ("1", "2", "3"):
        done = subprocess.run(
            [sys.executable, "-c", code],
            capture_output=True,
            text=True,
            env={**os.environ, "PYTHONHASHSEED": hash_seed, "PYTHONPATH": source},
        )
        assert done.returncode == 0, done.stderr
        printed.add(done.stdout)
    assert len(printed) == 1


def test_group_halves_cannot_divide_a_single_group():
    first, second = group_halves(["only"] * 10, seed=1)
    assert sorted([*first.tolist(), *second.tolist()]) == list(range(10))
    assert sorted([len(first), len(second)]) == [0, 10]


SPLIT = {"k_min": 2, "k_max": 4, "seed": 1, "sizes": (30, 50), "windows": 200}


def _split_inputs():
    """400 query points around three centres, their best similarity to 40 chunks, a few of them
    flagged as Spanish, and the source groups: 40 groups of 10 questions, so a half holds 200."""
    rng = np.random.default_rng(2)
    centers = _unit(rng.normal(size=(3, 16)))
    chunks = _unit(rng.normal(size=(40, 16)))
    points = _points(rng, 400, centers)
    sims = (points @ chunks.T).max(axis=1)
    spanish = rng.random(400) < 0.03
    groups = [f"g{number % 40}" for number in range(400)]
    return points, sims, spanish, groups


@pytest.mark.parametrize("splits", [1, 3])
def test_split_check_reports_the_mean_and_the_maximum_alert_rate_of_its_runs(splits):
    points, sims, spanish, groups = _split_inputs()
    found = split_check(points, sims, spanish, groups, splits=splits, **SPLIT)
    runs = 2 * splits  # each split fits on each of its two halves in turn
    assert found["method"] == METHOD
    assert (found["splits"], found["runs"], found["windows"]) == (splits, runs, 200)
    assert set(found["rates"]) == {"30", "50"}
    for per_size in found["rates"].values():
        assert set(per_size) == set(STATISTICS)
        for entry in per_size.values():
            assert set(entry) == {"mean", "max"}
            assert 0.0 <= entry["mean"] <= entry["max"] <= 1.0
            # A run's rate is a count out of 200 windows; the mean is a count out of all of them.
            assert entry["max"] * 200 == pytest.approx(round(entry["max"] * 200))
            alerts = entry["mean"] * runs * 200
            assert alerts == pytest.approx(round(alerts))


def test_split_check_gives_the_same_result_for_the_same_arguments():
    inputs = _split_inputs()
    assert split_check(*inputs, splits=1, **SPLIT) == split_check(*inputs, splits=1, **SPLIT)


def test_split_check_chooses_k_inside_every_fit_half(monkeypatch):
    points, sims, spanish, groups = _split_inputs()
    seen = []
    choose_k = cluster.choose_k

    def spy(data, ks, **kwargs):
        seen.append((len(data), list(ks)))
        return choose_k(data, ks, **kwargs)

    monkeypatch.setattr(cluster, "choose_k", spy)
    split_check(points, sims, spanish, groups, splits=2, **SPLIT)
    # Two splits, two fit halves each, every half of 200 questions choosing among k = 2, 3, 4.
    assert seen == [(200, [2, 3, 4])] * 4


def test_split_check_holds_out_whole_groups_of_questions():
    # The first 200 questions are close to the chunks, the last 200 far from them. When a split
    # puts one kind in the fit half and the other in the held-out half, the 5th percentile of the
    # fit half says nothing about the held-out windows, and the run that fits the near questions
    # and holds out the far ones alerts on every window. Halves that mix both kinds do not.
    rng = np.random.default_rng(6)
    points = _points(rng, 400, _unit(rng.normal(size=(3, 16))))
    sims = np.concatenate([rng.uniform(0.6, 0.9, size=200), rng.uniform(0.0, 0.3, size=200)])
    spanish = np.zeros(400, dtype=bool)
    by_kind = ["near"] * 200 + ["far"] * 200
    mixed = [f"g{number % 40}" for number in range(400)]
    settings = {**SPLIT, "sizes": (30,), "splits": 2}
    apart = split_check(points, sims, spanish, by_kind, **settings)["rates"]["30"]["ood_rate"]
    together = split_check(points, sims, spanish, mixed, **settings)["rates"]["30"]["ood_rate"]
    assert apart["max"] == 1.0 and apart["mean"] == 0.5
    assert together["max"] < 0.1


def test_split_check_refuses_fewer_than_one_split():
    points, sims, spanish, groups = _split_inputs()
    with pytest.raises(ValueError, match="splits"):
        split_check(points, sims, spanish, groups, splits=0, **SPLIT)


@pytest.mark.parametrize(
    "groups",
    [["only"] * 400, ["big"] * 380 + [f"small-{n}" for n in range(20)]],
    ids=["one group", "one group holds most"],
)
def test_split_check_refuses_groups_that_leave_a_half_smaller_than_a_window(groups):
    points, sims, spanish, _ = _split_inputs()
    with pytest.raises(ValueError, match=r"half 1 .*\b50\b"):
        split_check(points, sims, spanish, groups, splits=1, **SPLIT)


def test_split_check_needs_one_group_per_question():
    points, sims, spanish, groups = _split_inputs()
    with pytest.raises(ValueError, match="groups"):
        split_check(points, sims, spanish, groups[:-1], splits=1, **SPLIT)


def _pool_row(number, source):
    return {
        "id": f"pool-{number:04d}",
        "question": calibration_question(number),
        "relevant_provisions": ["AI Act Art. 1(1)"],
        "should_refuse": False,
        "source_chunk_id": source,
    }


def _golden_set(suite, rows):
    """A golden set of `suite` with one in-scope question for each `(id, source_chunk_id)` row."""
    provisions = ("AI Act Art. 1(1)",)
    questions = tuple(
        GoldenQuestion(ident, suite, f"What does {ident} ask?", provisions, False, source)
        for ident, source in rows
    )
    return GoldenSet("v1", questions, (suite,))


def test_reference_questions_group_each_row_by_its_source_chunk():
    pool_rows = [_pool_row(1, "c1"), _pool_row(2, "c1"), _pool_row(3, "c2")]
    golden = {  # the other way round than the reference lists them
        "synthetic": _golden_set("synthetic", [("synthetic-001", "c1"), ("synthetic-002", None)]),
        "curated": _golden_set("curated", [("curated-001", None), ("curated-002", None)]),
    }
    questions = reference_questions(pool_rows, golden)
    # Pool rows first, then curated, then synthetic. A pool row and a synthetic question made from
    # the same chunk are one group; a question with no source chunk is a group of its own.
    assert [(item.id, item.suite, item.group) for item in questions] == [
        ("pool-0001", "reference_pool", "c1"),
        ("pool-0002", "reference_pool", "c1"),
        ("pool-0003", "reference_pool", "c2"),
        ("curated-001", "curated", "curated-001"),
        ("curated-002", "curated", "curated-002"),
        ("synthetic-001", "synthetic", "c1"),
        ("synthetic-002", "synthetic", "synthetic-002"),
    ]
    assert [item.question for item in questions[:3]] == [row["question"] for row in pool_rows]
    assert questions[3].question == "What does curated-001 ask?"


@pytest.mark.parametrize("source", [None, ""])
def test_a_pool_row_without_a_source_chunk_has_no_group(source):
    # build_reference refuses a question without a group and names it; the pool row is not
    # grouped under an empty string, which would put unrelated questions in one group.
    golden = {suite: _golden_set(suite, []) for suite in ("curated", "synthetic")}
    (item,) = reference_questions([_pool_row(1, source)], golden)
    assert (item.id, item.group) == ("pool-0001", None)


SETTINGS = CalibrationSettings(windows=2000, repeats=20, seed=1, k_min=3, k_max=6, splits=5)
VERSIONS = {
    "index_version": "cd8703cabd64",
    "chunk_fingerprint": "chunk-fingerprint",
    "embed_model": "hashing-1024",
    "embed_model_digest": "digest-a",
    "ollama_version": None,
    "pool_sha256": "pool-sha256",
    "golden_curated": "curated-v1",
    "golden_synthetic": "synthetic-v1",
}


def _reference_questions():
    """200 pool questions, then 3 curated and 3 synthetic ones: 206 questions in scope.

    The pool questions come from 40 source chunks, five from each; every curated and synthetic
    question is a group of its own. A random half of the groups then holds 103 questions: 100 from
    the pool and 3 of the 6 single ones, enough for a window of 100.
    """
    suites = ["reference_pool"] * 200 + ["curated"] * 3 + ["synthetic"] * 3
    questions = []
    for number, suite in enumerate(suites, start=1):
        ident = f"{suite}-{number:03d}"
        group = f"chunk-{number % 40}" if suite == "reference_pool" else ident
        questions.append(ReferenceQuestion(ident, suite, calibration_question(number), group=group))
    return questions


def _inputs(questions):
    """The query vectors of `questions`, embedded as the calibration embeds them, and the chunk
    vectors of the calibration chunks."""
    embedder = RecordingEmbedder()
    vectors = embed_questions(embedder, questions)
    chunks = embedder.embed_documents([chunk.text for chunk in calibration_chunks()])
    return vectors, chunks


@pytest.fixture(scope="module")
def split_calls():
    """The calls to `split_check` that the shared calibration makes, each as `(args, kwargs)`."""
    return []


@pytest.fixture(scope="module")
def calibrated(split_calls):
    """One calibration of the 206 reference questions, shared by the tests that read its result."""
    questions = _reference_questions()
    vectors, chunks = _inputs(questions)
    held_out_check = split_check

    def record(*args, **kwargs):
        split_calls.append((args, kwargs))
        return held_out_check(*args, **kwargs)

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr("ragwatch.drift.calibrate.split_check", record)
        result = build_reference(
            questions,
            vectors,
            chunks,
            SETTINGS,
            versions=VERSIONS,
            created_at="2026-10-27T00:00:00Z",
        )
    return questions, vectors, chunks, result


def test_calibration_settings_default_to_the_documented_values():
    settings = CalibrationSettings()
    assert (settings.windows, settings.repeats) == (2000, 200)
    assert (settings.k_min, settings.k_max) == (4, 20)
    assert (settings.splits, settings.smoothing) == (5, 0.5)
    assert settings.splits == MIN_SPLITS


@pytest.mark.parametrize(
    ("change", "message"),
    [
        ({"windows": 1999}, "2000"),
        ({"repeats": 1}, "repeats"),
        ({"k_min": 1}, "k_min"),
        ({"k_min": 9, "k_max": 8}, "k_max"),
        ({"splits": 0}, "splits"),
        ({"splits": 4}, "splits must be at least 5, got 4"),
        ({"smoothing": 0.0}, "smoothing"),
    ],
)
def test_calibration_settings_refuse_what_the_calibration_cannot_use(change, message):
    with pytest.raises(ValueError, match=message):
        CalibrationSettings(**change)


def test_require_enough_questions_for_a_split_half_of_the_largest_window():
    require_enough_questions(200)
    with pytest.raises(ValueError, match="at least 200"):
        require_enough_questions(199)


def test_questions_are_embedded_after_the_priming_query_one_at_a_time_and_in_order():
    embedder = RecordingEmbedder()
    questions = _reference_questions()[:5]
    vectors = embed_questions(embedder, questions)
    assert embedder.queries == [PRIMING_QUERY, *(item.question for item in questions)]
    assert vectors.dtype == np.float32 and vectors.shape == (5, EMBEDDING_DIM)
    np.testing.assert_allclose(np.linalg.norm(vectors, axis=1), 1.0, rtol=1e-6)
    hashing = HashingEmbedder()
    expected = np.vstack([hashing.embed_query(item.question) for item in questions])
    np.testing.assert_allclose(vectors, expected, rtol=1e-6)


def test_a_change_of_the_model_while_the_questions_are_embedded_is_refused():
    # The digest changes on the fourth query: the priming query, then three questions.
    embedder = RecordingEmbedder(change_digest_after=4)
    with pytest.raises(EmbeddingError, match="changed while the reference questions were embedded"):
        embed_questions(embedder, _reference_questions()[:5])


def test_the_provenance_the_caller_checked_is_the_one_the_embedder_must_still_report():
    # The command proves the cached chunk vectors with the provenance it took first; the
    # questions must be embedded by that same Ollama build and model digest.
    taken = RecordingEmbedder().provenance()
    questions = _reference_questions()[:3]
    vectors = embed_questions(RecordingEmbedder(), questions, provenance=taken)
    assert vectors.shape == (3, EMBEDDING_DIM)
    other = RecordingEmbedder(digest="digest-b")
    with pytest.raises(EmbeddingError, match="changed while the reference questions were embedded"):
        embed_questions(other, questions, provenance=taken)


def test_build_reference_calibrates_every_size_and_statistic(calibrated):
    reference = calibrated[3].reference
    assert isinstance(reference, DriftReference)
    assert set(reference.thresholds) == set(CALIBRATED_SIZES)
    for statistics in reference.thresholds.values():
        assert set(statistics) == set(STATISTICS)
        for entry in statistics.values():
            assert entry["se"] >= 0.0 and len(entry["ci95"]) == 2
            # The 99th percentile of the null: about 1 % of the null lies above it, and no more
            # than that for the discrete statistics.
            assert 0.0 <= entry["null_exceedance"] <= 0.02


def test_build_reference_floors_the_spanish_share_of_an_english_reference(calibrated):
    thresholds = calibrated[3].reference.thresholds
    for n in CALIBRATED_SIZES:
        assert thresholds[n]["lang_es_share"]["value"] == pytest.approx(1 / n)
        assert thresholds[n]["lang_es_share"]["floor"] == pytest.approx(1 / n)


def test_build_reference_records_the_histogram_p5_versions_seeds_and_parameters(calibrated):
    questions, vectors, chunks, result = calibrated
    reference = result.reference
    assert reference.histogram.sum() == len(questions)
    sims = best_chunk_similarity(vectors, chunks).astype(np.float32).astype(np.float64)
    assert reference.p5 == pytest.approx(float(np.percentile(sims, 5)), abs=1e-6)
    assert reference.versions == VERSIONS
    assert reference.created_at == "2026-10-27T00:00:00Z"
    assert set(reference.seeds.values()) == {SETTINGS.seed}
    assert reference.parameters["windows"] == 2000 and reference.parameters["repeats"] == 20
    assert reference.parameters["k_min"] == 3 and reference.parameters["k_max"] == 6
    assert reference.parameters["nested"] is True


def test_build_reference_chooses_k_by_the_silhouette_and_keeps_the_curve(calibrated):
    reference = calibrated[3].reference
    assert [entry["k"] for entry in reference.k_curve] == [3, 4, 5, 6]
    best = max(reference.k_curve, key=lambda entry: entry["silhouette"])
    assert reference.k == best["k"]
    assert reference.silhouette == pytest.approx(best["silhouette"])
    assert reference.centroids.shape == (reference.k, EMBEDDING_DIM)
    assert reference.histogram.shape == (reference.k,)


def test_build_reference_keeps_the_vectors_and_the_manifest_the_saved_files_need(calibrated):
    questions, vectors, _, result = calibrated
    assert result.embeddings.dtype == np.float32
    np.testing.assert_array_equal(result.embeddings, vectors)
    assert result.best_sims.dtype == np.float32 and result.best_sims.shape == (len(questions),)
    entries = result.manifest["questions"]
    assert [entry["id"] for entry in entries] == [item.id for item in questions]
    assert {entry["suite"] for entry in entries} == {"reference_pool", "curated", "synthetic"}
    assert entries[0]["text_sha256"] == query_sha256(questions[0].question)
    assert result.manifest["embed_model_digest"] == "digest-a"
    assert result.manifest["pool_sha256"] == "pool-sha256"
    assert result.manifest["index_version"] == "cd8703cabd64"


def test_build_reference_records_the_group_wise_held_out_check_for_every_size(calibrated):
    result = calibrated[3]
    assert result.reference.parameters["splits"] == 5
    assert set(result.checks) == {"split_half"}
    checks = result.checks["split_half"]
    assert checks["method"] == METHOD
    assert (checks["splits"], checks["runs"], checks["windows"]) == (5, 10, 2000)
    assert set(checks["rates"]) == {str(n) for n in CALIBRATED_SIZES}
    for per_size in checks["rates"].values():
        assert set(per_size) == set(STATISTICS)
        for entry in per_size.values():
            assert set(entry) == {"mean", "max"}
            assert 0.0 <= entry["mean"] <= entry["max"] <= 1.0


def test_build_reference_runs_the_held_out_check_once_with_the_settings_it_records(
    calibrated, split_calls
):
    # `drift recheck` repeats the check from the saved parameters and seeds, so the calibration must
    # run it with those same values, and with the group of each question at its position.
    questions, _, _, result = calibrated
    ((args, kwargs),) = split_calls
    given = inspect.signature(split_check).bind(*args, **kwargs).arguments
    assert given["groups"] == [item.group for item in questions]
    assert {name: given[name] for name in ("k_min", "k_max", "seed", "windows", "splits")} == {
        "k_min": 3,
        "k_max": 6,
        "seed": SETTINGS.seed,
        "windows": 2000,
        "splits": 5,
    }
    assert tuple(given["sizes"]) == CALIBRATED_SIZES
    assert given.get("smoothing", cluster.DEFAULT_SMOOTHING) == result.reference.smoothing
    assert result.reference.seeds["split_check"] == SETTINGS.seed


def test_build_reference_refuses_a_question_without_a_group_and_names_it():
    questions = _reference_questions()
    lost = questions[7]
    questions[7] = ReferenceQuestion(lost.id, lost.suite, lost.question)
    vectors, chunks = _inputs(questions)
    with pytest.raises(ValueError, match="reference_pool-008"):
        build_reference(questions, vectors, chunks, SETTINGS, versions=VERSIONS, created_at="now")


def test_build_reference_refuses_out_of_scope_questions_before_calibrating():
    out_of_scope = ReferenceQuestion("out_of_scope-001", "out_of_scope", "Which tomato soup?")
    questions = [out_of_scope, *_reference_questions()]
    vectors, chunks = _inputs(questions)
    with pytest.raises(ValueError, match="out_of_scope"):
        build_reference(questions, vectors, chunks, SETTINGS, versions=VERSIONS, created_at="now")


def test_build_reference_needs_two_windows_of_questions_for_the_split_check():
    questions = _reference_questions()[:199]
    vectors, chunks = _inputs(questions)
    with pytest.raises(ValueError, match="at least 200"):
        build_reference(questions, vectors, chunks, SETTINGS, versions=VERSIONS, created_at="now")


def test_build_reference_refuses_versions_it_cannot_record():
    questions = _reference_questions()
    vectors, chunks = _inputs(questions)
    incomplete = {key: value for key, value in VERSIONS.items() if key != "embed_model_digest"}
    with pytest.raises(ValueError, match="embed_model_digest"):
        build_reference(questions, vectors, chunks, SETTINGS, versions=incomplete, created_at="now")
